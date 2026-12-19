/*
 * Copyright 2021 Amazon.com, Inc. or its affiliates. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License"). You may not use this file except in compliance
 * with the License. A copy of the License is located at
 *
 * http://aws.amazon.com/apache2.0/
 *
 * or in the "license" file accompanying this file. This file is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES
 * OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions
 * and limitations under the License.
 */
package ai.djl.python.engine;

import ai.djl.Model;
import ai.djl.engine.EngineException;
import ai.djl.metric.Dimension;
import ai.djl.metric.Metric;
import ai.djl.metric.Unit;
import ai.djl.modality.Input;
import ai.djl.modality.Output;
import ai.djl.translate.TranslateException;
import ai.djl.util.Utils;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Scanner;
import java.util.concurrent.CancellationException;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Consumer;

class PyProcess {

    static final Logger logger = LoggerFactory.getLogger(PyProcess.class);
    static final Logger MODEL_METRIC = LoggerFactory.getLogger("model_metric");

    private PyEnv pyEnv;
    private Model model;
    private int workerId;
    private String[] hosts;

    private Process process;
    private String pid;
    private List<Connection> connections;
    private CountDownLatch latch;
    private volatile boolean started; // NOPMD
    private volatile boolean modelLoaded; // NOPMD
    private volatile boolean modelUnrecoverable; // NOPMD
    private AtomicInteger restartCount;
    private CompletableFuture<Void> restartFuture;
    private boolean passiveWorkersMode;
    private RollingBatch rollingBatch;
    private AsyncRequestManager asyncRequestManager;
    private AtomicInteger processExitedAbruptly;
    // not this: startPythonProcess keeps the monitor of this while the model loads
    private final Object engineMetricsLock = new Object();
    private String engineMetricsLabel;

    private WorkerResponseHealthTracker errorTracker;
    private String workerErrorAction;

    private static AtomicInteger counter = new AtomicInteger(0);

    PyProcess(Model model, PyEnv pyEnv, int workerId) {
        this.model = model;
        this.pyEnv = pyEnv;
        this.workerId = workerId;
        this.processExitedAbruptly = new AtomicInteger(0);
        int port = counter.getAndIncrement();
        restartCount = new AtomicInteger(0);
        // TODO: avoid using this hack when TRT-LLM improve its behavior
        // Note: Now, by default, we use passive worker behavior in MPI mode.
        // We can get the old behavior by setting OPTION_USE_PASSIVE_WORKERS=false.
        passiveWorkersMode =
                "trtllm".equals(model.getProperty("rolling_batch"))
                        || Boolean.parseBoolean(model.getProperty("use_passive_workers", "true"));

        boolean isRollingBatch =
                model.getProperty("rolling_batch") != null
                        && !"disable".equals(model.getProperty("rolling_batch"));
        if (isRollingBatch) {
            logger.info("Creating new python process in rolling batch mode");
            rollingBatch = new RollingBatch(this, model, pyEnv.getPredictTimeout());
        }
        if (pyEnv.isAsyncMode()) {
            logger.info("Creating new python process in async mode");
            asyncRequestManager = new AsyncRequestManager(this, model);
        }
        Consumer<Output> responseCallback =
                pyEnv.isAsyncMode() ? asyncRequestManager::addOutput : null;
        Runnable errorCallback = pyEnv.isAsyncMode() ? this::restartPythonWorkerAsyncMode : null;
        if (pyEnv.isMpiMode()) {
            int tensorParallelDegree = pyEnv.getTensorParallelDegree();
            int pipelineParallelDegree = pyEnv.getPipelineParallelDegree();
            int worldSize = tensorParallelDegree * pipelineParallelDegree;
            int clusterSize = PyEnv.getClusterSize();
            connections = new ArrayList<>(worldSize);

            if (clusterSize > 1) {
                hosts = getHosts(clusterSize);
                for (int i = 0; i < worldSize; ++i) {
                    int connectionsPerHost = worldSize / clusterSize;
                    connections.add(
                            new Connection(
                                    pyEnv,
                                    port,
                                    i,
                                    hosts[i / connectionsPerHost],
                                    responseCallback,
                                    errorCallback));
                }
            } else {
                for (int i = 0; i < worldSize; ++i) {
                    connections.add(
                            new Connection(
                                    pyEnv, port, i, "127.0.0.1", responseCallback, errorCallback));
                }
            }
            counter.set(port + worldSize);
        } else {
            connections =
                    Collections.singletonList(
                            new Connection(
                                    pyEnv, port, -1, "127.0.0.1", responseCallback, errorCallback));
        }
        this.errorTracker = createErrorTracker(model);
    }

    /**
     * Builds the response-code health tracker from configuration. Model properties take precedence
     * over {@code SERVING_*} environment variables, mirroring how {@code retry_threshold} /
     * {@code SERVING_RETRY_THRESHOLD} are resolved in {@code ModelInfo.getStatus}.
     *
     * <p>The feature is disabled by default. When {@code worker_error_threshold} is not positive and
     * {@code worker_error_metric} is {@code false}, the tracker reports {@link
     * WorkerResponseHealthTracker#enabled()} == false and {@link #handleResponseCode(int)} is a
     * no-op, so behavior is byte-for-byte identical to before this feature existed.
     */
    private WorkerResponseHealthTracker createErrorTracker(Model model) {
        int windowDefault =
                parseIntOrDefault(Utils.getenv("SERVING_WORKER_ERROR_WINDOW_SECONDS", "60"), 60);
        int windowSeconds = model.intProperty("worker_error_window_seconds", windowDefault);
        int thresholdDefault =
                parseIntOrDefault(Utils.getenv("SERVING_WORKER_ERROR_THRESHOLD", "0"), 0);
        int threshold = model.intProperty("worker_error_threshold", thresholdDefault);
        boolean metricDefault =
                Boolean.parseBoolean(Utils.getenv("SERVING_WORKER_ERROR_METRIC", "false"));
        boolean metricEnabled =
                Boolean.parseBoolean(
                        model.getProperty("worker_error_metric", String.valueOf(metricDefault)));
        this.workerErrorAction =
                model.getProperty(
                        "worker_error_action",
                        Utils.getenv("SERVING_WORKER_ERROR_ACTION", "fail"));
        if (threshold > 0) {
            logger.info(
                    "Worker {} response-code circuit breaker enabled: threshold={} within {}s,"
                            + " action={}, metric={}",
                    workerId,
                    threshold,
                    windowSeconds,
                    workerErrorAction,
                    metricEnabled);
        }
        return new WorkerResponseHealthTracker(threshold, windowSeconds * 1000L, metricEnabled);
    }

    private static int parseIntOrDefault(String value, int def) {
        try {
            return Integer.parseInt(value.trim());
        } catch (NumberFormatException e) {
            return def;
        }
    }

    void sendRequest(Input input) {
        if (input.getProperty("handler", null) == null) {
            String handler = pyEnv.getHandler();
            if (handler != null) {
                input.addProperty("handler", handler);
            }
        }
        try {
            if (!passiveWorkersMode) {
                for (Connection connection : connections) {
                    connection.send(input);
                }
            } else {
                connections.get(0).send(input);
            }
        } catch (Throwable e) {
            logger.error("Error sending request to python", e);
            throw new EngineException(e);
        }
    }

    void restartPythonWorkerAsyncMode() {
        logger.error("Restarting python worker");
        stopPythonProcess(true);
        restartFuture = CompletableFuture.runAsync(this::startPythonProcess);
    }

    Output predict(Input inputs, int timeout, boolean initialLoad) throws TranslateException {
        // In RollingBatch, we queue adapter loading jobs to occur after the initial load.
        // Executing those in RollingBatch context doesn't work, so we need to handle them in the
        // 'standard' way.
        if (initialLoad
                || (inputs.getProperty("handler", null) != null && asyncRequestManager == null)) {
            return predictStandard(inputs, timeout, initialLoad);
        }
        if (rollingBatch != null) {
            return rollingBatch.addInput(inputs, timeout);
        }
        if (asyncRequestManager != null) {
            return asyncRequestManager.addInput(inputs);
        }
        return predictStandard(inputs, timeout, initialLoad);
    }

    Output predictStandard(Input inputs, int timeout, boolean initialLoad) {
        try {
            if (inputs.getProperty("handler", null) == null) {
                String handler = pyEnv.getHandler();
                if (handler != null) {
                    inputs.addProperty("handler", handler);
                }
            }

            List<CompletableFuture<Output>> futures = new ArrayList<>(connections.size());
            if (initialLoad || !passiveWorkersMode) {
                for (Connection conn : connections) {
                    futures.add(conn.send(inputs));
                }
            } else {
                futures.add(connections.get(0).send(inputs));
            }

            Output output = null;
            if (passiveWorkersMode) {
                output = futures.get(0).get(timeout, TimeUnit.SECONDS);
            } else {
                for (CompletableFuture<Output> future : futures) {
                    output = future.get(timeout, TimeUnit.SECONDS);
                }
            }

            if (initialLoad && output != null) {
                int code = output.getCode();
                if (code >= 300) {
                    if (code == 507) {
                        throw new EngineException("OOM");
                    }
                    if (pyEnv.isFailOnInitialize()) {
                        throw new EngineException(
                                "Failed to initialize model: " + output.getMessage());
                    }
                    logger.warn("Model doesn't support initialize: {}", output.getMessage());
                } else {
                    logger.info("Model [{}] initialized.", model.getName());
                }
            }

            if (!initialLoad && output != null) {
                handleResponseCode(output.getCode());
            }

            return output;
        } catch (Throwable e) { // use Throwable to workaround spotbug false alarm
            logger.error("predict[init={}] exception: {}", initialLoad, e.getClass().getName());
            stopPythonProcess(!initialLoad);
            if (!initialLoad) {
                logger.info("Restart python process ...");
                restartFuture = CompletableFuture.runAsync(this::startPythonProcess);
                CompletableFuture.runAsync(this::monitorRestart);
            } else {
                modelUnrecoverable = true;
            }
            if (e instanceof EngineException) {
                throw (EngineException) e;
            }
            throw new EngineException(e);
        }
    }

    /**
     * Records a live worker's response code and, when the response-code circuit breaker is
     * configured, acts on a worker that is alive but persistently returning error codes (for example
     * HTTP 424 on a {@code BrokenProcessPool}).
     *
     * <p>This closes the gap where {@link #stopPythonProcess(boolean)} only increments the {@code
     * failed} counter on process/socket death, and {@code predictStandard} only inspects the
     * response code during the initial load. A live worker returning 424 on every request was
     * previously invisible to health tracking. Both the standard predict path and the rolling-batch
     * path flow through {@code predictStandard}, so this single hook covers both without double
     * counting.
     *
     * @param code the response code returned to the caller
     */
    private void handleResponseCode(int code) {
        if (!errorTracker.enabled()) {
            return;
        }
        boolean shouldTrip = errorTracker.record(code);
        if (errorTracker.metricEnabled() && WorkerResponseHealthTracker.isErrorCode(code)) {
            emitWorkerErrorMetric(code, errorTracker.windowErrorCount());
        }
        if (shouldTrip) {
            tripResponseCircuitBreaker(code);
        }
    }

    private void emitWorkerErrorMetric(int code, int windowErrorCount) {
        Dimension modelDim = new Dimension("Model", model.getProperty("metric_dimension", "model"));
        Dimension workerDim = new Dimension("WorkerId", String.valueOf(workerId));
        Dimension codeDim = new Dimension("Code", String.valueOf(code));
        MODEL_METRIC.info(
                "{}",
                new Metric("WorkerResponseError", 1, Unit.COUNT, modelDim, workerDim, codeDim));
        MODEL_METRIC.info(
                "{}",
                new Metric(
                        "WorkerResponseErrorWindow",
                        windowErrorCount,
                        Unit.COUNT,
                        modelDim,
                        workerDim));
    }

    private void tripResponseCircuitBreaker(int code) {
        boolean restart = "restart".equalsIgnoreCase(workerErrorAction);
        logger.warn(
                "Worker {} tripped response-code circuit breaker (last code={}); action={}",
                workerId,
                code,
                workerErrorAction);
        // Reset so the next trip requires a fresh threshold-worth of errors rather than firing on
        // every subsequent request once the window is saturated.
        errorTracker.reset();
        if (restart) {
            // stopPythonProcess(true) increments the 'failed' counter and tears the worker down; the
            // async restart mirrors the recovery path already used by predictStandard's catch block.
            stopPythonProcess(true);
            restartFuture = CompletableFuture.runAsync(this::startPythonProcess);
        } else {
            // "fail": leave the worker running but bump the 'failed' counter so ModelInfo.getStatus
            // (and thus SERVING_RETRY_THRESHOLD / SERVING_FAIL_FAST / SERVING_HEALTH_CHECK_OVERRIDE)
            // reacts exactly as it does for a process/socket death.
            int failures = model.intProperty("failed", 0);
            model.setProperty("failed", String.valueOf(failures + 1));
            logger.info("Failure count: {}", failures + 1);
        }
    }

    private void monitorRestart() {
        try {
            Thread.sleep(5000);
            while (!restartFuture.isDone() && process != null) {
                if (isProcessDead()) {
                    logger.warn(
                            "Python process exited unexpectedly with code: {}",
                            process.exitValue());
                    processExitedAbruptly.set(1);
                    restartFuture.cancel(true);
                    break;
                }
                Thread.sleep(1000);
            }
        } catch (InterruptedException e) {
            logger.warn("Process monitoring interrupted", e);
            Thread.currentThread().interrupt();
        }
    }

    private boolean isProcessDead() {
        try {
            process.exitValue();
            return true;
        } catch (IllegalThreadStateException e) {
            return false;
        }
    }

    synchronized void startPythonProcess() {
        try {
            modelLoaded = false;
            int id = restartCount.get();
            int port = connections.get(0).getPort();
            logger.info("Start process: {} - retry: {}", port, id);
            pyEnv.installDependency(model.getModelPath());
            process = Connection.startPython(pyEnv, model, workerId, port, hosts);
            pid = process.toString().split(", ")[0].replace("Process[pid=", "");

            String modelName = model.getName();
            modelName = modelName.substring(0, Math.min(modelName.length(), 15));
            String threadName = "W-" + pid + '-' + modelName;
            ReaderThread err =
                    new ReaderThread(threadName, process.getErrorStream(), true, this, id);
            ReaderThread out =
                    new ReaderThread(threadName, process.getInputStream(), false, this, id);
            latch = new CountDownLatch(connections.size());
            err.start();
            out.start();
            if (!latch.await(2, TimeUnit.MINUTES)) {
                throw new EngineException("Python process startup time out.");
            }
            if (!started) {
                logger.warn("Process not started, waiting for process end ...");
                int exitCode = process.waitFor();
                throw new IllegalThreadStateException(
                        "Python stream closed unexpectedly, exit code: " + exitCode);
            }

            for (Connection conn : connections) {
                conn.connect();
            }

            // initialize model with an empty request
            Input init = new Input();
            init.setProperties(pyEnv.getInitParameters());
            predict(init, pyEnv.getModelLoadingTimeout(), true);
            modelLoaded = true;
        } catch (EngineException e) {
            started = false;
            throw e;
        } catch (InterruptedException e) {
            started = false;
            throw new EngineException("Worker startup cancelled.", e);
        } catch (IOException e) {
            started = false;
            throw new EngineException("Failed connect to Python worker process.", e);
        } catch (Exception e) {
            started = false;
            throw new EngineException("Failed to loaded model.", e);
        } finally {
            if (!started) {
                stopPythonProcess(true);
            }
        }
    }

    /**
     * Publishes the engine metrics socket of the started python process on the model.
     *
     * <p>Does nothing unless engine metrics are enabled, the python process runs on Unix sockets
     * outside of an MPI or multi-node group, and its metrics socket exists. A python process that
     * cannot serve the metrics, for example because prometheus_client is not installed, never
     * creates the socket. The registration is kept while the python process restarts, and removed
     * by {@link #cleanUp()}.
     */
    void registerEngineMetrics() {
        if (!PyEnv.isEngineMetricsEnabled()) {
            return;
        }
        String path = connections.get(0).getMetricsSocketPath();
        if (path == null) {
            return;
        }
        if (Files.notExists(Paths.get(path))) {
            logger.info("The python process does not serve engine metrics: no socket {}", path);
            return;
        }
        synchronized (engineMetricsLock) {
            if (engineMetricsLabel == null) {
                engineMetricsLabel = EngineMetricsSources.publish(model, path);
                logger.info(
                        "Serving engine metrics of the python process as {}", engineMetricsLabel);
            }
        }
    }

    synchronized void stopPythonProcess(boolean error) {
        restartCount.getAndIncrement();
        logger.info("Stop process: {}:{}, failure={}", workerId, pid, error);
        if (error) {
            int failures = model.intProperty("failed", 0);
            model.setProperty("failed", String.valueOf(failures + 1));
            logger.info("Failure count: {}", failures);
        }

        if (restartFuture != null) {
            try {
                if (!restartFuture.isDone()) {
                    if (!restartFuture.cancel(true)) {
                        logger.warn("Failed to cancel restart python process task.");
                    } else {
                        logger.info("Python process restart is cancelled.");
                    }
                }
            } catch (CancellationException ignore) {
                // ignore
            }
            restartFuture = null;
        }
        for (Connection conn : connections) {
            conn.disconnect();
        }
        if (process != null) {
            started = false;
            process.destroyForcibly();
            process = null;
        }
        if (asyncRequestManager != null) {
            asyncRequestManager.terminateInFlightRequests();
        }
    }

    void setStarted(boolean started, int id) {
        if (restartCount.get() == id) {
            this.started = started;
            if (started) {
                latch.countDown();
            } else {
                while (latch.getCount() > 0) {
                    latch.countDown();
                }
            }
        }
    }

    void cleanUp() {
        withdrawEngineMetrics();
        stopPythonProcess(false);
        if (rollingBatch != null) {
            rollingBatch.shutdown();
        }
    }

    private void withdrawEngineMetrics() {
        synchronized (engineMetricsLock) {
            if (engineMetricsLabel != null) {
                EngineMetricsSources.withdraw(model, engineMetricsLabel);
                engineMetricsLabel = null;
            }
        }
    }

    boolean isReady() {
        return started && modelLoaded;
    }

    boolean isModelUnrecoverable() {
        return modelUnrecoverable;
    }

    boolean hasProcessExitedAbruptly() {
        return processExitedAbruptly.get() > 0 && modelLoaded;
    }

    void resetProcessExitedAbruptlyFlag() {
        processExitedAbruptly.set(0);
    }

    private static String[] getHosts(int clusterSize) {
        String leaderAddr = Utils.getenv("DJL_LEADER_ADDR");
        String workerAddrFormat = Utils.getenv("DJL_WORKER_ADDR_FORMAT");
        String[] res = new String[clusterSize];
        res[0] = leaderAddr;
        for (int i = 1; i < clusterSize; i++) {
            res[i] = String.format(workerAddrFormat, i);
        }
        return res;
    }

    static final class ReaderThread extends Thread {

        private InputStream is;
        private boolean error;
        private PyProcess lifeCycle;
        private int processId;

        public ReaderThread(
                String name, InputStream is, boolean error, PyProcess lifeCycle, int processId) {
            super(name + (error ? "-stderr" : "-stdout"));
            this.is = is;
            this.error = error;
            this.lifeCycle = lifeCycle;
            this.processId = processId;
        }

        @Override
        @SuppressWarnings("PMD.UseTryWithResources")
        public void run() {
            try (Scanner scanner = new Scanner(is, StandardCharsets.UTF_8)) {
                while (scanner.hasNext()) {
                    String result = scanner.nextLine();
                    if (result == null) {
                        logger.warn("Got EOF: {}", getName());
                        break;
                    }
                    if (result.contains("Python engine started.")) {
                        logger.info("{}: {}", getName(), result);
                        lifeCycle.setStarted(true, processId);
                        continue;
                    }
                    int metricLoc = result.indexOf("[METRICS]");
                    if (metricLoc != -1) {
                        MODEL_METRIC.info("{}", Metric.parse(result.substring(metricLoc + 9)));
                        continue;
                    }
                    if (result.contains("ModelServerTelemetry:")) {
                        continue;
                    }

                    if (error) {
                        logger.warn("{}: {}", getName(), result);
                    } else {
                        logger.info("{}: {}", getName(), result);
                    }
                }
            } catch (Exception e) {
                logger.error("Couldn't create scanner - {}", getName(), e);
            } finally {
                logger.info("ReaderThread({}) stopped - {}", processId, getName());
                lifeCycle.setStarted(false, processId);
                if (lifeCycle.pyEnv.isMpiMode() && lifeCycle.modelLoaded) {
                    lifeCycle.processExitedAbruptly.set(1);
                    logger.warn("MPI worker may have gone down unexpectedly");
                }
                try {
                    is.close();
                } catch (IOException e) {
                    logger.warn("Failed to close stream for thread - {}", getName(), e);
                }
            }
        }
    }
}
