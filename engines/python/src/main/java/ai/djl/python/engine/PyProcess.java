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
import ai.djl.metric.Metric;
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
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.locks.ReentrantLock;
import java.util.function.Consumer;

class PyProcess {

    static final Logger logger = LoggerFactory.getLogger(PyProcess.class);
    static final Logger MODEL_METRIC = LoggerFactory.getLogger("model_metric");

    private static final long RETRY_DELAY_MILLIS = 1000;
    // the workers of a model share its failure count
    private static final Object FAILURE_COUNT_LOCK = new Object();
    // not the common pool, which /ping uses: a restart holds its thread while the model loads
    private static final ExecutorService RESTARTS =
            Executors.newCachedThreadPool(
                    r -> {
                        Thread t = Executors.defaultThreadFactory().newThread(r);
                        t.setDaemon(true);
                        return t;
                    });

    private PyEnv pyEnv;
    private Model model;
    private int workerId;
    private String[] hosts;

    // read outside lifecycleLock by restartFailedProcess, for the exit code
    private volatile Process process; // NOPMD
    private String pid;
    private List<Connection> connections;
    private CountDownLatch latch;
    private volatile boolean started; // NOPMD
    private volatile boolean modelLoaded; // NOPMD
    private volatile boolean modelUnrecoverable; // NOPMD
    // the restartCount of the process that last became ready to serve requests
    private volatile int readyId = -1; // NOPMD
    // set while restartPythonProcess starts a process, which decides modelUnrecoverable itself
    private volatile boolean retryingStart; // NOPMD
    private AtomicInteger restartCount;
    private CompletableFuture<Void> restartFuture;
    private boolean passiveWorkersMode;
    private RollingBatch rollingBatch;
    private AsyncRequestManager asyncRequestManager;
    private AtomicInteger processExitedAbruptly;
    // calls of predictStandard that run
    private final AtomicInteger requests = new AtomicInteger();
    // starts and stops the python process, and is held while the model loads
    private final ReentrantLock lifecycleLock = new ReentrantLock();
    // held by setStarted, and by a stop while it moves restartCount
    private final Object startedLock = new Object();
    // not lifecycleLock, which is held while the model loads
    private final Object engineMetricsLock = new Object();
    private String engineMetricsLabel;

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

    /**
     * Restarts the python process of an async mode worker whose connection closed, as {@link
     * #onProcessExit} does when the process exits.
     *
     * <p>Runs on the connection's event loop, which must not wait: a start holds {@code
     * lifecycleLock} while it waits for this event loop to close the connection of a process that
     * died during its model load. The restart runs on the restart pool instead.
     *
     * <p>As in {@link #predictStandard}, the process restarted is the one that last became ready:
     * the start of a process that dies during its model load handles that failure itself, and a
     * stop moves {@code restartCount} past the process whose connection it closes, so unloading a
     * model neither counts a failure nor starts a new process. The close of a connection while the
     * connections are open belongs to a process already replaced, and is left alone too.
     *
     * <p>The process is no longer ready from the close on, so the requests that arrive before the
     * restart stops it are refused as by a stopped process. A request whose send meets the closed
     * connection is refused the same way by {@link AsyncRequestManager#addInput}, which restarts
     * the process as {@link #predictStandard} does after a failed request. Whichever of the two
     * comes second finds the process stopped and does nothing.
     */
    void restartPythonWorkerAsyncMode() {
        // readyId is set after the connections open, so these are the connections of process id
        // or of a later one
        int id = readyId;
        if (isConnected()) {
            return;
        }
        setStarted(false, id);
        RESTARTS.execute(() -> restartFailedProcess(id, true));
    }

    /**
     * Returns whether every connection to the python process is open.
     *
     * @return true if every connection is open
     */
    boolean isConnected() {
        return connections.stream().allMatch(Connection::isConnected);
    }

    /**
     * Returns the {@code restartCount} of the process that last became ready.
     *
     * @return the id of the process that last became ready
     */
    int getReadyId() {
        return readyId;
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
        int id = readyId;
        requests.incrementAndGet();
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

            return output;
        } catch (Throwable e) { // use Throwable to workaround spotbug false alarm
            logger.error("predict[init={}] exception: {}", initialLoad, e.getClass().getName());
            if (initialLoad) {
                stopPythonProcess(false);
                if (!retryingStart) {
                    modelUnrecoverable = true;
                }
            } else {
                restartFailedProcess(id);
            }
            if (e instanceof EngineException) {
                throw (EngineException) e;
            }
            throw new EngineException(e);
        } finally {
            requests.decrementAndGet();
        }
    }

    /**
     * Stops the python process as failed and starts a new one in the background.
     *
     * <p>The failure counts toward the model's {@code retry_threshold}. Nothing happens once the
     * process {@code id} has been stopped, so a crash that both a request and the end of the
     * process output see is counted and restarted once, and the caller never waits for a restart
     * that another thread started.
     *
     * @param id the {@code restartCount} of the failed process
     * @return true if this call restarted the process
     */
    boolean restartFailedProcess(int id) {
        return restartFailedProcess(id, false);
    }

    private boolean restartFailedProcess(int id, boolean exited) {
        // without the lock: the exit of a process can be reaped up to a second after its output
        // ends, and a start or stop waits for the lock meanwhile
        Integer code = exited && id == restartCount.get() ? exitCode(process) : null;
        try {
            // restartCount only grows, so a stopped process stays stopped
            while (id == restartCount.get()) {
                if (lifecycleLock.tryLock(100, TimeUnit.MILLISECONDS)) {
                    try {
                        if (id != restartCount.get()) {
                            return false;
                        }
                        // before the stop, which ends a request that waits for the process
                        boolean idle = isIdle();
                        if (exited) {
                            if (code == null) {
                                // the process still ran a second after its output or its
                                // connection ended; the stop below ends it
                                logger.warn(
                                        "Python process {} stopped responding: its output or its"
                                                + " connection ended",
                                        pid);
                            } else {
                                logger.warn(
                                        "Python process {} exited unexpectedly with code {}",
                                        pid,
                                        code);
                            }
                        }
                        stopPythonProcess(true);
                        if (exited && idle && isRetryExhausted()) {
                            // a process that dies again after every start would be restarted
                            // without end. An exit during a request is restarted as a crash
                            // during a request is, which the threshold does not stop
                            modelUnrecoverable = true;
                            logger.error("Python process exited, no retry left");
                            return false;
                        }
                        logger.info("Restart python process ...");
                        int stopped = restartCount.get();
                        restartFuture =
                                CompletableFuture.runAsync(
                                        () -> restartPythonProcess(stopped), RESTARTS);
                        if (!restartsOnExit()) {
                            // the monitor flags a new process that dies before its restart is
                            // done, for the next request to restart it. Where onProcessExit
                            // restarts the process, the flag would count and restart the same
                            // death a second time, and a death before the model is loaded fails
                            // the start, which is retried
                            CompletableFuture.runAsync(this::monitorRestart, RESTARTS);
                        }
                        return true;
                    } finally {
                        lifecycleLock.unlock();
                    }
                }
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
        return false;
    }

    /**
     * Starts the python process until it starts, the failures exceed the model's {@code
     * retry_threshold}, or the process is stopped or restarted elsewhere.
     *
     * <p>Every failed start counts as a failure, so a process that cannot start marks the model as
     * failed once the retries are exhausted. The process is then unrecoverable and its worker
     * terminates on the next request, as it does when a start fails with an {@link Error} or the
     * wait between two starts is interrupted.
     *
     * @param id the {@code restartCount} after the failed process was stopped
     */
    private void restartPythonProcess(int id) {
        int expected = id;
        while (true) {
            lifecycleLock.lock();
            try {
                if (expected != restartCount.get()) {
                    return;
                }
                retryingStart = true;
                processExitedAbruptly.set(0);
                startPythonProcess();
                return;
            } catch (EngineException e) {
                expected = restartCount.get();
                if (isRetryExhausted()) {
                    modelUnrecoverable = true;
                    logger.error("Failed to restart python process, no retry left", e);
                    return;
                }
                logger.warn("Failed to restart python process, retrying ...", e);
            } catch (Throwable t) {
                // anything but an EngineException, such as an Error, would end the retries silently
                modelUnrecoverable = true;
                logger.error("Failed to restart python process", t);
                return;
            } finally {
                retryingStart = false;
                lifecycleLock.unlock();
            }
            // wait without the lock, so that cleanUp() can stop the retries
            try {
                Thread.sleep(RETRY_DELAY_MILLIS);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                // the retries end here, so the worker terminates on its next request
                modelUnrecoverable = true;
                logger.error("Restart of python process interrupted", e);
                return;
            }
        }
    }

    private boolean isIdle() {
        // async mode requests do not run through predictStandard
        return requests.get() == 0 && (asyncRequestManager == null || asyncRequestManager.isIdle());
    }

    private boolean isRetryExhausted() {
        // the same threshold ModelInfo uses to mark the model as failed
        int def = Integer.parseInt(Utils.getenv("SERVING_RETRY_THRESHOLD", "0"));
        int threshold = model.intProperty("retry_threshold", def);
        return model.intProperty("failed", 0) > threshold;
    }

    /**
     * Restarts the python process if it exited, or its output ended, without the model server
     * stopping it.
     *
     * <p>Both are watched because either can come without the other: a process that dies while
     * processes it started still hold its output is seen by its exit only. Whichever comes second
     * finds the process already restarted and does nothing.
     *
     * <p>{@link #predictStandard} counts and restarts a process that crashes during a request,
     * although outside rolling-batch mode the model server's worker that ran the request then
     * terminates, which stops the new process. This covers a crash while the worker is idle, which
     * would otherwise leave the worker failing every request while {@code /ping} reports healthy.
     * In async mode, where requests do not run through {@link #predictStandard}, the close of a
     * connection restarts the process the same way, through {@link
     * #restartPythonWorkerAsyncMode()}, in MPI mode too. Outside async mode, MPI mode restarts
     * through {@link #hasProcessExitedAbruptly()}, so it is left to that path.
     *
     * <p>Once the failures exceed the model's {@code retry_threshold}, a process that exits while
     * no request runs, async mode requests included, is left stopped and unrecoverable, as one
     * whose starts keep failing is, so its worker terminates on the next request. An exit while a
     * request runs is restarted, as a crash during a request is.
     *
     * @param id the {@code restartCount} the process was started with
     */
    void onProcessExit(int id) {
        if (restartsOnExit()) {
            restartFailedProcess(id, true);
        }
    }

    /**
     * Returns whether {@link #onProcessExit} restarts the process, which it does outside of MPI
     * mode.
     */
    private boolean restartsOnExit() {
        return !pyEnv.isMpiMode();
    }

    /**
     * Returns the exit code of the process, waiting up to a second for its exit.
     *
     * @param process the process, or {@code null}
     * @return the exit code, or {@code null} if the process still runs, there is none, or the
     *     caller is interrupted
     */
    static Integer exitCode(Process process) {
        try {
            // the output of a process ends just before its exit is reaped
            if (process != null && process.waitFor(1, TimeUnit.SECONDS)) {
                return process.exitValue();
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
        return null;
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

    void startPythonProcess() {
        lifecycleLock.lock();
        try {
            doStartPythonProcess();
        } finally {
            lifecycleLock.unlock();
        }
    }

    private void doStartPythonProcess() {
        boolean loaded = false;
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
            // not on the thread that completes onExit, usually a common pool thread: the callback
            // waits for the lock for as long as a start of this process holds it
            process.onExit().thenRunAsync(() -> onProcessExit(id), RESTARTS);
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
            readyId = id; // before modelLoaded, so a request that sees it ready reads this id
            modelLoaded = true;
            loaded = true;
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
            // where onProcessExit restarts the process, a process that ends after its model
            // loaded is left to it, as one that ends later is: stopping it here would count the
            // failure with nothing to restart the process
            if (!loaded || (!started && !restartsOnExit())) {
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

    void stopPythonProcess(boolean error) {
        lifecycleLock.lock();
        try {
            doStopPythonProcess(error);
        } finally {
            lifecycleLock.unlock();
        }
    }

    private void doStopPythonProcess(boolean error) {
        // count the failure first: restartFailedProcess returns without the lock once restartCount
        // has changed, and its caller then sees the failure counted
        int failures = 0;
        if (error) {
            synchronized (FAILURE_COUNT_LOCK) {
                failures = model.intProperty("failed", 0);
                model.setProperty("failed", String.valueOf(failures + 1));
            }
        }
        synchronized (startedLock) {
            restartCount.getAndIncrement();
        }
        logger.info("Stop process: {}:{}, failure={}", workerId, pid, error);
        if (error) {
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
        // under the lock that a stop moves restartCount with: a reader of a process that is being
        // replaced, which checked the id just before the stop, would otherwise change the flag or
        // release the latch of the start that comes next
        synchronized (startedLock) {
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

    int getRestartCount() {
        return restartCount.get();
    }

    ProcessHandle getProcessHandle() {
        lifecycleLock.lock();
        try {
            return process == null ? null : process.toHandle();
        } finally {
            lifecycleLock.unlock();
        }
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
                lifeCycle.onProcessExit(processId);
                try {
                    is.close();
                } catch (IOException e) {
                    logger.warn("Failed to close stream for thread - {}", getName(), e);
                }
            }
        }
    }
}
