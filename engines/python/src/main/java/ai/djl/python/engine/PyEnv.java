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
import ai.djl.util.NeuronUtils;
import ai.djl.util.Platform;
import ai.djl.util.Utils;
import ai.djl.util.cuda.CudaUtils;

import io.netty.channel.EventLoopGroup;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/** Python engine environment. */
public class PyEnv {

    static final Logger logger = LoggerFactory.getLogger(PyEnv.class);

    private static int clusterSize;
    private static final String[] MODEL_LOCKED_VARIABLES = {
        "PYTHONHOME", "PYTHONUSERBASE", "PYTHONSTARTUP", "HOME"
    };

    private static String engineCacheDir;
    private static String version;
    private static EventLoopGroup eventLoopGroup;

    private boolean mpiMode;
    private String pythonExecutable;
    private String entryPoint;
    private String recommendedEntryPoint;
    private String handler;
    private int predictTimeout;
    private int modelLoadingTimeout;
    private int tensorParallelDegree;
    private int pipelineParallelDegree;
    private Map<String, String> envs;
    private Map<String, String> initParameters;
    private boolean initialized;

    private boolean failOnInitialize = true;

    private boolean enableVenv;
    private boolean venvCreated;
    private boolean asyncMode;

    /**
     * Constructs a new {@code PyEnv} instance.
     *
     * @param mpiMode true to use MPI launcher
     */
    public PyEnv(boolean mpiMode) {
        this.mpiMode = mpiMode;
        pythonExecutable = Utils.getenv("PYTHON_EXECUTABLE");
        if (pythonExecutable == null) {
            pythonExecutable = "python3";
        }
        handler = "handle";
        envs = new ConcurrentHashMap<>();
        initParameters = new ConcurrentHashMap<>();
    }

    static synchronized void init() {
        if (eventLoopGroup != null) {
            return;
        }

        setClusterSize();
        eventLoopGroup = Connection.newEventLoopGroup();

        Path tmp = null;
        try {
            Platform platform = Platform.detectPlatform("python");
            version = platform.getVersion();
            Path cacheDir = Utils.getEngineCacheDir("python");
            logger.debug("Using cache dir: {}", cacheDir);
            Path path = cacheDir.resolve(version);
            engineCacheDir = path.toAbsolutePath().toString();
            if (Files.exists(path)) {
                return;
            }

            Files.createDirectories(cacheDir);
            tmp = Files.createTempDirectory(cacheDir, "tmp");
            Files.createDirectories(tmp.resolve("djl_python"));
            for (String file : platform.getLibraries()) {
                String libPath = '/' + file;
                logger.info("Extracting {} to cache ...", libPath);
                try (InputStream is = PyEnv.class.getResourceAsStream(libPath)) {
                    if (is == null) {
                        throw new AssertionError("Python engine script not found: " + libPath);
                    }
                    Path f = tmp.resolve(file);
                    Path dir = f.getParent();
                    if (dir == null) {
                        throw new AssertionError("Parent direct cannot be null");
                    }
                    Files.createDirectories(dir);
                    Files.copy(is, f, StandardCopyOption.REPLACE_EXISTING);
                }
            }
            Utils.moveQuietly(tmp, path);
            tmp = null;
        } catch (IOException e) {
            throw new EngineException("Failed to initialize python engine.", e);
        } finally {
            if (tmp != null) {
                Utils.deleteQuietly(tmp);
            }
        }
    }

    static void setClusterSize() {
        if (clusterSize == 0) {
            clusterSize = Integer.parseInt(Utils.getenv("DJL_CLUSTER_SIZE", "1"));
        }
    }

    static int getClusterSize() {
        return clusterSize;
    }

    static boolean isMultiNode() {
        return clusterSize > 1;
    }

    /**
     * Returns whether the python workers serve the metrics of their engine.
     *
     * <p>Off unless the environment variable or system property {@code SERVING_ENGINE_METRICS} is
     * {@code true}.
     *
     * @return {@code true} if the python workers serve the metrics of their engine
     */
    static boolean isEngineMetricsEnabled() {
        return Boolean.parseBoolean(Utils.getEnvOrSystemProperty("SERVING_ENGINE_METRICS"));
    }

    /**
     * Builds the {@code PYTHONPATH} of a worker.
     *
     * <p>Outside Secure Mode the worker's cwd is the model directory, so an empty or relative entry
     * imports from the model whatever else the path holds. In Secure Mode the cwd is the engine
     * cache directory, and such entries are still dropped because they would resolve against
     * whatever directory a child is started in.
     *
     * @param inherited the server's own {@code PYTHONPATH}, or null
     * @param cacheDir the engine cache directory
     * @param modelDir the absolute model directory
     * @param noCustomScripts whether a model may not supply its own Python
     * @return the value to pass to the worker
     */
    static String buildPythonPath(
            String inherited, String cacheDir, String modelDir, boolean noCustomScripts) {
        List<String> entries = new ArrayList<>();
        if (inherited != null) {
            for (String entry : inherited.split(File.pathSeparator, -1)) {
                if (entry.isEmpty() || (noCustomScripts && !new File(entry).isAbsolute())) {
                    continue;
                }
                entries.add(entry);
            }
        }
        entries.add(cacheDir);
        if (!noCustomScripts) {
            // A model.py that is allowed to run may import its siblings.
            entries.add(modelDir);
        }
        return String.join(File.pathSeparator, entries);
    }

    /**
     * Returns whether Secure Mode is on with the custom inference script control listed.
     *
     * <p>The control is a value inside {@code SAGEMAKER_SECURITY_CONTROLS}, not a variable of its
     * own. Read here by name because the secure-mode plugin is not on this module's path.
     *
     * @return true if a model may not supply its own Python
     */
    static boolean customScriptsDisallowed() {
        if (!Boolean.parseBoolean(Utils.getEnvOrSystemProperty("SAGEMAKER_SECURE_MODE"))) {
            return false;
        }
        String controls = Utils.getEnvOrSystemProperty("SAGEMAKER_SECURITY_CONTROLS");
        if (controls == null) {
            return false;
        }
        for (String control : controls.split("\\s*,\\s*")) {
            if ("DISALLOW_CUSTOM_INFERENCE_SCRIPTS".equals(control)) {
                return true;
            }
        }
        return false;
    }

    static String getVersion() {
        return version;
    }

    static String getEngineCacheDir() {
        return engineCacheDir;
    }

    static EventLoopGroup getEventLoopGroup() {
        return eventLoopGroup;
    }

    /**
     * Adds an environment variable.
     *
     * @param key the environment variable name
     * @param value the environment variable value
     */
    public void addEnv(String key, String value) {
        envs.put(key, value);
    }

    /**
     * Adds a model initialization parameter.
     *
     * @param key the environment variable name
     * @param value the environment variable value
     */
    public void addParameter(String key, String value) {
        initParameters.put(key, value);
    }

    /**
     * Returns the python model initialization parameters.
     *
     * @return the python model initialization parameters
     */
    public Map<String, String> getInitParameters() {
        return initParameters;
    }

    /**
     * Creates python virtual environment if needed.
     *
     * @param name the virtual environment name
     */
    public void createVirtualEnv(String name) {
        synchronized (PyEnv.class) {
            if (venvCreated) {
                return;
            }
            Path path = getVenvDir().resolve(name).toAbsolutePath();
            if (Files.exists(path)) {
                logger.info("Virtual environment already exists at {}.", path);
                setPythonExecutable(path.resolve("bin").resolve("python").toString());
                venvCreated = true;
                return;
            }
            String[] cmd = {
                pythonExecutable, "-m", "venv", path.toString(), "--system-site-packages"
            };

            try {
                Process process = new ProcessBuilder(cmd).redirectErrorStream(true).start();
                String logOutput;
                try (InputStream is = process.getInputStream()) {
                    logOutput = Utils.toString(is);
                }
                int ret = process.waitFor();
                logger.debug("{}", logOutput);
                if (ret != 0) {
                    throw new EngineException("Failed to create venv with error code: " + ret);
                }

                logger.info("Python virtual environment created successfully at {}!", path);
                setPythonExecutable(path.resolve("bin").resolve("python").toString());
                venvCreated = true;
            } catch (IOException | InterruptedException e) {
                throw new EngineException("Create venv failed", e);
            }
        }
    }

    /**
     * Deletes python virtual environment.
     *
     * @param name the virtual environment name
     */
    public synchronized void deleteVirtualEnv(String name) {
        Path path = getVenvDir().resolve(name);
        Utils.deleteQuietly(path);
    }

    /**
     * Installs model dependencies if needed.
     *
     * @param modelDir the model directory
     */
    public synchronized void installDependency(Path modelDir) {
        if (initialized) {
            return;
        }
        Path file = modelDir.resolve("requirements.txt");
        if (Files.isRegularFile(file)) {
            List<String> cmd = new ArrayList<>(9);
            cmd.add(pythonExecutable);
            cmd.add("-m");
            cmd.add("pip");
            if (!logger.isDebugEnabled()) {
                cmd.add("-q");
            }
            cmd.add("install");
            cmd.add("-r");
            cmd.add(file.toAbsolutePath().toString());
            Path dir = modelDir.resolve("requirements");
            boolean offline = Utils.isOfflineMode();
            if (Files.isDirectory(dir)) {
                if (offline) {
                    // if folder exists, we assume user want to resolve dependencies in the folder
                    cmd.add("--no-index");
                }
                cmd.add("-f");
                cmd.add(dir.toAbsolutePath().toString());
            } else if (offline) {
                cmd.add("--no-deps");
            }

            try {
                logger.info("Found requirements.txt, start installing Python dependencies...");
                logger.debug("{}", cmd);
                Process process = new ProcessBuilder(cmd).redirectErrorStream(true).start();
                String logOutput;
                try (InputStream is = process.getInputStream()) {
                    logOutput = Utils.toString(is);
                }
                int ret = process.waitFor();
                if (ret == 0) {
                    logger.info("pip install requirements succeed!");
                    logger.debug("{}", logOutput);
                } else {
                    logger.warn("pip install failed with error code: {}", ret);
                    logger.warn("{}", logOutput);
                }
            } catch (IOException | InterruptedException e) {
                logger.warn("pip install requirements failed.", e);
            }
        }
        initialized = true;
    }

    void setMpiMode(boolean mpiMode) {
        this.mpiMode = mpiMode;
    }

    boolean isMpiMode() {
        return mpiMode;
    }

    void setAsyncMode(boolean asyncMode) {
        this.asyncMode = asyncMode;
    }

    boolean isAsyncMode() {
        return asyncMode;
    }

    /**
     * Returns the python executable path.
     *
     * @return the python executable path
     */
    public String getPythonExecutable() {
        return pythonExecutable;
    }

    /**
     * Sets the python executable path.
     *
     * @param pythonExecutable the python executable path
     */
    public void setPythonExecutable(String pythonExecutable) {
        this.pythonExecutable = pythonExecutable;
    }

    /**
     * Returns the master address.
     *
     * @return the master address
     */
    public String getMasterAddr() {
        return Utils.getenv("MASTER_ADDR", "127.0.0.1");
    }

    /**
     * Returns the tensor parallel degree.
     *
     * @return the tensor parallel degree
     */
    public int getTensorParallelDegree() {
        if (tensorParallelDegree == 0) {
            String value = Utils.getenv("TENSOR_PARALLEL_DEGREE");
            if ("max".equals(value)) {
                tensorParallelDegree =
                        getDefaultTensorParallelDegree() / getPipelineParallelDegree();
            } else if (value != null) {
                tensorParallelDegree = Integer.parseInt(value);
            }
        }
        return tensorParallelDegree;
    }

    static int getDefaultTensorParallelDegree() {
        int gpus = CudaUtils.getGpuCount();
        if (gpus > 0) {
            return gpus * clusterSize;
        }
        return NeuronUtils.getNeuronCores();
    }

    /**
     * Sets the tensor parallel degree.
     *
     * @param tensorParallelDegree the tensor parallel degree
     */
    public void setTensorParallelDegree(int tensorParallelDegree) {
        this.tensorParallelDegree = tensorParallelDegree;
    }

    /**
     * Returns the pipeline parallel degree.
     *
     * @return the pipeline parallel degree
     */
    public int getPipelineParallelDegree() {
        if (pipelineParallelDegree == 0) {
            String value = Utils.getenv("PIPELINE_PARALLEL_DEGREE");
            if (value != null) {
                pipelineParallelDegree = Integer.parseInt(value);
            } else {
                // TODO: Use clusterSize as default value of pipelineParallelDegree, but only when
                // supported
                pipelineParallelDegree = 1;
            }
        }

        return pipelineParallelDegree;
    }

    /**
     * Sets the pipeline parallel degree.
     *
     * @param pipelineParallelDegree the pipeline parallel degree
     */
    public void setPipelineParallelDegree(int pipelineParallelDegree) {
        this.pipelineParallelDegree = pipelineParallelDegree;
    }

    int getMpiWorkers() {
        int gpuCount = CudaUtils.getGpuCount();
        String visibleDevices = Utils.getenv("CUDA_VISIBLE_DEVICES");
        if (gpuCount > 0 && visibleDevices != null) {
            int visibleCount = visibleDevices.split(",").length;
            if (visibleCount > gpuCount || visibleCount < 1) {
                throw new AssertionError("Invalid CUDA_VISIBLE_DEVICES: " + visibleDevices);
            }
            gpuCount = visibleCount;
        }
        return gpuCount * clusterSize / (getTensorParallelDegree() * getPipelineParallelDegree());
    }

    /**
     * Returns the model's entrypoint file path.
     *
     * @return the model's entrypoint file path
     */
    public String getEntryPoint() {
        return entryPoint;
    }

    /**
     * Sets the model's entrypoint file path.
     *
     * @param entryPoint the model's entrypoint file path
     */
    public void setEntryPoint(String entryPoint) {
        this.entryPoint = entryPoint;
    }

    /**
     * Returns the lmi recommended entrypoint file path.
     *
     * @return lmi recommended entrypoint file path
     */
    public String getRecommendedEntryPoint() {
        return this.recommendedEntryPoint;
    }

    /**
     * Sets the lmi recommended entrypoint file path.
     *
     * @param recommendedEntryPoint the lmi recommended entrypoint file path
     */
    public void setRecommendedEntryPoint(String recommendedEntryPoint) {
        this.recommendedEntryPoint = recommendedEntryPoint;
    }

    /**
     * Returns the python model's handler function.
     *
     * @return the python file's handler function
     */
    public String getHandler() {
        return handler;
    }

    /**
     * Sets the python model's handler function.
     *
     * @param handler the python file's handler function
     */
    public void setHandler(String handler) {
        this.handler = handler;
    }

    /**
     * Returns the prediction timeout in seconds.
     *
     * @return the prediction timeout in seconds
     */
    public int getPredictTimeout() {
        if (predictTimeout == 0) {
            predictTimeout = getDefaultTimeout("PREDICT_TIMEOUT", 120);
        }
        return predictTimeout;
    }

    /**
     * Sets the prediction timeout in seconds.
     *
     * @param predictTimeout the prediction timeout in seconds
     */
    public void setPredictTimeout(int predictTimeout) {
        this.predictTimeout = predictTimeout;
    }

    /**
     * Returns the model loading timeout in seconds.
     *
     * @return the model loading timeout in seconds
     */
    public int getModelLoadingTimeout() {
        if (modelLoadingTimeout == 0) {
            modelLoadingTimeout = getDefaultTimeout("MODEL_LOADING_TIMEOUT", 240);
        }
        return modelLoadingTimeout;
    }

    /**
     * Returns true to forcibly fail if initialize process in python failed.
     *
     * @return true if forcibly failed
     */
    public boolean isFailOnInitialize() {
        return failOnInitialize;
    }

    /**
     * Enables to forcibly fail if initialize process in python failed.
     *
     * @param failOnInitialize the flag
     */
    public void setFailOnInitialize(boolean failOnInitialize) {
        this.failOnInitialize = failOnInitialize;
    }

    /**
     * Returns whether the python virtual environment is enabled.
     *
     * @return {@code true} if the virtual environment is enabled, {@code false} otherwise.
     */
    public boolean isEnableVenv() {
        return enableVenv;
    }

    /**
     * Sets whether to enable the python virtual environment.
     *
     * @param enableVenv {@code true} to enable the virtual environment, {@code false} to disable
     *     it.
     */
    public void setEnableVenv(boolean enableVenv) {
        this.enableVenv = enableVenv;
    }

    /**
     * Sets the model loading timeout in seconds.
     *
     * @param modelLoadingTimeout the model loading timeout in seconds
     */
    public void setModelLoadingTimeout(int modelLoadingTimeout) {
        this.modelLoadingTimeout = modelLoadingTimeout;
    }

    /**
     * Returns the log level to use in the djl_python logger.
     *
     * @return the log level to use.
     */
    public String getPythonLogLevel() {
        if (logger.isDebugEnabled()) {
            return "debug";
        }
        return "info";
    }

    String[] getEnvironmentVars(Model model) {
        List<String> envList = new ArrayList<>();
        boolean disallowed = customScriptsDisallowed();
        String pythonPath =
                buildPythonPath(
                        Utils.getenv("PYTHONPATH"),
                        engineCacheDir,
                        model.getModelPath().toAbsolutePath().toString(),
                        disallowed);
        Map<String, String> environment =
                buildEnvironment(Utils.getenv(), pythonPath, envs, disallowed);
        for (Map.Entry<String, String> entry : environment.entrySet()) {
            envList.add(entry.getKey() + '=' + entry.getValue());
        }

        return envList.toArray(new String[0]);
    }

    /**
     * Builds the environment of a worker.
     *
     * <p>Outside Secure Mode the model's own {@code env} option is applied last and wins. When
     * custom scripts are disallowed the model may not change how the interpreter finds code, so
     * after applying it:
     *
     * <ul>
     *   <li>{@code PYTHONPATH} is set to {@code pythonPath} again;
     *   <li>{@code PYTHONSAFEPATH=1} keeps the working directory and script directory off the
     *       import path of the worker's children;
     *   <li>{@code PYTHONHOME}, {@code PYTHONUSERBASE} and {@code PYTHONSTARTUP} go back to the
     *       server's own value, or are unset if the server has none.
     * </ul>
     *
     * @param inherited the server's own environment
     * @param pythonPath the worker's {@code PYTHONPATH}
     * @param envs environment variables from the model's {@code env} option
     * @param customScriptsDisallowed whether the model may not supply its own Python
     * @return the worker environment
     */
    static Map<String, String> buildEnvironment(
            Map<String, String> inherited,
            String pythonPath,
            Map<String, String> envs,
            boolean customScriptsDisallowed) {
        Map<String, String> environment = new ConcurrentHashMap<>(inherited);
        environment.put("PYTHONPATH", pythonPath);
        environment.putAll(envs);
        if (customScriptsDisallowed) {
            for (String name : MODEL_LOCKED_VARIABLES) {
                String value = inherited.get(name);
                if (value == null) {
                    environment.remove(name);
                } else {
                    environment.put(name, value);
                }
            }
            environment.put("PYTHONPATH", pythonPath);
            environment.put("PYTHONSAFEPATH", "1");
        }
        return environment;
    }

    private static int getDefaultTimeout(String key, int def) {
        String timeout = Utils.getenv(key);
        if (timeout == null) {
            return def;
        }
        try {
            return Integer.parseInt(timeout);
        } catch (NumberFormatException e) {
            logger.warn("Invalid timeout value: {}.", timeout);
        }
        return def;
    }

    /**
     * Utility function to get python virtual env directory.
     *
     * @return DJL venv directory
     */
    private Path getVenvDir() {
        String venvDir = Utils.getEnvOrSystemProperty("DJL_VENV_DIR");
        if (venvDir == null || venvDir.isEmpty()) {
            return Utils.getCacheDir().resolve("venv");
        }
        return Paths.get(venvDir);
    }
}
