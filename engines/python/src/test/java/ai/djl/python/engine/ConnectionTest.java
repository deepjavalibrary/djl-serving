/*
 * Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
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

import ai.djl.Device;
import ai.djl.Model;
import ai.djl.ModelException;
import ai.djl.util.Utils;

import io.netty.channel.epoll.Epoll;
import io.netty.channel.kqueue.KQueue;

import org.testng.Assert;
import org.testng.SkipException;
import org.testng.annotations.AfterClass;
import org.testng.annotations.AfterMethod;
import org.testng.annotations.BeforeClass;
import org.testng.annotations.Test;

import java.io.File;
import java.io.IOException;
import java.lang.reflect.Field;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.attribute.FileTime;
import java.time.Instant;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.TimeUnit;

public class ConnectionTest {

    private static final String SWITCH = "SERVING_ENGINE_METRICS";
    private static final int PORT = 29876;

    @BeforeClass
    public void setUp() {
        System.setProperty("ENGINE_CACHE_DIR", "build/cache");
        if (System.getenv(SWITCH) != null) {
            throw new SkipException(SWITCH + " is set in the environment.");
        }
    }

    @AfterClass
    public void tearDown() {
        System.clearProperty("ENGINE_CACHE_DIR");
    }

    @AfterMethod(alwaysRun = true)
    public void clearSwitch() {
        System.clearProperty(SWITCH);
    }

    @Test
    public void testStartCommandWithoutEngineMetrics() throws IOException, ModelException {
        try (Model model = newModel()) {
            PyEnv pyEnv = new PyEnv(false);
            String[] expected = currentCommand(pyEnv, model, 19101);
            Assert.assertEquals(
                    Connection.getPythonStartCmd(pyEnv, model, 0, 19101, null), expected);
            Assert.assertEquals(expected.length, 19);

            for (String value : new String[] {"", "false", "FALSE", "0", "no", "tru"}) {
                System.setProperty(SWITCH, value);
                Assert.assertEquals(
                        Connection.getPythonStartCmd(pyEnv, model, 0, 19101, null),
                        expected,
                        value);
            }
        }
    }

    @Test
    public void testStartCommandWithEngineMetrics() throws IOException, ModelException {
        try (Model model = newModel()) {
            PyEnv pyEnv = new PyEnv(false);
            String[] current = currentCommand(pyEnv, model, 19102);
            for (String value : new String[] {"true", "TRUE", "True"}) {
                System.setProperty(SWITCH, value);
                String[] actual = Connection.getPythonStartCmd(pyEnv, model, 0, 19102, null);
                if (hasUnixSockets()) {
                    // everything else stays as it is, the arguments are appended
                    Assert.assertEquals(actual.length, 21, value);
                    Assert.assertEquals(Arrays.copyOf(actual, 19), current, value);
                    Assert.assertEquals(actual[19], "--metrics-sock-name");
                    Assert.assertEquals(
                            actual[20],
                            System.getProperty("java.io.tmpdir") + "/djl_sock.19102.metrics");
                } else {
                    // no Unix sockets (Windows): no exporter
                    Assert.assertEquals(actual, current, value);
                }
            }
        }
    }

    @Test
    public void testStartCommandInMpiMode() throws IOException, ModelException {
        try (Model model = newModel()) {
            PyEnv pyEnv = new PyEnv(true);
            pyEnv.setTensorParallelDegree(1);
            String[] current = Connection.getPythonStartCmd(pyEnv, model, 0, 19103, null);
            Assert.assertEquals(current.length, 47);

            System.setProperty(SWITCH, "true");
            String[] actual = Connection.getPythonStartCmd(pyEnv, model, 0, 19103, null);
            Assert.assertEquals(actual, current);
            Assert.assertFalse(Arrays.asList(actual).contains("--metrics-sock-name"));
        }
    }

    @Test
    public void testStartCommandInMultiNodeMode() throws Exception {
        Field field = PyEnv.class.getDeclaredField("clusterSize");
        field.setAccessible(true);
        int clusterSize = field.getInt(null);
        try (Model model = newModel()) {
            PyEnv pyEnv = new PyEnv(true);
            pyEnv.setTensorParallelDegree(2);
            String[] hosts = {"host0", "host1"};
            field.setInt(null, 2);
            String[] current = Connection.getPythonStartCmd(pyEnv, model, 0, 19104, hosts);
            Assert.assertEquals(current.length, 51);

            System.setProperty(SWITCH, "true");
            String[] actual = Connection.getPythonStartCmd(pyEnv, model, 0, 19104, hosts);
            Assert.assertEquals(actual, current);
            Assert.assertFalse(Arrays.asList(actual).contains("--metrics-sock-name"));
        } finally {
            field.setInt(null, clusterSize);
        }
    }

    @Test
    public void testMetricsSocketPath() {
        if (!hasUnixSockets()) {
            throw new SkipException("Unix sockets are not available.");
        }
        String tmp = System.getProperty("java.io.tmpdir");
        Connection connection =
                new Connection(new PyEnv(false), 45104, -1, "127.0.0.1", null, null);
        Assert.assertEquals(connection.getPort(), 19000 + 45104);
        Assert.assertEquals(connection.getMetricsSocketPath(), tmp + "/djl_sock.64104.metrics");

        // MPI workers are not started with an exporter
        Connection mpi = new Connection(new PyEnv(true), 45105, 0, "127.0.0.1", null, null);
        Assert.assertNull(mpi.getMetricsSocketPath());
    }

    @Test
    public void testStartRemovesLeftoverMetricsSocket() throws IOException, ModelException {
        if (!hasUnixSockets()) {
            throw new SkipException("Unix sockets are not available.");
        }
        Path off = Paths.get(System.getProperty("java.io.tmpdir"), "djl_sock.64107.metrics");
        Path on = Paths.get(System.getProperty("java.io.tmpdir"), "djl_sock.64108.metrics");
        Utils.deleteQuietly(off);
        Utils.deleteQuietly(on);
        Files.createFile(off);
        Files.createFile(on);
        try (Model model = newModel()) {
            PyEnv pyEnv = new PyEnv(false);
            // switched off: nothing is touched
            Process process = Connection.startPython(pyEnv, model, 0, 64107, null);
            process.destroyForcibly();
            Assert.assertTrue(Files.isRegularFile(off));

            // switched on: the python process creates the socket, a leftover has to go
            System.setProperty(SWITCH, "true");
            process = Connection.startPython(pyEnv, model, 0, 64108, null);
            try {
                // a socket that the new python process may have created by now is no regular file
                Assert.assertFalse(Files.isRegularFile(on));
            } finally {
                process.destroyForcibly();
            }
        } finally {
            Utils.deleteQuietly(off);
            Utils.deleteQuietly(on);
        }
    }

    @Test
    public void testDisconnectRemovesMetricsSocket() throws IOException {
        if (!hasUnixSockets()) {
            throw new SkipException("Unix sockets are not available.");
        }
        Connection connection =
                new Connection(new PyEnv(false), 45106, -1, "127.0.0.1", null, null);
        // a killed python process leaves both files behind
        Path request = Paths.get(System.getProperty("java.io.tmpdir"), "djl_sock.64106");
        Path metrics = Paths.get(connection.getMetricsSocketPath());
        Utils.deleteQuietly(request);
        Utils.deleteQuietly(metrics);
        Files.createFile(request);
        Files.createFile(metrics);
        try {
            connection.disconnect();
            Assert.assertFalse(Files.exists(request));
            Assert.assertFalse(Files.exists(metrics));
            // nothing to remove the second time
            connection.disconnect();
        } finally {
            Utils.deleteQuietly(request);
            Utils.deleteQuietly(metrics);
        }
    }

    private static String sockPath(int port) {
        return System.getProperty("java.io.tmpdir") + "/djl_sock." + port;
    }

    /** Starts a process whose command line looks like a python worker for the given socket. */
    private static Process startFakeWorker(String sock) throws IOException {
        return new ProcessBuilder(
                        "sh",
                        "-c",
                        "sleep 60; true",
                        "/x/djl_python_engine.py",
                        "--sock-name",
                        sock)
                .start();
    }

    private static Path writePidFile(String name, long pid, Instant mtime) throws IOException {
        Path file = Paths.get(System.getProperty("java.io.tmpdir"), name);
        Files.writeString(file, String.valueOf(pid));
        Files.setLastModifiedTime(file, FileTime.from(mtime));
        return file;
    }

    @Test
    public void testIsDanglingWorker() throws IOException, InterruptedException {
        String sock = sockPath(PORT);
        Process p = startFakeWorker(sock);
        try {
            ProcessHandle h = p.toHandle();
            Thread.sleep(100);
            Instant later = Instant.now().plusSeconds(5);
            if (h.info().startInstant().isEmpty() || h.info().arguments().isEmpty()) {
                // platform can't inspect process: never kill
                Assert.assertFalse(Connection.isDanglingWorker(h, later, sock));
                return;
            }
            Assert.assertTrue(Connection.isDanglingWorker(h, later, sock));
            // pid file written before the process started -> PID was reused
            Instant earlier = Instant.now().minusSeconds(3600);
            Assert.assertFalse(Connection.isDanglingWorker(h, earlier, sock));
            // process started shortly after the pid file was written -> PID was reused
            Instant justBefore = h.info().startInstant().get().minusMillis(500);
            Assert.assertFalse(Connection.isDanglingWorker(h, justBefore, sock));
            // live sibling worker serving another socket
            Assert.assertFalse(Connection.isDanglingWorker(h, later, sockPath(PORT + 1)));
            // never kill ourselves
            Assert.assertFalse(
                    Connection.isDanglingWorker(ProcessHandle.current(), later, sockPath(PORT)));
        } finally {
            p.destroyForcibly().waitFor(10, TimeUnit.SECONDS);
        }
    }

    @Test
    public void testCleanupDoesNotKillReusedPid() throws IOException, InterruptedException {
        // A live sibling worker (port PORT + 1), whose PID is reused in a stale pid file of PORT
        Process sibling = startFakeWorker(sockPath(PORT + 1));
        Process unrelated = new ProcessBuilder("sleep", "60").start();
        try {
            Instant beforeReboot = Instant.now().minusSeconds(3600);
            Path f1 = writePidFile("djl_sock." + PORT + ".pid", sibling.pid(), beforeReboot);
            Path f2 = writePidFile("djl_sock." + PORT + ".1.pid", unrelated.pid(), Instant.now());
            Connection.cleanupDanglingProcesses(PORT);

            Assert.assertFalse(Files.exists(f1));
            Assert.assertFalse(Files.exists(f2));
            Assert.assertFalse(sibling.waitFor(500, TimeUnit.MILLISECONDS));
            Assert.assertTrue(sibling.isAlive());
            Assert.assertTrue(unrelated.isAlive());
        } finally {
            sibling.destroyForcibly().waitFor(10, TimeUnit.SECONDS);
            unrelated.destroyForcibly().waitFor(10, TimeUnit.SECONDS);
        }
    }

    @Test
    public void testCleanupKillsDanglingWorker() throws IOException, InterruptedException {
        Process dangling = startFakeWorker(sockPath(PORT));
        try {
            Thread.sleep(100);
            ProcessHandle.Info info = dangling.toHandle().info();
            Path f = writePidFile("djl_sock." + PORT + ".pid", dangling.pid(), Instant.now());
            Connection.cleanupDanglingProcesses(PORT);
            Assert.assertFalse(Files.exists(f));
            if (info.startInstant().isPresent() && info.arguments().isPresent()) {
                Assert.assertTrue(dangling.waitFor(10, TimeUnit.SECONDS));
            }
        } finally {
            dangling.destroyForcibly().waitFor(10, TimeUnit.SECONDS);
        }
    }

    /** Builds the command line as it was before engine metrics, for a CPU model and no MPI. */
    private static String[] currentCommand(PyEnv pyEnv, Model model, int port) {
        boolean uds = hasUnixSockets();
        String sock = System.getProperty("java.io.tmpdir") + "/djl_sock." + port;
        return new String[] {
            pyEnv.getPythonExecutable(),
            PyEnv.getEngineCacheDir() + "/djl_python_engine.py",
            "--sock-type",
            uds ? "unix" : "tcp",
            uds ? "--sock-name" : "--port",
            uds ? sock : String.valueOf(port),
            "--model-dir",
            model.getModelPath().toAbsolutePath().toString(),
            "--entry-point",
            "",
            "--device-id",
            "-1",
            "--cluster-size",
            String.valueOf(PyEnv.getClusterSize()),
            "--recommended-entry-point",
            "",
            "--log-level",
            pyEnv.getPythonLogLevel(),
            "--no-async-mode"
        };
    }

    private static boolean hasUnixSockets() {
        return Epoll.isAvailable() || KQueue.isAvailable();
    }

    private static Model newModel() throws IOException, ModelException {
        Model model = Model.newInstance("probe", Device.cpu(), "Python");
        model.load(Paths.get("src/test/resources/echo"));
        return model;
    }

    @Test
    public void testWorkingDirectoryOfWorker() {
        File model = new File("/opt/ml/model");
        Assert.assertEquals(Connection.getWorkingDirectory(model, "/cache/python", false), model);
        Assert.assertEquals(
                Connection.getWorkingDirectory(model, "/cache/python", true),
                new File("/cache/python"));
    }

    @Test
    public void testStartedWorkerLeavesModelDirWhenCustomScriptsAreDisallowed()
            throws IOException, ModelException {
        // Children started with python -c, -m or spawn import from the working directory first.
        Path procRoot = Paths.get("/proc");
        if (!Files.isDirectory(procRoot.resolve("self"))) {
            throw new SkipException("/proc is not available.");
        }
        String[] names = {"SAGEMAKER_SECURE_MODE", "SAGEMAKER_SECURITY_CONTROLS"};
        for (String name : names) {
            if (System.getenv(name) != null) {
                throw new SkipException(name + " is set in the environment.");
            }
        }
        Path modelDir = Paths.get("src/test/resources/echo").toRealPath();
        Path cacheDir = Paths.get(PyEnv.getEngineCacheDir()).toRealPath();
        try (Model model = newModel()) {
            // the model asks for the safe path to be off; only Secure Mode may override that
            PyEnv pyEnv = new PyEnv(false);
            pyEnv.addEnv("PYTHONSAFEPATH", "0");

            Process process = Connection.startPython(pyEnv, model, 0, 64109, null);
            try {
                Assert.assertEquals(workingDirectory(process), modelDir);
                Assert.assertEquals(environment(process).get("PYTHONSAFEPATH"), "0");
            } finally {
                stop(process, 64109);
            }

            System.setProperty("SAGEMAKER_SECURE_MODE", "true");
            System.setProperty("SAGEMAKER_SECURITY_CONTROLS", "DISALLOW_CUSTOM_INFERENCE_SCRIPTS");
            process = Connection.startPython(pyEnv, model, 0, 64110, null);
            try {
                Assert.assertEquals(workingDirectory(process), cacheDir);
                Map<String, String> environment = environment(process);
                Assert.assertEquals(environment.get("PYTHONSAFEPATH"), "1");
                String[] entries = environment.get("PYTHONPATH").split(File.pathSeparator);
                Assert.assertTrue(Arrays.asList(entries).contains(PyEnv.getEngineCacheDir()));
                Assert.assertFalse(Arrays.asList(entries).contains(modelDir.toString()));
            } finally {
                stop(process, 64110);
            }
        } finally {
            for (String name : names) {
                System.clearProperty(name);
            }
        }
    }

    private static Path workingDirectory(Process process) throws IOException {
        return Files.readSymbolicLink(Paths.get("/proc/" + process.pid() + "/cwd"));
    }

    private static Map<String, String> environment(Process process) throws IOException {
        byte[] bytes = Files.readAllBytes(Paths.get("/proc/" + process.pid() + "/environ"));
        Map<String, String> environment = new HashMap<>();
        for (String entry : new String(bytes, StandardCharsets.UTF_8).split("\0")) {
            int index = entry.indexOf('=');
            if (index > 0) {
                environment.put(entry.substring(0, index), entry.substring(index + 1));
            }
        }
        return environment;
    }

    private static void stop(Process process, int port) {
        try {
            process.destroyForcibly().waitFor(10, TimeUnit.SECONDS);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
        Utils.deleteQuietly(Paths.get(sockPath(port)));
    }
}
