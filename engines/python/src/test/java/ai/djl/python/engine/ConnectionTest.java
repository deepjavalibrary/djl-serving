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

import org.testng.Assert;
import org.testng.annotations.Test;

import java.io.IOException;
import java.lang.reflect.Proxy;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.attribute.FileTime;
import java.time.Instant;
import java.util.Optional;
import java.util.concurrent.TimeUnit;

/**
 * Stale pid file tests from djl-serving#3098 (master commit 6df01f8). The engine metrics tests that
 * share this file on master are left out, because this branch has no engine metrics. The tests
 * after {@link #testCleanupKillsDanglingWorker} are not on master: they cover the invalid pid file
 * and process info branches that the upstream tests do not reach.
 */
public class ConnectionTest {

    private static final int PORT = 29876;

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

    /**
     * Returns a handle that reports the given process info, for cases a real process can't give.
     */
    private static ProcessHandle fakeHandle(
            long pid, Instant start, String[] args, String commandLine) {
        ProcessHandle.Info info =
                (ProcessHandle.Info)
                        Proxy.newProxyInstance(
                                ConnectionTest.class.getClassLoader(),
                                new Class<?>[] {ProcessHandle.Info.class},
                                (proxy, method, params) -> {
                                    switch (method.getName()) {
                                        case "startInstant":
                                            return Optional.ofNullable(start);
                                        case "arguments":
                                            return Optional.ofNullable(args);
                                        case "commandLine":
                                            return Optional.ofNullable(commandLine);
                                        default:
                                            return Optional.empty();
                                    }
                                });
        return (ProcessHandle)
                Proxy.newProxyInstance(
                        ConnectionTest.class.getClassLoader(),
                        new Class<?>[] {ProcessHandle.class},
                        (proxy, method, params) -> {
                            switch (method.getName()) {
                                case "pid":
                                    return pid;
                                case "info":
                                    return info;
                                default:
                                    throw new UnsupportedOperationException(method.getName());
                            }
                        });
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

    @Test
    public void testCleanupRemovesInvalidPidFile() throws IOException {
        // e.g. a worker killed after it truncated its pid file but before it wrote its pid
        Path empty = Paths.get(System.getProperty("java.io.tmpdir"), "djl_sock." + PORT + ".pid");
        Files.writeString(empty, "");
        Path garbled =
                Paths.get(System.getProperty("java.io.tmpdir"), "djl_sock." + PORT + ".1.pid");
        Files.writeString(garbled, "abc");
        Connection.cleanupDanglingProcesses(PORT); // must not throw
        Assert.assertFalse(Files.exists(empty));
        Assert.assertFalse(Files.exists(garbled));
    }

    @Test
    public void testCleanupLeavesOtherPortsAlone() throws IOException {
        String tmp = System.getProperty("java.io.tmpdir");
        Path otherPort = Paths.get(tmp, "djl_sock." + (PORT + 1) + ".pid");
        Path samePrefix = Paths.get(tmp, "djl_sock." + PORT + "0.pid");
        try {
            Files.writeString(otherPort, "abc");
            Files.writeString(samePrefix, "abc");
            Connection.cleanupDanglingProcesses(PORT);
            Assert.assertTrue(Files.exists(otherPort));
            Assert.assertTrue(Files.exists(samePrefix));
        } finally {
            Files.deleteIfExists(otherPort);
            Files.deleteIfExists(samePrefix);
        }
    }

    @Test
    public void testIsDanglingWorkerNeedsEngineAndSocketArgs()
            throws IOException, InterruptedException {
        String sock = sockPath(PORT);
        // serves the socket, but is not a python engine
        Process other =
                new ProcessBuilder("sh", "-c", "sleep 60; true", "/x/other.py", "--sock-name", sock)
                        .start();
        // a python engine with nothing after --sock-name
        Process noValue =
                new ProcessBuilder(
                                "sh",
                                "-c",
                                "sleep 60; true",
                                "/x/djl_python_engine.py",
                                "--sock-name")
                        .start();
        try {
            Thread.sleep(100);
            Instant later = Instant.now().plusSeconds(5);
            Assert.assertFalse(Connection.isDanglingWorker(other.toHandle(), later, sock));
            Assert.assertFalse(Connection.isDanglingWorker(noValue.toHandle(), later, sock));
        } finally {
            other.destroyForcibly().waitFor(10, TimeUnit.SECONDS);
            noValue.destroyForcibly().waitFor(10, TimeUnit.SECONDS);
        }
    }

    @Test
    public void testIsDanglingWorkerWithLimitedProcessInfo() {
        // a fixed path: the command line fallback splits on whitespace
        String sock = "/tmp/djl_sock." + PORT;
        Instant start = Instant.now().minusSeconds(60);
        Instant fileTime = Instant.now();
        long pid = ProcessHandle.current().pid() + 1;
        String[] args = {"/x/djl_python_engine.py", "--sock-name", sock};
        String cmd = "python3 /x/djl_python_engine.py --sock-name " + sock;

        Assert.assertTrue(
                Connection.isDanglingWorker(fakeHandle(pid, start, args, null), fileTime, sock));
        // start time unknown, e.g. the process exited in the meantime
        Assert.assertFalse(
                Connection.isDanglingWorker(fakeHandle(pid, null, args, null), fileTime, sock));
        // neither the arguments nor the command line can be read
        Assert.assertFalse(
                Connection.isDanglingWorker(fakeHandle(pid, start, null, null), fileTime, sock));
        // only the command line can be read
        Assert.assertTrue(
                Connection.isDanglingWorker(fakeHandle(pid, start, null, cmd), fileTime, sock));
        Assert.assertFalse(
                Connection.isDanglingWorker(
                        fakeHandle(pid, start, null, cmd), fileTime, "/tmp/djl_sock.1"));
        // no --sock-name, even though the first argument is the socket path
        String[] noFlag = {sock, "/x/djl_python_engine.py"};
        Assert.assertFalse(
                Connection.isDanglingWorker(fakeHandle(pid, start, noFlag, null), fileTime, sock));
        // our own pid, even with a matching command line
        long self = ProcessHandle.current().pid();
        Assert.assertFalse(
                Connection.isDanglingWorker(fakeHandle(self, start, args, null), fileTime, sock));
    }
}
