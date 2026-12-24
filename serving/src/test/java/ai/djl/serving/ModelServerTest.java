/*
 * Copyright 2020 Amazon.com, Inc. or its affiliates. All Rights Reserved.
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
package ai.djl.serving;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertFalse;
import static org.testng.Assert.assertNotNull;
import static org.testng.Assert.assertNull;
import static org.testng.Assert.assertTrue;
import static org.testng.Assert.fail;

import ai.djl.engine.Engine;
import ai.djl.modality.Classifications.Classification;
import ai.djl.modality.Input;
import ai.djl.modality.Output;
import ai.djl.prometheus.MetricExporter;
import ai.djl.repository.MRL;
import ai.djl.repository.Repository;
import ai.djl.repository.zoo.ZooModel;
import ai.djl.serving.http.DescribeAdapterResponse;
import ai.djl.serving.http.DescribeWorkflowResponse;
import ai.djl.serving.http.DescribeWorkflowResponse.Model;
import ai.djl.serving.http.ErrorResponse;
import ai.djl.serving.http.ServerStartupException;
import ai.djl.serving.http.StatusResponse;
import ai.djl.serving.http.list.ListAdaptersResponse;
import ai.djl.serving.http.list.ListModelsResponse;
import ai.djl.serving.http.list.ListWorkflowsResponse;
import ai.djl.serving.http.list.ListWorkflowsResponse.WorkflowItem;
import ai.djl.serving.models.Endpoint;
import ai.djl.serving.models.ModelManager;
import ai.djl.serving.util.ConfigManager;
import ai.djl.serving.util.Connector;
import ai.djl.serving.util.ModelStore;
import ai.djl.serving.wlm.ModelInfo;
import ai.djl.serving.wlm.WorkerPoolConfig;
import ai.djl.serving.wlm.util.EventManager;
import ai.djl.serving.wlm.util.ModelServerListenerAdapter;
import ai.djl.serving.workflow.Workflow;
import ai.djl.util.JsonUtils;
import ai.djl.util.Utils;
import ai.djl.util.ZipUtils;
import ai.djl.util.cuda.CudaUtils;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.reflect.TypeToken;

import io.netty.bootstrap.Bootstrap;
import io.netty.buffer.ByteBuf;
import io.netty.buffer.Unpooled;
import io.netty.channel.Channel;
import io.netty.channel.ChannelHandler;
import io.netty.channel.ChannelHandlerContext;
import io.netty.channel.ChannelInitializer;
import io.netty.channel.ChannelOption;
import io.netty.channel.ChannelPipeline;
import io.netty.channel.EventLoopGroup;
import io.netty.channel.SimpleChannelInboundHandler;
import io.netty.channel.epoll.Epoll;
import io.netty.channel.kqueue.KQueue;
import io.netty.handler.codec.http.DefaultFullHttpRequest;
import io.netty.handler.codec.http.FullHttpResponse;
import io.netty.handler.codec.http.HttpClientCodec;
import io.netty.handler.codec.http.HttpContentDecompressor;
import io.netty.handler.codec.http.HttpHeaderNames;
import io.netty.handler.codec.http.HttpHeaderValues;
import io.netty.handler.codec.http.HttpHeaders;
import io.netty.handler.codec.http.HttpMethod;
import io.netty.handler.codec.http.HttpObjectAggregator;
import io.netty.handler.codec.http.HttpRequest;
import io.netty.handler.codec.http.HttpResponseStatus;
import io.netty.handler.codec.http.HttpUtil;
import io.netty.handler.codec.http.HttpVersion;
import io.netty.handler.codec.http.multipart.HttpPostRequestEncoder;
import io.netty.handler.codec.http.multipart.HttpPostRequestEncoder.ErrorDataEncoderException;
import io.netty.handler.codec.http.multipart.MemoryFileUpload;
import io.netty.handler.ssl.SslContext;
import io.netty.handler.ssl.SslContextBuilder;
import io.netty.handler.ssl.util.InsecureTrustManagerFactory;
import io.netty.handler.stream.ChunkedWriteHandler;
import io.netty.handler.timeout.ReadTimeoutHandler;
import io.netty.util.internal.logging.InternalLoggerFactory;
import io.netty.util.internal.logging.Slf4JLoggerFactory;

import org.apache.commons.cli.ParseException;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.testng.Assert;
import org.testng.SkipException;
import org.testng.annotations.AfterMethod;
import org.testng.annotations.AfterSuite;
import org.testng.annotations.BeforeSuite;
import org.testng.annotations.Test;

import java.io.IOException;
import java.io.InputStream;
import java.lang.reflect.Type;
import java.net.URL;
import java.net.URLEncoder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.security.GeneralSecurityException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.stream.Collectors;

import javax.net.ssl.HttpsURLConnection;
import javax.net.ssl.SSLContext;

public class ModelServerTest {

    private static final Logger logger = LoggerFactory.getLogger(ModelServerTest.class);

    private static final String ERROR_NOT_FOUND =
            "Requested resource is not found, please refer to API document.";
    private static final String ERROR_METHOD_NOT_ALLOWED =
            "Requested method is not allowed, please refer to API document.";

    private ConfigManager configManager;
    private byte[] testImage;
    private List<EventLoopGroup> eventLoopGroups;
    volatile CountDownLatch latch;
    volatile CountDownLatch latch2;
    volatile HttpResponseStatus httpStatus;
    volatile HttpResponseStatus httpStatus2;
    volatile String result;
    volatile HttpHeaders headers;

    static {
        try {
            SSLContext context = SSLContext.getInstance("TLS");
            context.init(null, InsecureTrustManagerFactory.INSTANCE.getTrustManagers(), null);

            HttpsURLConnection.setDefaultSSLSocketFactory(context.getSocketFactory());

            HttpsURLConnection.setDefaultHostnameVerifier((s, sslSession) -> true);
        } catch (GeneralSecurityException ignore) {
            // ignore
        }
    }

    @BeforeSuite
    public void beforeSuite() throws IOException {
        URL url = new URL("https://resources.djl.ai/images/0.png");
        try (InputStream is = Utils.openUrl(url)) {
            testImage = Utils.toByteArray(is);
        }
        Path modelStore = Paths.get("build/models");
        Utils.deleteQuietly(modelStore);
        Files.createDirectories(modelStore);
        eventLoopGroups = new ArrayList<>();
        Path deps = Paths.get("deps");
        Files.createDirectories(deps);
        Path dest = deps.resolve("test.jar");
        ZipUtils.zip(Paths.get("build/classes/java/test/"), dest, true);
        String engineCacheDir = Utils.getEngineCacheDir().toString();
        System.setProperty("DJL_CACHE_DIR", "build/cache");
        System.setProperty("DJL_TEST_S3_NO_CREDENTIALS", "true");
        System.setProperty("ENGINE_CACHE_DIR", engineCacheDir);
    }

    @AfterSuite
    public void afterSuite() {
        System.clearProperty("DJL_CACHE_DIR");
        System.clearProperty("ENGINE_CACHE_DIR");
        System.clearProperty("DJL_TEST_S3_NO_CREDENTIALS");
    }

    @AfterMethod
    public void afterMethod() {
        for (EventLoopGroup elg : eventLoopGroups) {
            elg.shutdownGracefully(0, 0, TimeUnit.SECONDS);
        }
        eventLoopGroups = new ArrayList<>();

        ModelManager.getInstance().clear();
    }

    public static void main(String[] args)
            throws ReflectiveOperationException,
                    ServerStartupException,
                    GeneralSecurityException,
                    ErrorDataEncoderException,
                    IOException,
                    ParseException,
                    InterruptedException {
        ModelServerTest t = new ModelServerTest();
        t.beforeSuite();
        t.test();
        t.afterMethod();
        t.afterSuite();
    }

    @Test
    public void test()
            throws InterruptedException,
                    HttpPostRequestEncoder.ErrorDataEncoderException,
                    IOException,
                    ParseException,
                    GeneralSecurityException,
                    ReflectiveOperationException,
                    ServerStartupException {
        ModelServer server = initTestServer("src/test/resources/config.properties");
        try {
            EventManager.getInstance().addListener(new Listener());
            Path notModel = Paths.get("build/non-model");
            String url = ModelStore.mapModelUrl(notModel); // not a model dir
            assertNull(url);

            assertTrue(server.isRunning());
            Channel channel = initTestChannel();

            assertNotNull(channel, "Failed to connect to inference port.");

            // KServe v2 tests
            testKServeDescribeModel(channel);
            testKServeV2HealthLive(channel);
            testKServeV2HealthReady(channel);
            testKServeV2ModelReady(channel);
            testKServeV2Infer(channel);

            // inference API
            testRegisterModelTranslator(channel);
            testPing(channel);
            testRoot(channel);
            testPredictionsModels(channel);
            testInvoke(channel);
            testInvocations(channel);
            testInvocationsMultipart(channel);
            testDescribeApi(channel);

            // management API
            testRegisterModel(channel);
            testRegisterModelUnencoded(channel);
            testPerModelWorkers(channel);
            testRegisterModelAsync(channel);
            testRegisterWorkflow(channel);
            testRegisterWorkflowAsync(channel);
            testScaleModel(channel);
            testListModels(channel);
            testListWorkflows(channel);
            testDescribeModel(channel);
            testUnregisterModel(channel);
            testAsyncInference(channel);
            testDjlModelZoo(channel);
            testConfigLogging(channel);
            if (Boolean.parseBoolean(Utils.getEnvOrSystemProperty("SERVING_PROMETHEUS"))) {
                testPrometheusMetrics(channel);
            }

            testPredictionsInvalidRequestSize(channel);

            // adapter API
            testRegisterAdapter(channel, true, true);
            testUpdateAdapter(channel, true);
            testAdapterNoPredictRegister();
            testAdapterPredict(channel);
            testAdapterDirPredict(channel);
            testAdapterInvoke(channel);
            testListAdapter(channel, true);
            testDescribeAdapter(channel, true);
            testAdapterScale(channel);
            testUnregisterAdapter(channel, true);

            // plugin tests
            testStaticHtmlRequest();

            channel.close().sync();

            // negative test case that channel will be closed by server
            testThrottle();
            testInvalidUri();
            testInvalidPredictionsUri();
            testInvalidPredictionsMethod();
            testPredictionsModelNotFound();
            testInvalidDescribeModel();
            testInvalidKServeDescribeModel();
            testDescribeModelNotFound();
            testInvalidManagementUri();
            testMetricsNotFound();
            testInvalidManagementMethod();
            testUnregisterModelNotFound();
            testScaleModelNotFound();
            testRegisterModelMissingUrl();
            testRegisterModelNotFound();
            testRegisterModelConflict();
            testRegisterAdapterConflict();
            testRegisterAdapterModelNotFound();
            testRegisterAdapterHandlerError();
            testRegisterAdapterOom();
            testUpdateAdapterModelNotFound();
            testUpdateAdapterNotFound();
            testUpdateAdapterHandlerError();
            testUpdateAdapterOom();
            testListAdapterModelNotFound();
            testDescribeAdapterModelNotFound();
            testDescribeAdapterNotFound();
            testUnregisterAdapterModelNotFound();
            testUnregisterAdapterNotFound();
            testServiceUnavailable();

            ConfigManagerTest.testSsl();
        } finally {
            server.stop();
        }
    }

    @Test
    public void testWorkflows()
            throws ServerStartupException,
                    GeneralSecurityException,
                    ParseException,
                    IOException,
                    InterruptedException,
                    ReflectiveOperationException {
        ModelServer server = initTestServer("src/test/resources/workflow.config.properties");
        try {
            assertTrue(server.isRunning());
            Channel channel = initTestChannel();

            testPredictions(channel, new String[] {"/predictions/m"});
            testPredictionsWorkflows(channel);

            channel.close().sync();

            ConfigManagerTest.testSsl();
        } finally {
            server.stop();
        }
    }

    @Test
    public void testAdapterWorkflows()
            throws ServerStartupException,
                    GeneralSecurityException,
                    ParseException,
                    IOException,
                    InterruptedException,
                    ReflectiveOperationException {
        ModelServer server =
                initTestServer("src/test/resources/adapterWorkflows/config.properties");
        try {
            assertTrue(server.isRunning());
            Channel channel = initTestChannel();

            testAdapterWorkflowPredict(channel, "adapter1", "a1weo");
            testAdapterWorkflowPredict(channel, "adapter2", "a2");
            testRegisterAdapterWorkflowTemplate(channel);

            channel.close().sync();

            ConfigManagerTest.testSsl();
        } finally {
            server.stop();
        }
    }

    // Test disabled as unsigned s3 downloading fails on Github actions
    @Test(enabled = false)
    public void testAdaptersInModelDir()
            throws ServerStartupException,
                    GeneralSecurityException,
                    ParseException,
                    IOException,
                    InterruptedException,
                    ReflectiveOperationException {
        ModelServer server =
                initTestServer("src/test/resources/adaptersInModelDir/config.properties");
        try {
            assertTrue(server.isRunning());
            Channel channel = initTestChannel();

            testAdapterPredict(channel, "modelProp", "a", "");

            channel.close().sync();

            ConfigManagerTest.testSsl();
        } finally {
            server.stop();
        }
    }

    @Test
    public void testAdapterSME()
            throws ServerStartupException,
                    GeneralSecurityException,
                    ParseException,
                    IOException,
                    InterruptedException,
                    ReflectiveOperationException {
        ModelServer server = initTestServer("src/test/resources/smeAdapt.config.properties");
        try {
            assertTrue(server.isRunning());
            Channel channel = initTestChannel();

            testRegisterAdapter(channel, false, false);
            testUpdateAdapter(channel, false);
            testAdapterPredict(channel);
            testListAdapter(channel, false);
            testDescribeAdapter(channel, false);
            testUnregisterAdapter(channel, false);

            channel.close().sync();

            ConfigManagerTest.testSsl();
        } finally {
            server.stop();
        }
    }

    @Test
    public void testEngineMetricsWithoutWorkers()
            throws ServerStartupException,
                    GeneralSecurityException,
                    ParseException,
                    IOException,
                    InterruptedException {
        Path modelStore = Paths.get("build/models");
        Utils.deleteQuietly(modelStore);
        Files.createDirectories(modelStore);
        String prometheus = System.getProperty("SERVING_PROMETHEUS");
        if (!Boolean.parseBoolean(prometheus)) {
            throw new SkipException("The Gradle test task sets SERVING_PROMETHEUS to true.");
        }
        System.setProperty("SERVING_ENGINE_METRICS", "true");
        try {
            ModelServer server = initTestServer("src/test/resources/emptyStore.config.properties");
            try {
                assertTrue(server.isRunning());
                Channel channel = initTestChannel();

                // no worker serves engine metrics: the answer is the metrics of DJL Serving
                for (String path : new String[] {"/server/metrics", "/metrics", "/metrics/"}) {
                    request(channel, HttpMethod.GET, path + "?name[]=StartupLatency");
                    assertHttpOk();
                    assertEquals(
                            headers.get(HttpHeaderNames.CONTENT_TYPE), MetricExporter.CONTENT_TYPE);
                    assertTrue(result.contains("StartupLatency{Host="), path);
                }

                // and there is nothing at all when those are off too
                System.setProperty("SERVING_PROMETHEUS", "false");
                for (String path : new String[] {"/server/metrics", "/metrics"}) {
                    request(channel, HttpMethod.GET, path);
                    assertHttpOk();
                    assertEquals(result, "", path);
                }
                channel.close().sync();

                for (String path : new String[] {"/server/metrics", "/metrics", "/metrics/"}) {
                    assertErrorCode(HttpMethod.POST, path, HttpResponseStatus.METHOD_NOT_ALLOWED);
                    assertErrorCode(HttpMethod.PUT, path, HttpResponseStatus.METHOD_NOT_ALLOWED);
                    assertErrorCode(HttpMethod.DELETE, path, HttpResponseStatus.METHOD_NOT_ALLOWED);
                }

                // without the switch the paths are the ones of a server without engine metrics
                System.clearProperty("SERVING_ENGINE_METRICS");
                assertErrorCode(HttpMethod.GET, "/server/metrics", HttpResponseStatus.BAD_REQUEST);
                assertErrorCode(HttpMethod.GET, "/metrics", HttpResponseStatus.NOT_FOUND);
                System.setProperty("SERVING_PROMETHEUS", "true");
                assertErrorCode(HttpMethod.GET, "/metrics", HttpResponseStatus.NOT_FOUND);
                assertErrorCode(HttpMethod.GET, "/metrics/", HttpResponseStatus.NOT_FOUND);
            } finally {
                server.stop();
            }
        } finally {
            System.clearProperty("SERVING_ENGINE_METRICS");
            restoreProperty("SERVING_PROMETHEUS", prometheus);
        }
    }

    @Test
    public void testEngineMetrics()
            throws ServerStartupException,
                    GeneralSecurityException,
                    ParseException,
                    IOException,
                    InterruptedException {
        if (!Epoll.isAvailable() && !KQueue.isAvailable()) {
            throw new SkipException("The python workers need Unix domain sockets.");
        }
        if (!hasPythonModule("prometheus_client")) {
            throw new SkipException("The python3 of this machine has no prometheus_client.");
        }
        String prometheus = System.getProperty("SERVING_PROMETHEUS");
        if (!Boolean.parseBoolean(prometheus)) {
            throw new SkipException("The Gradle test task sets SERVING_PROMETHEUS to true.");
        }
        System.setProperty("SERVING_ENGINE_METRICS", "true");
        try {
            ModelServer server =
                    initTestServer("src/test/resources/engineMetrics.config.properties");
            try {
                assertTrue(server.isRunning());
                Channel channel = initTestChannel();

                testEngineMetricsOneWorker(channel);
                testEngineMetricsSeveralWorkers(channel);
                channel.close().sync();
                testEngineMetricsWorkersDown();
            } finally {
                server.stop();
            }
        } finally {
            System.clearProperty("SERVING_ENGINE_METRICS");
            restoreProperty("SERVING_PROMETHEUS", prometheus);
        }
    }

    @Test
    public void testInitEmptyModelStore()
            throws IOException,
                    ServerStartupException,
                    GeneralSecurityException,
                    ParseException,
                    InterruptedException {
        Path modelStore = Paths.get("build/models");
        Utils.deleteQuietly(modelStore);
        Files.createDirectories(modelStore);
        ModelServer server = initTestServer("src/test/resources/emptyStore.config.properties");
        try {
            assertTrue(server.isRunning());
            Channel channel = initTestChannel();
            request(channel, HttpMethod.GET, "/models");

            ListModelsResponse resp = JsonUtils.GSON.fromJson(result, ListModelsResponse.class);
            Assert.assertNull(resp.getNextPageToken());
            assertTrue(resp.getModels().isEmpty());
        } finally {
            server.stop();
        }
    }

    @Test
    public void testHfModelIdWithDjlUrl()
            throws IOException,
                    ServerStartupException,
                    GeneralSecurityException,
                    ParseException,
                    InterruptedException {
        Path modelStore = Paths.get("build/models");
        Utils.deleteQuietly(modelStore);
        Files.createDirectories(modelStore);
        System.setProperty("HF_MODEL_ID", "djl://ai.djl.zoo/mlp/0.0.3/mlp");
        System.setProperty("SERVING_LOAD_MODEL", "ALL");
        ModelServer server = initTestServer("src/test/resources/emptyStore.config.properties");
        try {
            assertTrue(server.isRunning());
            Channel channel = initTestChannel();
            request(channel, HttpMethod.GET, "/models");

            ListModelsResponse resp = JsonUtils.GSON.fromJson(result, ListModelsResponse.class);
            Assert.assertNull(resp.getNextPageToken());
            assertFalse(resp.getModels().isEmpty());
        } finally {
            server.stop();
            System.clearProperty("HF_MODEL_ID");
        }
    }

    @Test
    public void testOptionModelId()
            throws IOException,
                    ServerStartupException,
                    GeneralSecurityException,
                    ParseException,
                    InterruptedException {
        Path modelStore = Paths.get("build/models");
        Utils.deleteQuietly(modelStore);
        Files.createDirectories(modelStore);
        ModelServer server = initTestServer("src/test/resources/model_id.config.properties");
        try {
            assertTrue(server.isRunning());
            Channel channel = initTestChannel();
            request(channel, HttpMethod.GET, "/models");

            ListModelsResponse resp = JsonUtils.GSON.fromJson(result, ListModelsResponse.class);
            Assert.assertNull(resp.getNextPageToken());
            assertFalse(resp.getModels().isEmpty());
        } finally {
            server.stop();
        }
    }

    @Test
    public void testServerInitFailure() throws ParseException {
        String[] args = {"-m", "s3://djl-llm/gpt-invalid"}; // model download failure
        Arguments arguments = ConfigManagerTest.parseArguments(args);
        assertFalse(arguments.hasHelp());

        ConfigManager.init(arguments);
        configManager = ConfigManager.getInstance();

        ModelServer server = new ModelServer(configManager);
        Assert.assertThrows(ServerStartupException.class, server::start);
    }

    private ModelServer initTestServer(String configFile)
            throws ParseException,
                    ServerStartupException,
                    GeneralSecurityException,
                    IOException,
                    InterruptedException {
        String[] args = {"-f", configFile};
        Arguments arguments = ConfigManagerTest.parseArguments(args);
        assertFalse(arguments.hasHelp());

        ConfigManager.init(arguments);
        configManager = ConfigManager.getInstance();

        InternalLoggerFactory.setDefaultFactory(Slf4JLoggerFactory.INSTANCE);

        ModelServer server = new ModelServer(configManager);
        server.start();
        return server;
    }

    private Channel initTestChannel() throws InterruptedException {
        Channel channel = null;
        for (int i = 0; i < 5; ++i) {
            try {
                channel = connect(Connector.ConnectorType.MANAGEMENT);
                break;
            } catch (AssertionError e) {
                Thread.sleep(100);
            }
        }
        return channel;
    }

    private void testRoot(Channel channel) throws InterruptedException {
        request(channel, HttpMethod.OPTIONS, "/");

        assertEquals(result, "{}\n");
    }

    private void testPing(Channel channel) throws InterruptedException {
        request(channel, HttpMethod.GET, "/ping");

        assertHttpOk();
        StatusResponse resp = JsonUtils.GSON.fromJson(result, StatusResponse.class);
        assertNotNull(resp);
        assertTrue(headers.contains("x-request-id"));
    }

    private void testPredictionsModels(Channel channel) throws InterruptedException {
        String[] targets = new String[] {"/predictions/mlp"};
        testPredictions(channel, targets);
    }

    private void testPredictionsWorkflows(Channel channel) throws InterruptedException {
        String[] targets = new String[] {"/predictions/BasicWorkflow"};
        testPredictions(channel, targets);
    }

    private void testPredictions(Channel channel, String[] targets) throws InterruptedException {
        for (String target : targets) {
            DefaultFullHttpRequest req =
                    new DefaultFullHttpRequest(HttpVersion.HTTP_1_1, HttpMethod.POST, target);
            req.content().writeBytes(testImage);
            HttpUtil.setContentLength(req, req.content().readableBytes());
            req.headers()
                    .set(HttpHeaderNames.CONTENT_TYPE, HttpHeaderValues.APPLICATION_OCTET_STREAM);
            request(channel, req);

            Type type = new TypeToken<List<Classification>>() {}.getType();
            List<Classification> classifications = JsonUtils.GSON.fromJson(result, type);
            assertEquals(classifications.get(0).getClassName(), "0");
        }
    }

    private void testInvoke(Channel channel) throws InterruptedException {
        String url = "/models/mlp/invoke";
        DefaultFullHttpRequest req =
                new DefaultFullHttpRequest(HttpVersion.HTTP_1_1, HttpMethod.POST, url);
        req.content().writeBytes(testImage);
        HttpUtil.setContentLength(req, req.content().readableBytes());
        req.headers().set(HttpHeaderNames.CONTENT_TYPE, HttpHeaderValues.APPLICATION_OCTET_STREAM);
        request(channel, req);

        Type type = new TypeToken<List<Classification>>() {}.getType();
        List<Classification> classifications = JsonUtils.GSON.fromJson(result, type);
        assertEquals(classifications.get(0).getClassName(), "0");
    }

    private void testInvocations(Channel channel) throws InterruptedException {
        DefaultFullHttpRequest req =
                new DefaultFullHttpRequest(HttpVersion.HTTP_1_1, HttpMethod.POST, "/invocations");
        req.content().writeBytes(testImage);
        HttpUtil.setContentLength(req, req.content().readableBytes());
        req.headers().set(HttpHeaderNames.CONTENT_TYPE, HttpHeaderValues.APPLICATION_OCTET_STREAM);
        request(channel, req);

        Type type = new TypeToken<List<Classification>>() {}.getType();
        List<Classification> classifications = JsonUtils.GSON.fromJson(result, type);
        assertEquals(classifications.get(0).getClassName(), "0");
    }

    private void testInvocationsMultipart(Channel channel)
            throws InterruptedException,
                    HttpPostRequestEncoder.ErrorDataEncoderException,
                    IOException {
        reset();
        DefaultFullHttpRequest req =
                new DefaultFullHttpRequest(
                        HttpVersion.HTTP_1_1, HttpMethod.POST, "/invocations?model_name=mlp");

        ByteBuf content = Unpooled.buffer(testImage.length);
        content.writeBytes(testImage);
        HttpPostRequestEncoder encoder = new HttpPostRequestEncoder(req, true);
        encoder.addBodyAttribute("test", "test");
        MemoryFileUpload body =
                new MemoryFileUpload("data", "0.png", "image/png", null, null, testImage.length);
        body.setContent(content);
        encoder.addBodyHttpData(body);

        channel.writeAndFlush(encoder.finalizeRequest());
        if (encoder.isChunked()) {
            channel.writeAndFlush(encoder).sync();
        }

        Assert.assertTrue(latch.await(2, TimeUnit.MINUTES));

        Type type = new TypeToken<List<Classification>>() {}.getType();
        List<Classification> classifications = JsonUtils.GSON.fromJson(result, type);
        assertEquals(classifications.get(0).getClassName(), "0");
    }

    private void testRegisterModelAsync(Channel channel) throws InterruptedException {
        String url = URLEncoder.encode("djl://ai.djl.zoo/mlp/0.0.3/mlp", StandardCharsets.UTF_8);
        url = "/models?model_name=mlp_1&synchronous=false&url=" + url;
        request(channel, HttpMethod.POST, url);

        StatusResponse statusResp = JsonUtils.GSON.fromJson(result, StatusResponse.class);
        assertEquals(statusResp.getStatus(), "Model \"mlp_1\" registration scheduled.");

        assertTrue(checkWorkflowRegistered(channel, "mlp_1"));
    }

    private void testRegisterModel(Channel channel) throws InterruptedException {
        String url = "djl://ai.djl.zoo/mlp/0.0.3/mlp";
        url = "/models?model_name=mlp_2&url=" + URLEncoder.encode(url, StandardCharsets.UTF_8);
        request(channel, HttpMethod.POST, url);

        StatusResponse resp = JsonUtils.GSON.fromJson(result, StatusResponse.class);
        assertEquals(resp.getStatus(), "Model \"mlp_2\" registered.");
    }

    private void testRegisterModelUnencoded(Channel channel) throws InterruptedException {
        String url = "/models?model_name=mlp_2_unencoded&url=djl://ai.djl.zoo/mlp/0.0.3/mlp";
        request(channel, HttpMethod.POST, url);

        StatusResponse resp = JsonUtils.GSON.fromJson(result, StatusResponse.class);
        assertEquals(resp.getStatus(), "Model \"mlp_2_unencoded\" registered.");
    }

    private void testPerModelWorkers(Channel channel) throws InterruptedException {
        String url = "file:src/test/resources/identity";
        url = "/models?url=" + URLEncoder.encode(url, StandardCharsets.UTF_8);
        request(channel, HttpMethod.POST, url);
        assertHttpOk();

        request(channel, HttpMethod.GET, "/models/identity");

        assertHttpOk();
        Type type = new TypeToken<DescribeWorkflowResponse[]>() {}.getType();
        DescribeWorkflowResponse[] resp = JsonUtils.GSON.fromJson(result, type);
        DescribeWorkflowResponse wf = resp[0];
        Model model = wf.getModels().get(0);
        assertEquals(model.getQueueSize(), 10);
        DescribeWorkflowResponse.Group group = model.getWorkGroups().get(0);

        assertEquals(group.getMinWorkers(), 2);
        assertEquals(group.getMaxWorkers(), CudaUtils.hasCuda() ? 3 : 4);

        // unregister identity model
        request(channel, HttpMethod.DELETE, "/models/identity");
        assertHttpOk();
    }

    private void testRegisterModelTranslator(Channel channel)
            throws InterruptedException, IOException {
        String url =
                "https://resources.djl.ai/demo/pytorch/traced_resnet18.zip?"
                        + "translator=ai.djl.serving.translator.TestTranslator"
                        + "&topK=1";
        request(
                channel,
                HttpMethod.POST,
                "/models?model_name=res18&url=" + URLEncoder.encode(url, StandardCharsets.UTF_8));

        StatusResponse resp = JsonUtils.GSON.fromJson(result, StatusResponse.class);
        assertEquals(resp.getStatus(), "Model \"res18\" registered.");

        // send request
        String imgUrl = "https://resources.djl.ai/images/kitten.jpg";
        DefaultFullHttpRequest req =
                new DefaultFullHttpRequest(
                        HttpVersion.HTTP_1_1, HttpMethod.POST, "/predictions/res18");
        req.content().writeBytes(imgUrl.getBytes(StandardCharsets.UTF_8));
        HttpUtil.setContentLength(req, req.content().readableBytes());
        req.headers().set(HttpHeaderNames.CONTENT_TYPE, HttpHeaderValues.TEXT_PLAIN);
        request(channel, req);

        assertEquals(result, "topK: 1, best: n02124075 Egyptian cat");

        Repository repo = Repository.newInstance("tmp", url);
        MRL mrl = repo.getResources().get(0);
        Path modelDir = repo.getResourceDirectory(mrl.getDefaultArtifact());
        Assert.assertTrue(Files.exists(modelDir));

        // Unregister model
        request(channel, HttpMethod.DELETE, "/models/res18");

        resp = JsonUtils.GSON.fromJson(result, StatusResponse.class);
        assertEquals(resp.getStatus(), "Model or workflow \"res18\" unregistered");

        // make sure cache directory is removed
        Assert.assertFalse(Files.exists(modelDir));
    }

    private void testRegisterWorkflow(Channel channel) throws InterruptedException {
        String url = "https://resources.djl.ai/test-models/basic-serving-workflow.json";
        url = "/workflows?url=" + URLEncoder.encode(url, StandardCharsets.UTF_8);
        request(channel, HttpMethod.POST, url);

        StatusResponse resp = JsonUtils.GSON.fromJson(result, StatusResponse.class);
        assertEquals(resp.getStatus(), "Workflow \"BasicWorkflow\" registered.");
    }

    private void testRegisterWorkflowAsync(Channel channel) throws InterruptedException {
        String url = "https://resources.djl.ai/test-models/basic-serving-workflow2.json";
        url = "/workflows?synchronous=false&url=" + URLEncoder.encode(url, StandardCharsets.UTF_8);
        request(channel, HttpMethod.POST, url);

        StatusResponse statusResp = JsonUtils.GSON.fromJson(result, StatusResponse.class);
        assertEquals(statusResp.getStatus(), "Workflow \"BasicWorkflow2\" registration scheduled.");

        assertTrue(checkWorkflowRegistered(channel, "BasicWorkflow2"));
    }

    private void testScaleModel(Channel channel) throws InterruptedException {
        request(channel, HttpMethod.PUT, "/models/mlp_2?min_worker=2&max_worker=4");

        StatusResponse resp = JsonUtils.GSON.fromJson(result, StatusResponse.class);
        assertEquals(
                resp.getStatus(),
                "Workflow \"mlp_2\" worker scaled. New Worker configuration min workers:2 max"
                        + " workers:4");
    }

    private void testListModels(Channel channel) throws InterruptedException {
        request(channel, HttpMethod.GET, "/models");

        ListModelsResponse resp = JsonUtils.GSON.fromJson(result, ListModelsResponse.class);
        Assert.assertNull(resp.getNextPageToken());
        for (String expectedModel : new String[] {"mlp", "mlp_1", "mlp_2"}) {
            assertTrue(
                    resp.getModels().stream()
                            .anyMatch(w -> expectedModel.equals(w.getModelName())));
        }

        // Test pure JSON works
        JsonObject rawResult = JsonUtils.GSON.fromJson(result, JsonObject.class);
        JsonArray rawModels = rawResult.get("models").getAsJsonArray();
        Set<String> modelProperties =
                new HashSet<>(Arrays.asList("modelName", "version", "modelUrl", "status"));
        for (JsonElement rrawModel : rawModels) {
            JsonObject rawModel = rrawModel.getAsJsonObject();
            assertTrue(modelProperties.containsAll(rawModel.keySet()));
        }

        request(channel, HttpMethod.GET, "/models?limit=2");
        resp = JsonUtils.GSON.fromJson(result, ListModelsResponse.class);
        Assert.assertEquals(resp.getNextPageToken(), "2");
    }

    private void testListWorkflows(Channel channel) throws InterruptedException {
        request(channel, HttpMethod.GET, "/workflows");

        ListWorkflowsResponse resp = JsonUtils.GSON.fromJson(result, ListWorkflowsResponse.class);
        for (String expectedWorkflow : new String[] {"mlp", "mlp_1", "mlp_2", "BasicWorkflow"}) {
            assertTrue(
                    resp.getWorkflows().stream()
                            .anyMatch(w -> expectedWorkflow.equals(w.getWorkflowName())));
        }

        // Test pure JSON works
        JsonObject rawResult = JsonUtils.GSON.fromJson(result, JsonObject.class);
        assertTrue(rawResult.has("nextPageToken"));
        JsonArray rawWorkflows = rawResult.get("workflows").getAsJsonArray();
        Set<String> workflowProperties = new HashSet<>(Arrays.asList("workflowName", "version"));
        for (JsonElement rrawWorkflow : rawWorkflows) {
            JsonObject rawWorkflow = rrawWorkflow.getAsJsonObject();
            assertTrue(workflowProperties.containsAll(rawWorkflow.keySet()));
        }
    }

    private void testKServeDescribeModel(Channel channel) throws InterruptedException {
        logTestFunction();
        request(channel, HttpMethod.GET, "/v2/models/mlp");

        JsonElement json = JsonUtils.GSON.fromJson(result, JsonElement.class);
        JsonObject resp = json.getAsJsonObject();
        assertEquals(resp.get("name").getAsString(), "mlp");
        assertEquals(resp.get("platform").getAsString(), "pytorch_torchscript");
    }

    private void testDescribeModel(Channel channel) throws InterruptedException {
        logTestFunction();
        request(channel, HttpMethod.GET, "/models/mlp_2");

        Type type = new TypeToken<DescribeWorkflowResponse[]>() {}.getType();
        DescribeWorkflowResponse[] resp = JsonUtils.GSON.fromJson(result, type);
        DescribeWorkflowResponse wf = resp[0];
        assertEquals(wf.getWorkflowName(), "mlp_2");
        assertNull(wf.getVersion());

        List<Model> models = wf.getModels();
        Model model = models.get(0);
        assertEquals(model.getModelName(), "mlp_2");
        assertNotNull(model.getModelUrl());
        assertEquals(model.getBatchSize(), 1);
        assertEquals(model.getMaxBatchDelayMillis(), 100);
        assertEquals(model.getMaxIdleSeconds(), 60);
        assertEquals(model.getQueueSize(), 1000);
        assertTrue(model.getRequestInQueue() >= 0);
        assertEquals(model.getStatus(), "Healthy");
        assertFalse(model.isLoadedAtStartup());

        DescribeWorkflowResponse.Group group = model.getWorkGroups().get(0);
        boolean hasGpu = Engine.getEngine("PyTorch").getGpuCount() > 0;
        assertEquals(group.getDevice().isGpu(), hasGpu);
        assertEquals(group.getMinWorkers(), 2);
        assertEquals(group.getMaxWorkers(), 4);
        List<DescribeWorkflowResponse.Worker> workers = group.getWorkers();
        assertTrue(workers.size() > 1);

        DescribeWorkflowResponse.Worker worker = workers.get(0);
        assertTrue(worker.getId() > 0);
        assertNotNull(worker.getStartTime());
        assertNotNull(worker.getStatus());

        // Test pure JSON works
        JsonArray rawResult = JsonUtils.GSON.fromJson(result, JsonArray.class);
        JsonArray rawModels = rawResult.get(0).getAsJsonObject().get("models").getAsJsonArray();
        JsonObject rawModel = rawModels.get(0).getAsJsonObject();
        assertEquals(rawModel.get("modelName").getAsString(), "mlp_2");
    }

    private void testUnregisterModel(Channel channel) throws InterruptedException {
        logTestFunction();
        request(channel, HttpMethod.DELETE, "/models/mlp_1");

        StatusResponse resp = JsonUtils.GSON.fromJson(result, StatusResponse.class);
        assertEquals(resp.getStatus(), "Model or workflow \"mlp_1\" unregistered");
    }

    private void testAsyncInference(Channel channel) throws InterruptedException {
        logTestFunction();
        String url = URLEncoder.encode("file:src/test/resources/echo", StandardCharsets.UTF_8);
        url = "/models?model_name=echo&job_queue_size=10&url=" + url;
        request(channel, HttpMethod.POST, url);
        assertHttpOk();

        // send request
        url = "/predictions/echo?stream=true&delay=1";
        HttpRequest req = new DefaultFullHttpRequest(HttpVersion.HTTP_1_1, HttpMethod.POST, url);
        req.headers().add("x-synchronous", "false");
        request(channel, req);
        assertHttpOk();
        String nextToken = headers.get("x-next-token");
        assertNotNull(nextToken);

        url = "/predictions/echo";
        String firstToken = "";
        int maxPoll = 10;
        while (headers.contains("x-next-token") && --maxPoll > 0) {
            nextToken = headers.get("x-next-token");
            req = new DefaultFullHttpRequest(HttpVersion.HTTP_1_1, HttpMethod.POST, url);
            req.headers().add("x-starting-token", nextToken);
            if (firstToken.isEmpty()) {
                req.headers().add("x-max-items", "1");
            }
            request(channel, req);
            if (httpStatus.code() >= 300) {
                logger.error("Expected 2XX, actual: {}, result: {}", httpStatus, result);
                Assert.fail();
            }
            if (firstToken.isEmpty()) {
                firstToken = result;
            }
            Thread.sleep(1000);
        }
        assertEquals(firstToken, "tok_0\n");

        // Unregister model
        request(channel, HttpMethod.DELETE, "/models/echo");
        assertHttpOk();
    }

    private void testDjlModelZoo(Channel channel) throws InterruptedException {
        logTestFunction();
        String url = URLEncoder.encode("src/test/resources/zoomodel", StandardCharsets.UTF_8);
        url = "/models?model_name=zoomodel&url=" + url;
        request(channel, HttpMethod.POST, url);

        StatusResponse resp = JsonUtils.GSON.fromJson(result, StatusResponse.class);
        assertEquals(resp.getStatus(), "Model \"zoomodel\" registered.");
        request(channel, HttpMethod.DELETE, "/models/zoomodel");
    }

    private void testConfigLogging(Channel channel) throws InterruptedException {
        logTestFunction();
        String url = "/server/logging?level=trace";
        request(channel, HttpMethod.POST, url);
        assertHttpOk();

        Logger log = LoggerFactory.getLogger(ModelServer.class);
        Assert.assertTrue(log.isTraceEnabled());

        url = "/server/logging";
        request(channel, HttpMethod.POST, url);
        assertHttpOk();
        Assert.assertFalse(log.isTraceEnabled());

        // A read method no longer reconfigures logging; it is rejected with 405.
        assertErrorCode(
                HttpMethod.GET,
                "/server/logging?level=trace",
                HttpResponseStatus.METHOD_NOT_ALLOWED);
    }

    private void testPrometheusMetrics(Channel channel) throws InterruptedException {
        logTestFunction();
        String url = "/server/metrics?name[]=DJLServingStart&name[]=StartupLatency";
        request(channel, HttpMethod.GET, url);
        assertHttpOk();
        Assert.assertTrue(result.contains("StartupLatency{Host="));
    }

    private void testEngineMetricsOneWorker(Channel channel) throws InterruptedException {
        logTestFunction();
        assertEquals(awaitEngineMetricsSockets(1).size(), 1);
        for (int i = 0; i < 3; ++i) {
            predict(channel, "engine_metrics", "payload" + i);
        }

        request(channel, HttpMethod.GET, "/server/metrics");
        assertHttpOk();
        assertEquals(headers.get(HttpHeaderNames.CONTENT_TYPE), MetricExporter.CONTENT_TYPE);
        String body = result;
        // the metrics of DJL Serving come first, then the ones of the worker
        int djl = body.indexOf("StartupLatency{Host=");
        int engine = body.indexOf("# HELP vllm:test_requests_total");
        assertTrue(djl >= 0 && djl < engine, body);
        assertEquals(
                samples(body, "vllm:test_requests_total"),
                List.of("{model_name=\"engine_metrics\"} 3.0"));
        assertEquals(
                samples(body, "vllm:test_last_batch_size"),
                List.of("{model_name=\"engine_metrics\"} 1.0"));
        // the worker does not serve what is not an engine metric
        assertFalse(body.contains("test_private_requests"), body);
        assertFalse(body.contains("python_info"), body);
        // one worker: its text as it is, without a worker label
        assertTrue(engineLines(body).stream().noneMatch(l -> l.contains("worker=")), body);
        assertFamiliesOnce(body);

        // /metrics is the same without a trailing slash and with one
        List<String> expected = engineLines(body);
        for (String path : new String[] {"/metrics", "/metrics/"}) {
            request(channel, HttpMethod.GET, path);
            assertHttpOk();
            assertEquals(headers.get(HttpHeaderNames.CONTENT_TYPE), MetricExporter.CONTENT_TYPE);
            assertEquals(engineLines(result), expected, path);
            assertTrue(result.contains("StartupLatency{Host="), path);
        }

        // name[] selects families of the worker and of DJL Serving
        request(channel, HttpMethod.GET, "/metrics?name[]=vllm:test_requests_total");
        assertHttpOk();
        assertTrue(result.contains("# TYPE vllm:test_requests_total counter"), result);
        assertFalse(result.contains("vllm:test_last_batch_size"), result);
        assertFalse(result.contains("StartupLatency"), result);
        request(channel, HttpMethod.GET, "/server/metrics?name[]=StartupLatency");
        assertHttpOk();
        assertTrue(result.contains("StartupLatency{Host="), result);
        assertFalse(result.contains("vllm:"), result);

        // the metrics of DJL Serving can be off while the ones of the worker are on
        System.setProperty("SERVING_PROMETHEUS", "false");
        try {
            for (String path : new String[] {"/server/metrics", "/metrics"}) {
                request(channel, HttpMethod.GET, path);
                assertHttpOk();
                assertFalse(result.contains("StartupLatency"), result);
                assertEquals(engineLines(result), expected, path);
            }
        } finally {
            System.setProperty("SERVING_PROMETHEUS", "true");
        }

        for (String path : new String[] {"/server/metrics", "/metrics"}) {
            assertErrorCode(HttpMethod.POST, path, HttpResponseStatus.METHOD_NOT_ALLOWED);
            assertErrorCode(HttpMethod.PUT, path, HttpResponseStatus.METHOD_NOT_ALLOWED);
        }
    }

    private void testEngineMetricsSeveralWorkers(Channel channel) throws InterruptedException {
        logTestFunction();
        request(channel, HttpMethod.PUT, "/models/engine_metrics?min_worker=2&max_worker=2");
        assertHttpOk();
        Map<String, String> sockets = awaitEngineMetricsSockets(2);
        for (int i = 0; i < 2; ++i) {
            predict(channel, "engine_metrics", "more" + i);
        }

        request(channel, HttpMethod.GET, "/metrics");
        assertHttpOk();
        String body = result;
        // every sample says which worker it is from, and each family is there once
        assertFamiliesOnce(body);
        List<String> requests = samples(body, "vllm:test_requests_total");
        assertEquals(requests.size(), 2, body);
        for (String label : sockets.keySet()) {
            assertEquals(
                    requests.stream().filter(s -> s.contains("worker=\"" + label + "\"")).count(),
                    1,
                    body);
        }
        // the workers together handled the five requests
        assertEquals(sum(body, "vllm:test_requests_total"), 5.0, 0.0);
        assertEquals(samples(body, "vllm:test_last_batch_size").size(), 2, body);
        assertFalse(body.contains("test_private_requests"), body);
    }

    private void testEngineMetricsWorkersDown() throws InterruptedException, IOException {
        logTestFunction();
        Map<String, String> sockets = engineMetricsSockets();
        assertEquals(sockets.size(), 2);
        List<String> labels = new ArrayList<>(sockets.keySet());
        String lost = labels.get(1);
        String survivor = labels.get(0);

        // a worker that is gone is left out, the others are still there. A worker whose process
        // dies is restarted, so a dead socket stands in for it
        Path lostLive = deadSocket(sockets.get(lost));
        awaitScrape("/metrics", HttpResponseStatus.OK, "worker=\"" + lost + "\"", false);
        assertTrue(result.contains("worker=\"" + survivor + "\""), result);
        assertFamiliesOnce(result);

        // all workers gone: the scrape fails, like it does when the engine is down
        Path survivorLive = deadSocket(sockets.get(survivor));
        for (String path : new String[] {"/metrics", "/server/metrics"}) {
            awaitScrape(path, HttpResponseStatus.SERVICE_UNAVAILABLE, "", true);
            ErrorResponse resp = JsonUtils.GSON.fromJson(result, ErrorResponse.class);
            assertEquals(resp.getCode(), HttpResponseStatus.SERVICE_UNAVAILABLE.code());
            assertEquals(resp.getType(), "ServiceUnavailableException");
        }
        restoreSocket(sockets.get(lost), lostLive);
        restoreSocket(sockets.get(survivor), survivorLive);
        awaitScrape("/metrics", HttpResponseStatus.OK, "worker=\"" + lost + "\"", true);

        // a worker whose python process dies is restarted and serves its metrics again, under
        // the same label
        long pid = workerPid(sockets.get(lost));
        killWorker(sockets.get(lost));
        awaitNewWorker(sockets.get(lost), pid);
        awaitScrape("/metrics", HttpResponseStatus.OK, "worker=\"" + lost + "\"", true);
        assertTrue(result.contains("worker=\"" + survivor + "\""), result);
        assertEquals(engineMetricsSockets(), sockets);

        // a model that is unregistered has no workers to ask
        Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
        request(channel, HttpMethod.DELETE, "/models/engine_metrics");
        assertHttpOk();
        channel.close().sync();
        assertTrue(engineMetricsSockets().isEmpty());
        awaitScrape("/metrics", HttpResponseStatus.OK, "vllm:", false);
    }

    private void testMetricsNotFound() throws InterruptedException {
        logTestFunction();
        // without SERVING_ENGINE_METRICS there is no /metrics
        assertErrorCode(HttpMethod.GET, "/metrics", HttpResponseStatus.NOT_FOUND);
        assertErrorCode(HttpMethod.GET, "/metrics/", HttpResponseStatus.NOT_FOUND);
        assertErrorCode(HttpMethod.POST, "/metrics", HttpResponseStatus.NOT_FOUND);
    }

    private void assertErrorCode(HttpMethod method, String url, HttpResponseStatus status)
            throws InterruptedException {
        // the server closes the connection after an error
        Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);
        request(channel, method, url);
        channel.closeFuture().sync();
        channel.close().sync();

        if (!System.getProperty("os.name").startsWith("Win")) {
            ErrorResponse resp = JsonUtils.GSON.fromJson(result, ErrorResponse.class);
            assertEquals(resp.getCode(), status.code(), method + " " + url);
            if (status == HttpResponseStatus.NOT_FOUND) {
                assertEquals(resp.getMessage(), ERROR_NOT_FOUND);
            } else if (status == HttpResponseStatus.METHOD_NOT_ALLOWED) {
                assertEquals(resp.getMessage(), ERROR_METHOD_NOT_ALLOWED);
            }
        }
    }

    /**
     * Scrapes until the answer has the expected status and the text does (or does not) contain a
     * string. A scrape is reused for one second, so each attempt waits a little longer than that.
     */
    private void awaitScrape(String path, HttpResponseStatus status, String text, boolean contains)
            throws InterruptedException {
        for (int i = 0; i < 30; ++i) {
            Thread.sleep(1100);
            Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
            request(channel, HttpMethod.GET, path);
            channel.close().sync();
            if (httpStatus.equals(status) && result.contains(text) == contains) {
                return;
            }
        }
        fail(
                "No "
                        + status
                        + " for "
                        + path
                        + " that has "
                        + contains
                        + " for "
                        + text
                        + ": "
                        + httpStatus
                        + ", "
                        + result);
    }

    private void predict(Channel channel, String model, String payload)
            throws InterruptedException {
        DefaultFullHttpRequest req =
                new DefaultFullHttpRequest(
                        HttpVersion.HTTP_1_1, HttpMethod.POST, "/predictions/" + model);
        req.content().writeBytes(payload.getBytes(StandardCharsets.UTF_8));
        HttpUtil.setContentLength(req, req.content().readableBytes());
        req.headers().set(HttpHeaderNames.CONTENT_TYPE, HttpHeaderValues.TEXT_PLAIN);
        request(channel, req);
        assertHttpOk();
        assertEquals(result, payload);
    }

    /** Returns the sockets that the workers of the loaded models registered, by worker label. */
    private static Map<String, String> engineMetricsSockets() {
        String prefix = "engine_metrics_socket.";
        Map<String, String> sockets = new TreeMap<>();
        for (Endpoint endpoint : ModelManager.getInstance().getEndpoints().values()) {
            for (Workflow workflow : endpoint.getWorkflows()) {
                for (WorkerPoolConfig<Input, Output> wpc : workflow.getWpcs()) {
                    if (wpc instanceof ModelInfo) {
                        ModelInfo<Input, Output> info = (ModelInfo<Input, Output>) wpc;
                        for (ZooModel<Input, Output> model : info.getModels().values()) {
                            for (Map.Entry<String, String> entry :
                                    model.getProperties().entrySet()) {
                                if (entry.getKey().startsWith(prefix)) {
                                    sockets.put(
                                            entry.getKey().substring(prefix.length()),
                                            entry.getValue());
                                }
                            }
                        }
                    }
                }
            }
        }
        return sockets;
    }

    private static Map<String, String> awaitEngineMetricsSockets(int count)
            throws InterruptedException {
        for (int i = 0; i < 600; ++i) {
            Map<String, String> sockets = engineMetricsSockets();
            if (sockets.size() == count) {
                return sockets;
            }
            Thread.sleep(100);
        }
        throw new AssertionError(
                "Expected " + count + " engine metrics sockets, found " + engineMetricsSockets());
    }

    private static void killWorker(String metricsSocket) throws IOException {
        // The python process writes its pid next to its request socket. The arguments of a
        // process are not available on every operating system (macOS gives none), so they are
        // not used to find it.
        String socket = metricsSocket.substring(0, metricsSocket.length() - ".metrics".length());
        Path pidFile = Paths.get(socket + ".pid");
        assertTrue(Files.exists(pidFile), "No " + pidFile + ": " + descendants());
        long pid = Long.parseLong(Files.readString(pidFile).trim());
        List<ProcessHandle> workers =
                ProcessHandle.current()
                        .descendants()
                        .filter(p -> p.pid() == pid)
                        .collect(Collectors.toList());
        assertEquals(workers.size(), 1, "python worker " + pid + ": " + descendants());
        workers.get(0).destroyForcibly();
    }

    /**
     * Moves the engine metrics socket of a worker aside and leaves a socket that nothing listens on
     * in its place, as a worker whose process died does, and returns where the live socket went.
     */
    private static Path deadSocket(String metricsSocket) throws IOException, InterruptedException {
        Path socket = Paths.get(metricsSocket);
        Path live = Paths.get(metricsSocket + ".live");
        Files.move(socket, live);
        // a socket that python binds and closes keeps its file, and a connection to that file is
        // refused; Java has no Unix domain sockets before 16, and netty deletes the file on close
        Process bind =
                new ProcessBuilder(
                                "python3",
                                "-c",
                                "import socket, sys;"
                                        + " socket.socket(socket.AF_UNIX).bind(sys.argv[1])",
                                metricsSocket)
                        .redirectErrorStream(true)
                        .redirectOutput(ProcessBuilder.Redirect.DISCARD)
                        .start();
        assertTrue(bind.waitFor(60, TimeUnit.SECONDS), "python3 did not bind " + socket);
        assertEquals(bind.exitValue(), 0, "python3 could not bind " + socket);
        assertTrue(Files.exists(socket), socket.toString());
        return live;
    }

    private static void restoreSocket(String metricsSocket, Path live) throws IOException {
        Path socket = Paths.get(metricsSocket);
        Files.delete(socket);
        Files.move(live, socket);
    }

    private static long workerPid(String metricsSocket) throws IOException {
        // the python process writes its pid next to its request socket
        String socket = metricsSocket.substring(0, metricsSocket.length() - ".metrics".length());
        return Long.parseLong(Files.readString(Paths.get(socket + ".pid")).trim());
    }

    private static void awaitNewWorker(String metricsSocket, long pid) throws InterruptedException {
        for (int i = 0; i < 600; ++i) {
            try {
                if (workerPid(metricsSocket) != pid) {
                    return;
                }
            } catch (IOException | NumberFormatException ignore) {
                // the new process has not written its pid yet
            }
            Thread.sleep(100);
        }
        fail("No new python worker for " + metricsSocket + ": " + descendants());
    }

    private static String descendants() {
        return ProcessHandle.current()
                .descendants()
                .map(p -> p.pid() + " " + p.info())
                .collect(Collectors.joining("; "));
    }

    private static boolean hasPythonModule(String module) {
        try {
            Process process =
                    new ProcessBuilder("python3", "-c", "import " + module)
                            .redirectErrorStream(true)
                            .redirectOutput(ProcessBuilder.Redirect.DISCARD)
                            .start();
            if (process.waitFor(60, TimeUnit.SECONDS)) {
                return process.exitValue() == 0;
            }
            process.destroyForcibly();
        } catch (IOException e) {
            logger.info("No python3 to import {}: {}", module, e.getMessage());
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
        return false;
    }

    private static void restoreProperty(String name, String value) {
        if (value == null) {
            System.clearProperty(name);
        } else {
            System.setProperty(name, value);
        }
    }

    /** Returns the lines of the engine metrics (the ones named vllm:...) of an exposition. */
    private static List<String> engineLines(String text) {
        List<String> lines = new ArrayList<>();
        for (String line : text.split("\n")) {
            if (line.startsWith("vllm:")
                    || line.startsWith("# HELP vllm:")
                    || line.startsWith("# TYPE vllm:")) {
                lines.add(line);
            }
        }
        return lines;
    }

    /** Returns what follows the metric name in each sample line of the metric. */
    private static List<String> samples(String text, String metric) {
        List<String> samples = new ArrayList<>();
        for (String line : text.split("\n")) {
            if (line.startsWith(metric + "{")) {
                samples.add(line.substring(metric.length()));
            }
        }
        return samples;
    }

    private static double sum(String text, String metric) {
        double sum = 0;
        for (String sample : samples(text, metric)) {
            sum += Double.parseDouble(sample.substring(sample.lastIndexOf(' ') + 1));
        }
        return sum;
    }

    private static void assertFamiliesOnce(String text) {
        Set<String> headers = new HashSet<>();
        for (String line : text.split("\n")) {
            if (line.startsWith("# HELP ") || line.startsWith("# TYPE ")) {
                String[] tokens = line.split(" ", 4);
                assertTrue(headers.add(tokens[1] + ' ' + tokens[2]), "Repeated: " + line);
            }
        }
    }

    private void testThrottle() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.INFERENCE);
        String url = URLEncoder.encode("file:src/test/resources/echo", StandardCharsets.UTF_8);
        url = "/models?model_name=echo&url=" + url;
        request(channel, HttpMethod.POST, url);
        assertHttpOk();

        url = "/predictions/echo?delay=1000";
        HttpRequest req = new DefaultFullHttpRequest(HttpVersion.HTTP_1_1, HttpMethod.POST, url);
        reset();
        channel.writeAndFlush(req).sync();

        // Give the single worker time to dequeue the 1st request and become
        // busy before sending the 2nd request. The echo handler remains busy
        // for 1000 ms.
        Thread.sleep(500);

        // send 2nd request use different connection
        latch2 = new CountDownLatch(1);
        Channel channel2 = connect(Connector.ConnectorType.INFERENCE, 1);
        req = new DefaultFullHttpRequest(HttpVersion.HTTP_1_1, HttpMethod.POST, url);
        channel2.writeAndFlush(req).sync();
        Assert.assertTrue(latch2.await(2, TimeUnit.MINUTES));

        // wait for 1st response
        Assert.assertTrue(latch.await(2, TimeUnit.MINUTES));
        if (CudaUtils.getGpuCount() <= 1) {
            // one request is not able to saturate workers in multi-GPU case
            // one of the request will be throttled
            int throttleCode = configManager.getThrottleErrorHttpCode();
            if ((httpStatus.code() != throttleCode || httpStatus2.code() != 200)
                    && (httpStatus2.code() != throttleCode || httpStatus.code() != 200)) {
                logger.info("request 1 code: {}, request 2 code: {}", httpStatus, httpStatus2);
                Assert.fail("Expected one of the request be throttled.");
            }
        }

        // Unregister
        if (channel.isActive()) {
            request(channel, HttpMethod.DELETE, "/models/echo");
        } else {
            request(channel2, HttpMethod.DELETE, "/models/echo");
        }

        channel.close().sync();
        channel2.close().sync();
    }

    private void testRegisterAdapter(Channel channel, boolean registerModel, boolean modelPrefix)
            throws InterruptedException {
        logTestFunction();
        String url;
        if (registerModel) {
            url = URLEncoder.encode("file:src/test/resources/adaptecho", StandardCharsets.UTF_8);
            url = "/models?model_name=adaptecho&url=" + url;
            request(channel, HttpMethod.POST, url);
            assertHttpOk();
        }

        // Test Missing Adapter before registering
        testAdapterMissing();

        String strModelPrefix = modelPrefix ? "/models/adaptecho" : "";
        String adapterName = "adaptable";
        url = strModelPrefix + "/adapters?name=" + adapterName + "&src=src&echooption=opt";
        request(channel, HttpMethod.POST, url);
        assertHttpOk();

        StatusResponse statusResp = JsonUtils.GSON.fromJson(result, StatusResponse.class);
        assertEquals(statusResp.getStatus(), "Adapter " + adapterName + " registered");

        // Assert adapter registered
        url = strModelPrefix + "/adapters/" + adapterName;
        request(channel, HttpMethod.GET, url);
        assertHttpOk();

        DescribeAdapterResponse resp =
                JsonUtils.GSON.fromJson(result, DescribeAdapterResponse.class);
        assertEquals(resp.getName(), adapterName);
        assertEquals(resp.getSrc(), "src");
        assertTrue(resp.isPreload());
        assertFalse(resp.isPin());
    }

    private void testRegisterAdapterConflict() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        String strModelPrefix = "/models/adaptecho";
        String url = strModelPrefix + "/adapters?name=adaptable&src=src&echooption=opt";

        request(channel, HttpMethod.POST, url);
        assertHttpOk();

        // Test adapter already registered error
        request(channel, HttpMethod.POST, url);
        channel.closeFuture().sync();
        channel.close().sync();
        assertHttpCode(HttpResponseStatus.CONFLICT.code());
    }

    private void testRegisterAdapterModelNotFound() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        String strModelPrefix = "/models/invalid_model";
        String url = strModelPrefix + "/adapters?name=adaptable&echooption=opt";
        request(channel, HttpMethod.POST, url);
        channel.closeFuture().sync();
        channel.close().sync();
        assertHttpCode(HttpResponseStatus.NOT_FOUND.code());
    }

    private void testRegisterAdapterHandlerError() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        String modelName = "adaptecho";
        String adapterName = "adaptable2";
        String strModelPrefix = "/models/" + modelName;
        String url = strModelPrefix + "/adapters?name=" + adapterName + "&src=src&error=true";
        request(channel, HttpMethod.POST, url);
        channel.closeFuture().sync();
        channel.close().sync();
        assertHttpCode(HttpResponseStatus.FAILED_DEPENDENCY.code());

        // Assert adapter not added
        channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        url = strModelPrefix + "/adapters";
        request(channel, HttpMethod.GET, url);
        assertHttpOk();

        ListAdaptersResponse resp = JsonUtils.GSON.fromJson(result, ListAdaptersResponse.class);
        assertFalse(resp.getAdapters().stream().anyMatch(a -> "adaptable2".equals(a.getName())));
    }

    private void testRegisterAdapterOom() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        String modelName = "adaptecho";
        String adapterName = "adaptable2";
        String strModelPrefix = "/models/" + modelName;
        String url = strModelPrefix + "/adapters?name=" + adapterName + "&src=src&oom=true";
        request(channel, HttpMethod.POST, url);
        channel.closeFuture().sync();
        channel.close().sync();
        assertHttpCode(HttpResponseStatus.INSUFFICIENT_STORAGE.code());

        // Assert adapter not added
        channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        url = strModelPrefix + "/adapters";
        request(channel, HttpMethod.GET, url);
        assertHttpOk();

        ListAdaptersResponse resp = JsonUtils.GSON.fromJson(result, ListAdaptersResponse.class);
        assertFalse(resp.getAdapters().stream().anyMatch(a -> "adaptable2".equals(a.getName())));
    }

    private void testUpdateAdapter(Channel channel, boolean modelPrefix)
            throws InterruptedException {
        logTestFunction();

        String adapterName = "adaptable";
        String strModelPrefix = modelPrefix ? "/models/adaptecho" : "";
        String url = strModelPrefix + "/adapters/" + adapterName + "/update?pin=true";
        request(channel, HttpMethod.POST, url);
        assertHttpOk();

        StatusResponse statusResp = JsonUtils.GSON.fromJson(result, StatusResponse.class);
        assertEquals(statusResp.getStatus(), "Adapter " + adapterName + " updated");

        // Assert adapter updated
        url = strModelPrefix + "/adapters/" + adapterName;
        request(channel, HttpMethod.GET, url);
        assertHttpOk();

        DescribeAdapterResponse resp =
                JsonUtils.GSON.fromJson(result, DescribeAdapterResponse.class);
        assertEquals(resp.getName(), adapterName);
        assertEquals(resp.getSrc(), "src");
        assertTrue(resp.isPreload());
        assertTrue(resp.isPin());
    }

    private void testUpdateAdapterModelNotFound() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        String strModelPrefix = "/models/invalid_model";
        String url = strModelPrefix + "/adapters/adaptable/update?src=src1";
        request(channel, HttpMethod.POST, url);
        channel.closeFuture().sync();
        channel.close().sync();
        assertHttpCode(HttpResponseStatus.NOT_FOUND.code());
    }

    private void testUpdateAdapterNotFound() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        String strModelPrefix = "/models/adaptecho";
        String url = strModelPrefix + "/adapters/invalid_adapter/update?src=src1";
        request(channel, HttpMethod.POST, url);
        channel.closeFuture().sync();
        channel.close().sync();
        assertHttpCode(HttpResponseStatus.NOT_FOUND.code());
    }

    private void testUpdateAdapterHandlerError() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        String modelName = "adaptecho";
        String adapterName = "adaptable";
        String strModelPrefix = "/models/" + modelName;
        String url =
                strModelPrefix
                        + "/adapters/"
                        + adapterName
                        + "/update?src=src1&load=false&error=true";
        request(channel, HttpMethod.POST, url);
        channel.closeFuture().sync();
        channel.close().sync();
        assertHttpCode(HttpResponseStatus.FAILED_DEPENDENCY.code());

        // Assert adapter not updated
        channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        url = strModelPrefix + "/adapters/" + adapterName;
        request(channel, HttpMethod.GET, url);
        assertHttpOk();

        DescribeAdapterResponse resp =
                JsonUtils.GSON.fromJson(result, DescribeAdapterResponse.class);
        assertEquals(resp.getName(), adapterName);
        assertEquals(resp.getSrc(), "src");
        assertTrue(resp.isPreload());
        assertFalse(resp.isPin());
    }

    private void testUpdateAdapterOom() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        String modelName = "adaptecho";
        String adapterName = "adaptable";
        String strModelPrefix = "/models/" + modelName;
        String url =
                strModelPrefix
                        + "/adapters/"
                        + adapterName
                        + "/update?src=src1&load=false&oom=true";
        request(channel, HttpMethod.POST, url);
        channel.closeFuture().sync();
        channel.close().sync();
        assertHttpCode(HttpResponseStatus.INSUFFICIENT_STORAGE.code());

        // Assert adapter not updated
        channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        url = strModelPrefix + "/adapters/" + adapterName;
        request(channel, HttpMethod.GET, url);
        assertHttpOk();

        DescribeAdapterResponse resp =
                JsonUtils.GSON.fromJson(result, DescribeAdapterResponse.class);
        assertEquals(resp.getName(), adapterName);
        assertEquals(resp.getSrc(), "src");
        assertTrue(resp.isPreload());
        assertFalse(resp.isPin());
    }

    private void testAdapterMissing() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.INFERENCE);
        assertNotNull(channel);

        String url = "/predictions/adaptecho?adapter=adaptable";
        DefaultFullHttpRequest req =
                new DefaultFullHttpRequest(HttpVersion.HTTP_1_1, HttpMethod.POST, url);
        req.content().writeBytes("testPredictAdapter".getBytes(StandardCharsets.UTF_8));
        HttpUtil.setContentLength(req, req.content().readableBytes());
        req.headers().set(HttpHeaderNames.CONTENT_TYPE, HttpHeaderValues.TEXT_PLAIN);
        request(channel, req);
        channel.closeFuture().sync();
        channel.close().sync();

        if (!System.getProperty("os.name").startsWith("Win")) {
            assertHttpCode(HttpResponseStatus.FAILED_DEPENDENCY.code());
        }
    }

    private void testAdapterNoPredictRegister() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.INFERENCE);
        assertNotNull(channel);

        String url = "/predictions/adaptecho?adapter=adaptable";
        DefaultFullHttpRequest req =
                new DefaultFullHttpRequest(HttpVersion.HTTP_1_1, HttpMethod.POST, url);
        req.headers().set("handler", "register_adapter");
        req.headers().set("name", "malicious_name");
        req.headers().set("src", "malicious_url");
        req.content().writeBytes("tt".getBytes(StandardCharsets.UTF_8));
        HttpUtil.setContentLength(req, req.content().readableBytes());
        req.headers().set(HttpHeaderNames.CONTENT_TYPE, HttpHeaderValues.TEXT_PLAIN);
        request(channel, req);
        channel.closeFuture().sync();
        channel.close().sync();

        if (!System.getProperty("os.name").startsWith("Win")) {
            assertHttpCode(HttpResponseStatus.BAD_REQUEST.code());
        }
    }

    private void testAdapterPredict(Channel channel) throws InterruptedException {
        testAdapterPredict(channel, "adaptecho", "adaptable", "opt");
    }

    private void testAdapterPredict(
            Channel channel, String model, String adapter, String adaptOption)
            throws InterruptedException {
        logTestFunction();
        String url = "/predictions/" + model + "?adapter=" + adapter;
        String payload = "testPredictAdapter";
        DefaultFullHttpRequest req =
                new DefaultFullHttpRequest(HttpVersion.HTTP_1_1, HttpMethod.POST, url);
        req.content().writeBytes(payload.getBytes(StandardCharsets.UTF_8));
        HttpUtil.setContentLength(req, req.content().readableBytes());
        req.headers().set(HttpHeaderNames.CONTENT_TYPE, HttpHeaderValues.TEXT_PLAIN);
        request(channel, req);
        assertHttpOk();
        assertEquals(result, adapter + adaptOption + payload);
    }

    private void testAdapterDirPredict(Channel channel) throws InterruptedException {
        logTestFunction();
        String url = "/predictions/adaptecho?adapter=myBuiltinAdapter";
        DefaultFullHttpRequest req =
                new DefaultFullHttpRequest(HttpVersion.HTTP_1_1, HttpMethod.POST, url);
        req.content().writeBytes("testPredictBuiltinAdapter".getBytes(StandardCharsets.UTF_8));
        HttpUtil.setContentLength(req, req.content().readableBytes());
        req.headers().set(HttpHeaderNames.CONTENT_TYPE, HttpHeaderValues.TEXT_PLAIN);
        request(channel, req);
        assertHttpOk();
        assertEquals(result, "myBuiltinAdaptertestPredictBuiltinAdapter");
    }

    private void testAdapterWorkflowPredict(Channel channel, String workflow, String prefix)
            throws InterruptedException {
        logTestFunction();
        String url = "/predictions/" + workflow;
        DefaultFullHttpRequest req =
                new DefaultFullHttpRequest(HttpVersion.HTTP_1_1, HttpMethod.POST, url);
        req.content().writeBytes("testAWP".getBytes(StandardCharsets.UTF_8));
        HttpUtil.setContentLength(req, req.content().readableBytes());
        req.headers().set(HttpHeaderNames.CONTENT_TYPE, HttpHeaderValues.TEXT_PLAIN);
        request(channel, req);
        assertHttpOk();
        assertEquals(result, prefix + "testAWP");
    }

    private void testRegisterAdapterWorkflowTemplate(Channel channel) throws InterruptedException {
        logTestFunction();
        String adapterUrl = "dummy";
        String modelUrl = URLEncoder.encode("src/test/resources/adaptecho", StandardCharsets.UTF_8);

        String url =
                "/workflows?template=adapter&adapter=a&url=" + adapterUrl + "&model=" + modelUrl;
        request(channel, HttpMethod.POST, url);

        StatusResponse resp = JsonUtils.GSON.fromJson(result, StatusResponse.class);
        assertEquals(resp.getStatus(), "Workflow \"a\" registered.");
    }

    private void testAdapterInvoke(Channel channel) throws InterruptedException {
        logTestFunction();
        String url = "/invocations?model_name=adaptecho&adapter=adaptable";
        DefaultFullHttpRequest req =
                new DefaultFullHttpRequest(HttpVersion.HTTP_1_1, HttpMethod.POST, url);
        req.content().writeBytes("testInvokeAdapter".getBytes(StandardCharsets.UTF_8));
        HttpUtil.setContentLength(req, req.content().readableBytes());
        req.headers().set(HttpHeaderNames.CONTENT_TYPE, HttpHeaderValues.TEXT_PLAIN);
        request(channel, req);

        assertHttpOk();
        assertEquals(result, "adaptableopttestInvokeAdapter");
    }

    private void testListAdapter(Channel channel, boolean modelPrefix) throws InterruptedException {
        logTestFunction();
        String strModelPrefix = modelPrefix ? "/models/adaptecho" : "";
        String url = strModelPrefix + "/adapters";
        request(channel, HttpMethod.GET, url);
        assertHttpOk();

        ListAdaptersResponse resp = JsonUtils.GSON.fromJson(result, ListAdaptersResponse.class);
        assertTrue(resp.getAdapters().stream().anyMatch(a -> "adaptable".equals(a.getName())));
    }

    private void testListAdapterModelNotFound() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        String strModelPrefix = "/models/invalid_model";
        String url = strModelPrefix + "/adapters";
        request(channel, HttpMethod.GET, url);
        channel.closeFuture().sync();
        channel.close().sync();
        assertHttpCode(HttpResponseStatus.NOT_FOUND.code());
    }

    private void testDescribeAdapter(Channel channel, boolean modelPrefix)
            throws InterruptedException {
        logTestFunction();
        String strModelPrefix = modelPrefix ? "/models/adaptecho" : "";
        String url = strModelPrefix + "/adapters/adaptable";
        request(channel, HttpMethod.GET, url);
        assertHttpOk();

        DescribeAdapterResponse resp =
                JsonUtils.GSON.fromJson(result, DescribeAdapterResponse.class);
        assertEquals(resp.getName(), "adaptable");
        assertEquals(resp.getSrc(), "src");
        assertTrue(resp.isPreload());
        assertTrue(resp.isPin());
    }

    private void testDescribeAdapterModelNotFound() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        String strModelPrefix = "/models/invalid_model";
        String url = strModelPrefix + "/adapters/adaptable";
        request(channel, HttpMethod.GET, url);
        channel.closeFuture().sync();
        channel.close().sync();
        assertHttpCode(HttpResponseStatus.NOT_FOUND.code());
    }

    private void testDescribeAdapterNotFound() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        String strModelPrefix = "/models/adaptecho";
        String url = strModelPrefix + "/adapters/invalid_adapter";
        request(channel, HttpMethod.GET, url);
        channel.closeFuture().sync();
        channel.close().sync();
        assertHttpCode(HttpResponseStatus.NOT_FOUND.code());
    }

    private void testAdapterScale(Channel channel) throws InterruptedException {
        logTestFunction();
        request(channel, HttpMethod.PUT, "/models/adaptecho?min_worker=4&max_worker=4");

        StatusResponse resp = JsonUtils.GSON.fromJson(result, StatusResponse.class);
        assertEquals(
                resp.getStatus(),
                "Workflow \"adaptecho\" worker scaled. New Worker configuration min workers:4 max"
                        + " workers:4");

        // Runs prediction after scaling
        // Has 3/4 chance to hit a worker that was scaled
        testAdapterPredict(channel);
    }

    private void testUnregisterAdapter(Channel channel, boolean modelPrefix)
            throws InterruptedException {
        logTestFunction();
        String strModelPrefix = modelPrefix ? "/models/adaptecho" : "";
        String adapterName = "adaptable";
        String url = strModelPrefix + "/adapters/" + adapterName;
        request(channel, HttpMethod.DELETE, url);
        assertHttpOk();

        StatusResponse statusResp = JsonUtils.GSON.fromJson(result, StatusResponse.class);
        assertEquals(statusResp.getStatus(), "Adapter " + adapterName + " unregistered");

        // Assert adapter unregistered
        channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        url = strModelPrefix + "/adapters";
        request(channel, HttpMethod.GET, url);
        assertHttpOk();

        ListAdaptersResponse resp = JsonUtils.GSON.fromJson(result, ListAdaptersResponse.class);
        assertFalse(resp.getAdapters().stream().anyMatch(a -> adapterName.equals(a.getName())));
    }

    private void testUnregisterAdapterModelNotFound() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        String strModelPrefix = "/models/invalid_model";
        String url = strModelPrefix + "/adapters/adaptable";
        request(channel, HttpMethod.DELETE, url);
        channel.closeFuture().sync();
        channel.close().sync();
        assertHttpCode(HttpResponseStatus.NOT_FOUND.code());
    }

    private void testUnregisterAdapterNotFound() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        String strModelPrefix = "/models/adaptecho";
        String url = strModelPrefix + "/adapters/invalid_adapter";
        request(channel, HttpMethod.DELETE, url);
        channel.closeFuture().sync();
        channel.close().sync();
        assertHttpCode(HttpResponseStatus.NOT_FOUND.code());
    }

    private void testDescribeApi(Channel channel) throws InterruptedException {
        logTestFunction();
        request(channel, HttpMethod.OPTIONS, "/predictions/mlp");

        assertEquals(result, "{}\n");
    }

    private void testStaticHtmlRequest() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.INFERENCE);
        assertNotNull(channel);

        request(channel, HttpMethod.GET, "/");

        assertHttpOk();
    }

    private void testPredictionsInvalidRequestSize(Channel channel) throws InterruptedException {
        logTestFunction();
        DefaultFullHttpRequest req =
                new DefaultFullHttpRequest(
                        HttpVersion.HTTP_1_1, HttpMethod.POST, "/predictions/mlp");

        req.content().writeZero(11485760);
        HttpUtil.setContentLength(req, req.content().readableBytes());
        req.headers().set(HttpHeaderNames.CONTENT_TYPE, HttpHeaderValues.APPLICATION_OCTET_STREAM);
        request(channel, req);

        assertHttpCode(HttpResponseStatus.REQUEST_ENTITY_TOO_LARGE.code());
    }

    private void testInvalidUri() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.INFERENCE);
        assertNotNull(channel);

        request(channel, HttpMethod.GET, "/InvalidUrl");
        channel.closeFuture().sync();
        channel.close().sync();

        if (!System.getProperty("os.name").startsWith("Win")) {
            ErrorResponse resp = JsonUtils.GSON.fromJson(result, ErrorResponse.class);
            assertEquals(resp.getCode(), HttpResponseStatus.NOT_FOUND.code());
            assertEquals(resp.getMessage(), ERROR_NOT_FOUND);
        }
    }

    private void testInvalidKServeDescribeModel() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.INFERENCE);
        assertNotNull(channel);

        request(channel, HttpMethod.GET, "/v2/models/res");
        channel.closeFuture().sync();
        channel.close().sync();

        if (!System.getProperty("os.name").startsWith("Win")) {
            Type type = new TypeToken<HashMap<String, String>>() {}.getType();
            Map<String, String> map = JsonUtils.GSON.fromJson(result, type);
            assertHttpCode(HttpResponseStatus.NOT_FOUND.code());
            String errorMsg = "Model not found: res";
            assertEquals(map.get("error"), errorMsg);
        }
    }

    private void testInvalidDescribeModel() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.INFERENCE);
        assertNotNull(channel);

        request(channel, HttpMethod.OPTIONS, "/predictions/InvalidModel");
        channel.closeFuture().sync();
        channel.close().sync();

        if (!System.getProperty("os.name").startsWith("Win")) {
            ErrorResponse resp = JsonUtils.GSON.fromJson(result, ErrorResponse.class);
            assertHttpCode(HttpResponseStatus.NOT_FOUND.code());
            assertEquals(resp.getMessage(), "Model or workflow not found: InvalidModel");
        }
    }

    private void testInvalidPredictionsUri() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.INFERENCE);
        assertNotNull(channel);

        request(channel, HttpMethod.GET, "/predictions");
        channel.closeFuture().sync();
        channel.close().sync();

        if (!System.getProperty("os.name").startsWith("Win")) {
            ErrorResponse resp = JsonUtils.GSON.fromJson(result, ErrorResponse.class);
            assertEquals(resp.getCode(), HttpResponseStatus.NOT_FOUND.code());
            assertEquals(resp.getMessage(), ERROR_NOT_FOUND);
        }
    }

    private void testPredictionsModelNotFound() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.INFERENCE);
        assertNotNull(channel);

        request(channel, HttpMethod.GET, "/predictions/InvalidModel");
        channel.closeFuture().sync();
        channel.close().sync();

        if (!System.getProperty("os.name").startsWith("Win")) {
            ErrorResponse resp = JsonUtils.GSON.fromJson(result, ErrorResponse.class);
            assertEquals(resp.getCode(), HttpResponseStatus.NOT_FOUND.code());
            assertEquals(resp.getMessage(), "Model or workflow not found: InvalidModel");
        }
    }

    private void testInvalidManagementUri() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        request(channel, HttpMethod.GET, "/InvalidUrl");
        channel.closeFuture().sync();
        channel.close().sync();

        if (!System.getProperty("os.name").startsWith("Win")) {
            ErrorResponse resp = JsonUtils.GSON.fromJson(result, ErrorResponse.class);
            assertEquals(resp.getCode(), HttpResponseStatus.NOT_FOUND.code());
            assertEquals(resp.getMessage(), ERROR_NOT_FOUND);
        }
    }

    private void testInvalidManagementMethod() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        request(channel, HttpMethod.PUT, "/models");
        channel.closeFuture().sync();
        channel.close().sync();

        if (!System.getProperty("os.name").startsWith("Win")) {
            ErrorResponse resp = JsonUtils.GSON.fromJson(result, ErrorResponse.class);
            assertEquals(resp.getCode(), HttpResponseStatus.METHOD_NOT_ALLOWED.code());
            assertEquals(resp.getMessage(), ERROR_METHOD_NOT_ALLOWED);
        }

        channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        request(channel, HttpMethod.PUT, "/server/metrics");
        channel.closeFuture().sync();
        channel.close().sync();

        if (!System.getProperty("os.name").startsWith("Win")) {
            ErrorResponse resp = JsonUtils.GSON.fromJson(result, ErrorResponse.class);
            assertEquals(resp.getCode(), HttpResponseStatus.METHOD_NOT_ALLOWED.code());
            assertEquals(resp.getMessage(), ERROR_METHOD_NOT_ALLOWED);
        }
    }

    private void testInvalidPredictionsMethod() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        request(channel, HttpMethod.POST, "/models/noop");
        channel.closeFuture().sync();
        channel.close().sync();

        if (!System.getProperty("os.name").startsWith("Win")) {
            ErrorResponse resp = JsonUtils.GSON.fromJson(result, ErrorResponse.class);
            assertEquals(resp.getCode(), HttpResponseStatus.METHOD_NOT_ALLOWED.code());
            assertEquals(resp.getMessage(), ERROR_METHOD_NOT_ALLOWED);
        }
    }

    private void testDescribeModelNotFound() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        request(channel, HttpMethod.GET, "/models/InvalidModel");
        channel.closeFuture().sync();
        channel.close().sync();

        if (!System.getProperty("os.name").startsWith("Win")) {
            ErrorResponse resp = JsonUtils.GSON.fromJson(result, ErrorResponse.class);
            assertEquals(resp.getCode(), HttpResponseStatus.NOT_FOUND.code());
            assertEquals(resp.getMessage(), "Workflow not found: InvalidModel");
        }
    }

    private void testRegisterModelMissingUrl() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        request(channel, HttpMethod.POST, "/models");
        channel.closeFuture().sync();
        channel.close().sync();

        if (!System.getProperty("os.name").startsWith("Win")) {
            ErrorResponse resp = JsonUtils.GSON.fromJson(result, ErrorResponse.class);
            assertEquals(resp.getCode(), configManager.getBadRequestErrorHttpCode());
            assertEquals(resp.getMessage(), "Parameter url is required.");
        }
    }

    private void testRegisterModelNotFound() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);
        request(channel, HttpMethod.POST, "/models?url=InvalidUrl");
        channel.closeFuture().sync();
        channel.close().sync();

        if (!System.getProperty("os.name").startsWith("Win")) {
            ErrorResponse resp = JsonUtils.GSON.fromJson(result, ErrorResponse.class);
            assertEquals(resp.getCode(), HttpResponseStatus.NOT_FOUND.code());
            assertEquals(resp.getType(), "ModelNotFoundException");
        }
    }

    private void testRegisterModelConflict() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        String modelUrl = "djl://ai.djl.zoo/mlp/0.0.3/mlp";
        Map<String, String> map = Map.of("model_name", "mlp_2", "url", modelUrl);

        DefaultFullHttpRequest req =
                new DefaultFullHttpRequest(HttpVersion.HTTP_1_1, HttpMethod.POST, "/models");
        req.content().writeCharSequence(JsonUtils.GSON.toJson(map), StandardCharsets.UTF_8);
        HttpUtil.setContentLength(req, req.content().readableBytes());
        req.headers().set(HttpHeaderNames.CONTENT_TYPE, HttpHeaderValues.APPLICATION_JSON);

        request(channel, req);
        channel.closeFuture().sync();
        channel.close().sync();

        if (!System.getProperty("os.name").startsWith("Win")) {
            ErrorResponse resp = JsonUtils.GSON.fromJson(result, ErrorResponse.class);
            assertEquals(resp.getCode(), HttpResponseStatus.CONFLICT.code());
            assertEquals(resp.getMessage(), "Workflow mlp_2 is already registered.");
        }
    }

    private void testScaleModelNotFound() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        request(channel, HttpMethod.PUT, "/models/fake");
        channel.closeFuture().sync();
        channel.close().sync();

        if (!System.getProperty("os.name").startsWith("Win")) {
            ErrorResponse resp = JsonUtils.GSON.fromJson(result, ErrorResponse.class);
            assertEquals(resp.getCode(), HttpResponseStatus.NOT_FOUND.code());
            assertEquals(resp.getMessage(), "Model or workflow not found: fake");
        }
    }

    private void testUnregisterModelNotFound() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        request(channel, HttpMethod.DELETE, "/models/fake");
        channel.closeFuture().sync();
        channel.close().sync();

        if (!System.getProperty("os.name").startsWith("Win")) {
            ErrorResponse resp = JsonUtils.GSON.fromJson(result, ErrorResponse.class);
            assertEquals(resp.getCode(), HttpResponseStatus.NOT_FOUND.code());
            assertEquals(resp.getMessage(), "Model or workflow not found: fake");
        }
    }

    private void testServiceUnavailable() throws InterruptedException {
        logTestFunction();
        Channel channel = connect(Connector.ConnectorType.MANAGEMENT);
        assertNotNull(channel);

        request(channel, HttpMethod.PUT, "/models/mlp_2?min_worker=0&max_worker=0");

        DefaultFullHttpRequest req =
                new DefaultFullHttpRequest(
                        HttpVersion.HTTP_1_1, HttpMethod.POST, "/predictions/mlp_2");
        req.content().writeBytes(testImage);
        HttpUtil.setContentLength(req, req.content().readableBytes());
        req.headers().set(HttpHeaderNames.CONTENT_TYPE, HttpHeaderValues.APPLICATION_OCTET_STREAM);
        request(channel, req);
        channel.closeFuture().sync();
        channel.close().sync();

        if (!System.getProperty("os.name").startsWith("Win")) {
            ErrorResponse resp = JsonUtils.GSON.fromJson(result, ErrorResponse.class);
            assertEquals(resp.getCode(), configManager.getWlmErrorHttpCode());
            assertEquals(resp.getMessage(), "All model workers has been shutdown: mlp_2");
        }

        channel = connect(Connector.ConnectorType.INFERENCE);
        request(channel, HttpMethod.GET, "/ping");
        assertHttpCode(HttpResponseStatus.SERVICE_UNAVAILABLE.code());
    }

    private void testKServeV2HealthReady(Channel channel) throws InterruptedException {
        logTestFunction();
        request(channel, HttpMethod.GET, "/v2/health/ready");
        assertHttpOk();
        assertTrue(headers.contains("x-request-id"));
    }

    private void testKServeV2HealthLive(Channel channel) throws InterruptedException {
        logTestFunction();
        request(channel, HttpMethod.GET, "/v2/health/live");
        assertHttpOk();
        assertTrue(headers.contains("x-request-id"));
    }

    private void testKServeV2ModelReady(Channel channel) throws InterruptedException {
        logTestFunction();
        request(channel, HttpMethod.GET, "/v2/models/mlp/ready");
        assertHttpOk();
        assertTrue(headers.contains("x-request-id"));
    }

    private void testKServeV2Infer(Channel channel) throws InterruptedException {
        logTestFunction();
        String url = URLEncoder.encode("file:src/test/resources/identity", StandardCharsets.UTF_8);
        url = "/models?model_name=identity&min_worker=1&url=" + url;
        request(channel, HttpMethod.POST, url);
        assertHttpOk();

        DefaultFullHttpRequest req =
                new DefaultFullHttpRequest(
                        HttpVersion.HTTP_1_1, HttpMethod.POST, "/v2/models/identity/infer");

        Map<String, String> output = new ConcurrentHashMap<>();
        output.put("name", "output0");
        Map<String, Object> input = new ConcurrentHashMap<>();
        input.put("name", "input0");
        input.put("datatype", "INT8");
        input.put("shape", new long[] {1, 10});
        input.put("data", new double[10]);
        Map<String, Object> data = new ConcurrentHashMap<>();
        data.put("id", "42");
        data.put("inputs", new Object[] {input});
        data.put("outputs", new Object[] {output});

        // trigger model metrics logging
        req.content().writeCharSequence(JsonUtils.GSON.toJson(data), StandardCharsets.UTF_8);
        HttpUtil.setContentLength(req, req.content().readableBytes());
        req.headers().set(HttpHeaderNames.CONTENT_TYPE, HttpHeaderValues.APPLICATION_JSON);
        request(channel, req);
        assertHttpOk();

        req =
                new DefaultFullHttpRequest(
                        HttpVersion.HTTP_1_1, HttpMethod.POST, "/v2/models/identity/infer");
        req.content().writeCharSequence(JsonUtils.GSON.toJson(data), StandardCharsets.UTF_8);
        HttpUtil.setContentLength(req, req.content().readableBytes());
        req.headers().set(HttpHeaderNames.CONTENT_TYPE, HttpHeaderValues.APPLICATION_JSON);
        request(channel, req);

        request(channel, HttpMethod.DELETE, "/models/identity");
        assertHttpOk();
    }

    private boolean checkWorkflowRegistered(Channel channel, String workflowName)
            throws InterruptedException {
        for (int i = 0; i < 5; ++i) {
            String token = "";
            while (token != null) {
                request(channel, HttpMethod.GET, "/workflows?limit=1&next_page_token=" + token);

                ListWorkflowsResponse resp =
                        JsonUtils.GSON.fromJson(result, ListWorkflowsResponse.class);
                for (WorkflowItem item : resp.getWorkflows()) {
                    if (workflowName.equals(item.getWorkflowName())) {
                        return true;
                    }
                }
                token = resp.getNextPageToken();
            }
            Thread.sleep(100);
        }
        return false;
    }

    private void logTestFunction() {
        StackTraceElement[] stacktrace = Thread.currentThread().getStackTrace();
        StackTraceElement e = stacktrace[2];
        String methodName = e.getMethodName();
        logger.info("======== Running {}() ========", methodName);
    }

    private void request(Channel channel, HttpMethod method, String url)
            throws InterruptedException {
        request(channel, new DefaultFullHttpRequest(HttpVersion.HTTP_1_1, method, url));
    }

    private void request(Channel channel, HttpRequest req) throws InterruptedException {
        reset();
        if (!req.headers().contains(HttpHeaderNames.HOST)) {
            // Netty's HttpClientCodec does not add a Host header, so set a valid one here; the
            // management request checks reject requests without an accepted Host. Tests that
            // exercise the missing-Host rejection set their own request and are left untouched.
            req.headers().set(HttpHeaderNames.HOST, "127.0.0.1");
        }
        if (channel.isActive()) {
            channel.writeAndFlush(req).sync();
        } else {
            fail("Channel closed unexpectedly.");
        }
        Assert.assertTrue(latch.await(2, TimeUnit.MINUTES));
    }

    private void assertHttpOk() {
        assertHttpCode(HttpResponseStatus.OK.code());
    }

    private void assertHttpCode(int code) {
        if (httpStatus.code() != code) {
            logger.error("Expected {}, actual: {}, result: {}", code, httpStatus, result);
            logger.error("", new Exception());
            Assert.fail();
        }
    }

    private Channel connect(Connector.ConnectorType type) {
        return connect(type, 0);
    }

    private Channel connect(Connector.ConnectorType type, int mode) {
        final Connector connector = configManager.getConnector(type);
        try {
            Bootstrap b = new Bootstrap();
            final SslContext sslCtx =
                    SslContextBuilder.forClient()
                            .trustManager(InsecureTrustManagerFactory.INSTANCE)
                            .build();
            EventLoopGroup elg = Connector.newEventLoopGroup(1);
            eventLoopGroups.add(elg);
            b.group(elg)
                    .channel(connector.getClientChannel())
                    .option(ChannelOption.CONNECT_TIMEOUT_MILLIS, 10000)
                    .handler(
                            new ChannelInitializer<>() {

                                /** {@inheritDoc} */
                                @Override
                                public void initChannel(Channel ch) {
                                    ChannelPipeline p = ch.pipeline();
                                    if (connector.isSsl()) {
                                        p.addLast(sslCtx.newHandler(ch.alloc()));
                                    }
                                    p.addLast(new ReadTimeoutHandler(30));
                                    p.addLast(new HttpClientCodec());
                                    p.addLast(new HttpContentDecompressor());
                                    p.addLast(new ChunkedWriteHandler());
                                    p.addLast(new HttpObjectAggregator(6553600));
                                    p.addLast(new TestHandler(mode));
                                }
                            });

            return b.connect(connector.getSocketAddress()).sync().channel();
        } catch (Throwable t) {
            logger.warn("Connect error.", t);
        }
        throw new AssertionError("Failed connect to model server.");
    }

    private void reset() {
        result = null;
        httpStatus = null;
        headers = null;
        latch = new CountDownLatch(1);
    }

    @ChannelHandler.Sharable
    private class TestHandler extends SimpleChannelInboundHandler<FullHttpResponse> {

        private int mode;

        TestHandler(int mode) {
            this.mode = mode;
        }

        /** {@inheritDoc} */
        @Override
        public void channelRead0(ChannelHandlerContext ctx, FullHttpResponse msg) {
            if (mode == 0) {
                httpStatus = msg.status();
            } else {
                httpStatus2 = msg.status();
            }
            result = msg.content().toString(StandardCharsets.UTF_8);
            headers = msg.headers();
            countDown();
        }

        /** {@inheritDoc} */
        @Override
        public void exceptionCaught(ChannelHandlerContext ctx, Throwable cause) {
            logger.error("Unknown exception", cause);
            ctx.close();
            countDown();
        }

        private void countDown() {
            if (mode == 0) {
                latch.countDown();
            } else {
                latch2.countDown();
            }
        }
    }

    private static final class Listener extends ModelServerListenerAdapter {}
}
