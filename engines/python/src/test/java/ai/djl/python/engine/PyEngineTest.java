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

import ai.djl.Device;
import ai.djl.Model;
import ai.djl.ModelException;
import ai.djl.engine.Engine;
import ai.djl.engine.EngineException;
import ai.djl.inference.Predictor;
import ai.djl.inference.streaming.ChunkedBytesSupplier;
import ai.djl.modality.Input;
import ai.djl.modality.Output;
import ai.djl.ndarray.BytesSupplier;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.repository.zoo.Criteria;
import ai.djl.repository.zoo.ZooModel;
import ai.djl.training.util.DownloadUtils;
import ai.djl.translate.NoopServingTranslatorFactory;
import ai.djl.translate.NoopTranslator;
import ai.djl.translate.TranslateException;
import ai.djl.translate.Translator;
import ai.djl.util.JsonUtils;
import ai.djl.util.RandomUtils;
import ai.djl.util.Utils;

import com.google.gson.JsonElement;
import com.google.gson.reflect.TypeToken;

import io.netty.channel.Channel;
import io.netty.channel.embedded.EmbeddedChannel;
import io.netty.channel.epoll.Epoll;
import io.netty.channel.kqueue.KQueue;

import org.testng.Assert;
import org.testng.SkipException;
import org.testng.annotations.AfterClass;
import org.testng.annotations.AfterMethod;
import org.testng.annotations.BeforeClass;
import org.testng.annotations.Test;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.lang.management.ManagementFactory;
import java.lang.management.ThreadInfo;
import java.lang.reflect.Field;
import java.lang.reflect.Type;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.attribute.BasicFileAttributes;
import java.nio.file.attribute.PosixFilePermissions;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ForkJoinWorkerThread;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.locks.ReentrantLock;
import java.util.function.BooleanSupplier;

public class PyEngineTest {

    // what the async echo model answers to asyncEchoInput
    private static final String ECHOED = "request unit testing async mode";

    private static final String ENGINE_METRICS_SWITCH = "SERVING_ENGINE_METRICS";
    private static final String ENGINE_METRICS_PREFIX = "engine_metrics_socket.";

    @BeforeClass
    public void setUp() {
        System.setProperty("ENGINE_CACHE_DIR", "build/cache");
    }

    @AfterClass
    public void tierDown() {
        System.clearProperty("ENGINE_CACHE_DIR");
    }

    @AfterMethod(alwaysRun = true)
    public void clearEngineMetricsSwitch() {
        System.clearProperty(ENGINE_METRICS_SWITCH);
    }

    @Test
    public void testPyEngine() {
        Engine engine = Engine.getInstance();
        Assert.assertNotNull(engine.getVersion());
        Assert.assertTrue(engine.toString().startsWith("Python:"));
        Assert.assertThrows(UnsupportedOperationException.class, engine::newGradientCollector);
        Assert.assertThrows(UnsupportedOperationException.class, () -> engine.newSymbolBlock(null));
    }

    @Test
    public void testNDArray() {
        try (NDManager manager = NDManager.newBaseManager()) {
            NDArray zeros = manager.zeros(new Shape(1, 2));
            float[] data = zeros.toFloatArray();
            Assert.assertEquals(data[0], 0);

            NDArray ones = manager.ones(new Shape(1, 2));
            data = ones.toFloatArray();
            Assert.assertEquals(data[0], 1);

            float[] buf = {0f, 1f, 2f, 3f};
            NDArray array = manager.create(buf);
            Assert.assertEquals(array.toFloatArray(), buf);
        }
    }

    @Test
    public void testModelLoadingTimeout() throws IOException, ModelException {
        Criteria<NDList, NDList> criteria =
                Criteria.builder()
                        .setTypes(NDList.class, NDList.class)
                        .optModelPath(Paths.get("src/test/resources/accumulate"))
                        .optTranslator(new NoopTranslator())
                        .optOption("model_loading_timeout", "1")
                        .optEngine("Python")
                        .build();

        try (ZooModel<NDList, NDList> model = criteria.loadModel()) {
            Assert.assertThrows(EngineException.class, model::newPredictor);
        }
    }

    @Test
    public void testPredictTimeout() throws IOException, ModelException {
        Criteria<NDList, NDList> criteria =
                Criteria.builder()
                        .setTypes(NDList.class, NDList.class)
                        .optModelPath(Paths.get("src/test/resources/accumulate"))
                        .optTranslator(new NoopTranslator())
                        .optOption("predict_timeout", "1")
                        .optEngine("Python")
                        .build();

        try (ZooModel<NDList, NDList> model = criteria.loadModel();
                Predictor<NDList, NDList> predictor = model.newPredictor()) {
            NDArray x = model.getNDManager().create(new float[] {1});
            Assert.assertThrows(TranslateException.class, () -> predictor.predict(new NDList(x)));
        }
    }

    @Test
    public void testPyModel() throws TranslateException, IOException, ModelException {
        Criteria<NDList, NDList> criteria =
                Criteria.builder()
                        .setTypes(NDList.class, NDList.class)
                        .optModelPath(Paths.get("src/test/resources/accumulate"))
                        .optTranslator(new NoopTranslator())
                        .optOption("env", "TEST_ENV1=a,TEST_ENV2=b")
                        .optEngine("Python")
                        .build();
        try (ZooModel<NDList, NDList> model = criteria.loadModel();
                Predictor<NDList, NDList> predictor = model.newPredictor()) {
            NDArray x = model.getNDManager().create(new float[] {1});
            predictor.predict(new NDList(x));
            NDList ret = predictor.predict(new NDList(x));
            float[] expected = {2};
            float[] actual = ret.head().toFloatArray();
            Assert.assertEquals(actual, expected);
        }
    }

    @Test
    public void testEchoModel() throws TranslateException, IOException, ModelException {
        // Echo model doesn't support initialize
        Criteria<NDList, NDList> criteria =
                Criteria.builder()
                        .setTypes(NDList.class, NDList.class)
                        .optModelPath(Paths.get("src/test/resources/echo"))
                        .optTranslator(new NoopTranslator())
                        .optEngine("Python")
                        .build();
        try (ZooModel<NDList, NDList> model = criteria.loadModel();
                Predictor<NDList, NDList> predictor = model.newPredictor()) {
            NDArray x = model.getNDManager().create(new float[] {1});
            NDList ret = predictor.predict(new NDList(x));
            float[] expected = {1};
            float[] actual = ret.head().toFloatArray();
            Assert.assertEquals(actual, expected);
        }
    }

    @Test
    public void testBatchEcho() throws TranslateException, IOException, ModelException {
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/echo"))
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            Input in1 = new Input();
            in1.add("test1");
            Input in2 = new Input();
            in2.add("test2");
            List<Input> batch = Arrays.asList(in1, in2);
            List<Output> out = predictor.batchPredict(batch);
            Assert.assertEquals(out.size(), 2);
            Assert.assertEquals(out.get(1).getAsString(0), "test2");
        }
    }

    @Test
    public void testStreamEcho()
            throws TranslateException,
                    IOException,
                    ModelException,
                    InterruptedException,
                    ExecutionException {
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/echo"))
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            Input input = new Input();
            input.add("stream", "true");
            Output out = predictor.predict(input);
            BytesSupplier supplier = out.getData();
            Assert.assertTrue(supplier instanceof ChunkedBytesSupplier);
            ChunkedBytesSupplier pub = (ChunkedBytesSupplier) supplier;
            byte[] buf = pub.getAsBytes();
            Assert.assertEquals(buf.length, 20);
        }
    }

    @Test
    public void testAdaptEchoModel() throws TranslateException, IOException, ModelException {
        // Echo model doesn't support initialize
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/adaptecho"))
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            Input input = new Input();
            input.add("input");
            input.add("adapter", "ad");
            Output output = predictor.predict(input);
            Assert.assertEquals(output.getData().getAsString(), "dynadinput");
        }
    }

    @Test
    public void testBatchAdaptEchoModel() throws TranslateException, IOException, ModelException {
        // Echo model doesn't support initialize
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/adaptecho"))
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            Input in0 = new Input();
            in0.add("input");
            in0.add("adapter", "ad0");
            Input in1 = new Input();
            in1.add("input");
            in1.add("adapter", "ad1");
            List<Output> outputs = predictor.batchPredict(Arrays.asList(in0, in1));
            Assert.assertEquals(outputs.get(0).getData().getAsString(), "dynad0input");
            Assert.assertEquals(outputs.get(1).getData().getAsString(), "dynad1input");
        }
    }

    @Test(expectedExceptions = EngineException.class, expectedExceptionsMessageRegExp = "OOM")
    public void testLoadModelOom()
            throws TranslateException, IOException, ModelException, InterruptedException {
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/oom"))
                        .optEngine("Python")
                        .build();
        ZooModel<Input, Output> model = criteria.loadModel();
        model.newPredictor();
    }

    @Test
    public void testInvokeModelOom()
            throws TranslateException, IOException, ModelException, InterruptedException {
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/echo"))
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            Input input = new Input();
            input.add("OOM", "true");
            Output out = predictor.predict(input);
            Assert.assertEquals(out.getCode(), 507);
        }
    }

    @Test
    public void testResnet18() throws TranslateException, IOException, ModelException {
        if (!Boolean.getBoolean("nightly")) {
            return;
        }
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/resnet18"))
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            Input input = new Input();
            Path file = Paths.get("build/test/kitten.jpg");
            DownloadUtils.download(
                    new URL("https://resources.djl.ai/images/kitten.jpg"), file, null);
            input.add("data", Files.readAllBytes(file));
            input.addProperty("Content-Type", "image/jpeg");
            Output output = predictor.predict(input);
            String classification = output.getData().getAsString();
            Type type = new TypeToken<Map<String, Double>>() {}.getType();
            Map<String, Double> map = JsonUtils.GSON.fromJson(classification, type);
            Assert.assertTrue(map.containsKey("tabby"));

            // Test batch predict
            List<Input> batch = Arrays.asList(input, input);
            List<Output> ret = predictor.batchPredict(batch);
            Assert.assertEquals(ret.size(), 2);

            // Test npz input
            NDArray ones = model.getNDManager().ones(new Shape(1, 3, 224, 224));
            NDList list = new NDList();
            list.add(ones);
            byte[] buf = list.encode(NDList.Encoding.NPZ);

            input = new Input();
            input.add("data", buf);
            input.addProperty("Content-Type", "tensor/npz");
            output = predictor.predict(input);
            String contentType = output.getProperty("Content-Type", "");
            Assert.assertEquals(contentType, "tensor/npz");
            NDList nd = output.getDataAsNDList(model.getNDManager());
            Assert.assertEquals(nd.get(0).toArray().length, 1000);
        }
    }

    @Test
    public void testResnet18BinaryMode() throws TranslateException, IOException, ModelException {
        if (!Boolean.getBoolean("nightly")) {
            return;
        }
        Criteria<NDList, NDList> criteria =
                Criteria.builder()
                        .setTypes(NDList.class, NDList.class)
                        .optModelPath(Paths.get("src/test/resources/resnet18"))
                        .optEngine("Python")
                        .build();
        try (ZooModel<NDList, NDList> model = criteria.loadModel();
                Predictor<NDList, NDList> predictor = model.newPredictor()) {
            NDArray x = model.getNDManager().ones(new Shape(1, 3, 224, 224));
            NDList ret = predictor.predict(new NDList(x));
            Assert.assertEquals(ret.get(0).getShape().get(1), 1000);
        }
    }

    @Test
    public void testResnet18HybridMode() throws TranslateException, IOException, ModelException {
        if (!Boolean.getBoolean("nightly")) {
            return;
        }
        Criteria<Input, Output> criteria1 =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/resnet18"))
                        .optEngine("Python")
                        .optOption("entryPoint", "processing.py")
                        .build();
        Criteria<NDList, NDList> criteria2 =
                Criteria.builder()
                        .setTypes(NDList.class, NDList.class)
                        .optModelPath(Paths.get("src/test/resources/resnet18"))
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> processingModel = criteria1.loadModel();
                Predictor<Input, Output> processingPredictor = processingModel.newPredictor();
                ZooModel<NDList, NDList> resnet18 = criteria2.loadModel();
                Predictor<NDList, NDList> predictor = resnet18.newPredictor();
                NDManager manager = NDManager.newBaseManager()) {

            Input preProcessing = new Input();
            Path file = Paths.get("build/test/kitten.jpg");
            DownloadUtils.download(
                    new URL("https://resources.djl.ai/images/kitten.jpg"), file, null);
            preProcessing.add("data", Files.readAllBytes(file));
            preProcessing.addProperty("Content-Type", "image/jpeg");
            // calling preprocess() function in processing.py
            preProcessing.addProperty("handler", "preprocess");
            Output preprocessed = processingPredictor.predict(preProcessing);
            NDList list = preprocessed.getDataAsNDList(manager);
            NDArray array = list.singletonOrThrow();
            Assert.assertEquals(array.getShape(), new Shape(1, 3, 224, 224));

            list = predictor.predict(list);
            Assert.assertEquals(list.get(0).getShape(), new Shape(1, 1000));

            Input postProcessing = new Input();
            postProcessing.add("data", list.encode());
            // calling postprocess() function in processing.py
            postProcessing.addProperty("handler", "postprocess");
            Output ret = processingPredictor.predict(postProcessing);
            String json = ret.getData().getAsString();
            Type type = new TypeToken<Map<String, Double>>() {}.getType();
            Map<String, Double> map = JsonUtils.GSON.fromJson(json, type);
            Assert.assertTrue(map.containsKey("tabby"));
        }
    }

    @Test
    public void testHuggingfaceModel() throws TranslateException, IOException, ModelException {
        if (!Boolean.getBoolean("nightly")) {
            return;
        }
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optEngine("Python")
                        .optModelPath(Paths.get("src/test/resources/huggingface"))
                        .optOption(
                                "entryPoint",
                                "https://raw.githubusercontent.com/deepjavalibrary/djl-serving/master/engines/python/setup/djl_python/huggingface.py")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            Input input = new Input();
            input.add(
                    "{\"question\": \"Why is model conversion important?\",\"context\": \"The"
                        + " option to convert models between FARM and transformers gives freedom to"
                        + " the user and let people easily switch between frameworks.\"}");
            input.addProperty("Content-Type", "application/json");
            Output output = predictor.predict(input);
            String classification = output.getData().getAsString();
            JsonElement json = JsonUtils.GSON.fromJson(classification, JsonElement.class);
            String answer = json.getAsJsonObject().get("answer").getAsString();
            Assert.assertEquals(
                    answer,
                    "gives freedom to the user and let people easily switch between frameworks");
        }
    }

    @Test
    public void testRollingBatch() throws Exception {
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optEngine("Python")
                        .optModelPath(Paths.get("src/test/resources/rolling_batch"))
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            List<Output> list = new ArrayList<>();
            for (int i = 0; i < 5; ++i) {
                Input input = new Input();
                input.add(
                        "{\"inputs\": \"request"
                                + i
                                + "\", \"parameters\": {\"max_length\": "
                                + (RandomUtils.nextInt(10) + 5)
                                + "}}");
                input.addProperty("Content-Type", "application/json");
                Output output = predictor.predict(input);
                list.add(output);
            }

            Output output = list.get(4);
            ChunkedBytesSupplier cbs = (ChunkedBytesSupplier) output.getData();
            Assert.assertNull(cbs.pollChunk());
            String ret = cbs.getAsString();
            System.out.println(ret);
            Assert.assertTrue(ret.startsWith(" token_request4_"));

            // a crash ends the requests of the batch with an error, where their clients would
            // otherwise wait for the chunk read timeout, makes room for a request that waits for
            // it, and leaves the batch free for new requests once the process is back. Checked
            // here, on the same model: the first rolling batch model closed in a JVM shuts down
            // the thread pool of all of them
            for (Output done : list) {
                ((ChunkedBytesSupplier) done.getData()).getAsString();
            }
            model.setProperty("retry_threshold", "10");
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            // a token every 0.1 s, so these still run when the process is killed. Three fill the
            // batch (max_rolling_batch_size=3), and a fourth waits for room
            List<Output> running = new ArrayList<>();
            for (int i = 0; i < 3; ++i) {
                running.add(predictor.predict(rollingBatchInput("long" + i, 1000)));
            }
            CompletableFuture<Output> waiting =
                    CompletableFuture.supplyAsync(
                            () -> {
                                try {
                                    return predictor.predict(rollingBatchInput("waiting", 1000));
                                } catch (TranslateException e) {
                                    throw new AssertionError(e);
                                }
                            });
            waitForRoomInTheBatch();
            ProcessHandle killed = process.getProcessHandle();
            kill(killed);
            for (Output out : running) {
                JsonElement json =
                        JsonUtils.GSON.fromJson(errorAfterTokens(out), JsonElement.class);
                Assert.assertEquals(json.getAsJsonObject().get("code").getAsInt(), 500);
                Assert.assertEquals(out.getCode(), 500);
            }
            Assert.assertNotNull(waiting.get(30, TimeUnit.SECONDS));

            waitFor("the restart", () -> replacedAndReady(process, killed));
            CompletableFuture<Output> after =
                    CompletableFuture.supplyAsync(
                            () -> {
                                try {
                                    return predictor.predict(rollingBatchInput("after", 5));
                                } catch (TranslateException e) {
                                    throw new AssertionError(e);
                                }
                            });
            ChunkedBytesSupplier cbs2 =
                    (ChunkedBytesSupplier) after.get(30, TimeUnit.SECONDS).getData();
            String token = new String(cbs2.nextChunk(30, TimeUnit.SECONDS), StandardCharsets.UTF_8);
            Assert.assertTrue(token.startsWith(" token_after_"), token);
        }
    }

    private static Input rollingBatchInput(String text, int maxLength) {
        Input input = new Input();
        input.add(
                "{\"inputs\": \""
                        + text
                        + "\", \"parameters\": {\"max_length\": "
                        + maxLength
                        + "}}");
        input.addProperty("Content-Type", "application/json");
        return input;
    }

    /** Waits until a request waits in {@link RollingBatch#addInput} for room in the batch. */
    private static void waitForRoomInTheBatch() throws InterruptedException {
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(60);
        while (System.nanoTime() < deadline) {
            for (Map.Entry<Thread, StackTraceElement[]> entry :
                    Thread.getAllStackTraces().entrySet()) {
                if (entry.getKey().getState() != Thread.State.TIMED_WAITING) {
                    continue;
                }
                for (StackTraceElement frame : entry.getValue()) {
                    if (RollingBatch.class.getName().equals(frame.getClassName())
                            && "addInput".equals(frame.getMethodName())) {
                        return;
                    }
                }
            }
            Thread.sleep(50);
        }
        throw new AssertionError("No request waits for room in the batch");
    }

    /** Reads the chunks of a rolling batch response up to the first that is not a token. */
    private static String errorAfterTokens(Output output) throws InterruptedException {
        // not hasNext(), which can return false just before the last chunk is queued
        ChunkedBytesSupplier cbs = (ChunkedBytesSupplier) output.getData();
        String chunk;
        do {
            chunk = new String(cbs.nextChunk(30, TimeUnit.SECONDS), StandardCharsets.UTF_8);
        } while (chunk.startsWith(" token_"));
        return chunk;
    }

    @Test
    public void testAsyncMode()
            throws TranslateException, IOException, ModelException, InterruptedException {
        int inferenceRequestSleepTime = 5;
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optEngine("Python")
                        .optModelPath(Paths.get("src/test/resources/async_echo"))
                        .build();
        List<Output> outputList = new ArrayList<>();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            long startTime = System.currentTimeMillis();
            for (int i = 0; i < 5; ++i) {
                String streaming = i % 2 == 0 ? "true" : "false";
                Input input = new Input();
                input.add(
                        "{\"inputs\": \"request"
                                + i
                                + "\", \"stream\": \""
                                + streaming
                                + "\", \"parameters\": {\"sleep_time\": "
                                + inferenceRequestSleepTime
                                + "}}");
                input.addProperty("Content-Type", "application/json");
                Output output = predictor.predict(input);
                outputList.add(output);
            }
            for (int i = 0; i < outputList.size(); ++i) {
                Output output = outputList.get(i);
                ChunkedBytesSupplier cbs = (ChunkedBytesSupplier) output.getData();
                // streaming validations
                if (i % 2 == 0) {
                    String[] expectedTokens = {
                        "request" + i + " unit", "testing", "async", "mode", "[DONE]"
                    };
                    for (int j = 0; j < 5; ++j) {
                        byte[] buf = cbs.nextChunk(5, TimeUnit.SECONDS);
                        String tokenJsonStr = new String(buf, StandardCharsets.UTF_8);
                        JsonElement json = JsonUtils.GSON.fromJson(tokenJsonStr, JsonElement.class);
                        String token = json.getAsJsonObject().get("token").getAsString();
                        System.out.println(token);
                        Assert.assertEquals(token, expectedTokens[j]);
                    }
                    Assert.assertFalse(cbs.hasNext());
                } else {
                    String ret = cbs.getAsString();
                    JsonElement json = JsonUtils.GSON.fromJson(ret, JsonElement.class);
                    String generatedText =
                            json.getAsJsonObject().get("generated_text").getAsString();
                    System.out.println(generatedText);
                    Assert.assertEquals(generatedText, "request" + i + " unit testing async mode");
                }
            }
            long endTime = System.currentTimeMillis();
            long totalTime = endTime - startTime;
            // Each request is sleeping for inferenceRequestSleepTime seconds, but in "parallel".
            // The total time for 5 requests should be close to inferenceRequestSleepTime seconds.
            System.out.println(
                    "Total time for 5 requests each taking about 5 seconds is " + totalTime + "ms");
            Assert.assertTrue(totalTime < (inferenceRequestSleepTime + 1) * 1000);
        }
    }

    @Test
    public void testModelException() throws TranslateException, IOException, ModelException {
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/echo"))
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            Input input = new Input();
            input.add("exception", "model error");
            Output output = predictor.predict(input);
            Assert.assertEquals(output.getCode(), 424);
            String ret = output.getData().getAsString();
            JsonElement json = JsonUtils.GSON.fromJson(ret, JsonElement.class);
            String error = json.getAsJsonObject().get("error").getAsString();
            Assert.assertEquals(error, "model error");

            input = new Input();
            input.add("typeerror", "type error");
            output = predictor.predict(input);
            Assert.assertEquals(output.getCode(), 500);

            // Test empty input
            input = new Input();
            input.add("exception", "");
            output = predictor.predict(input);
            Assert.assertEquals(output.getCode(), 424);

            input = new Input();
            input.add("broken_pool", "A child process terminated abruptly");
            output = predictor.predict(input);
            Assert.assertEquals(output.getCode(), 500);

            input = new Input();
            input.add("keyerror", "prompt");
            output = predictor.predict(input);
            Assert.assertEquals(output.getCode(), 424);

            input = new Input();
            input.add("typeerror_raise", "wrong type");
            output = predictor.predict(input);
            Assert.assertEquals(output.getCode(), 424);
        }
    }

    @Test
    public void testAsyncModeStreamingException()
            throws TranslateException, IOException, ModelException, InterruptedException {
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optEngine("Python")
                        .optModelPath(Paths.get("src/test/resources/async_echo"))
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            for (int failAfter = 0; failAfter <= 2; failAfter += 2) {
                Input input = new Input();
                input.add(
                        "{\"inputs\": \"request\", \"stream\": \"true\", \"parameters\":"
                                + " {\"fail_after\": "
                                + failAfter
                                + "}}");
                input.addProperty("Content-Type", "application/json");
                Output output = predictor.predict(input);
                ChunkedBytesSupplier cbs = (ChunkedBytesSupplier) output.getData();
                for (int i = 0; i < failAfter; ++i) {
                    cbs.nextChunk(5, TimeUnit.SECONDS);
                }
                // the stream ends with an error chunk instead of leaving the request open
                byte[] last = cbs.nextChunk(5, TimeUnit.SECONDS);
                Assert.assertFalse(cbs.hasNext());
                Assert.assertEquals(output.getCode(), 500);
                JsonElement json =
                        JsonUtils.GSON.fromJson(
                                new String(last, StandardCharsets.UTF_8), JsonElement.class);
                Assert.assertEquals(json.getAsJsonObject().get("code").getAsInt(), 500);
            }
        }
    }

    @Test
    public void testAsyncModeException() throws TranslateException, IOException, ModelException {
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optEngine("Python")
                        .optModelPath(Paths.get("src/test/resources/async_echo"))
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            Input input = new Input();
            input.add("exception", "engine died");
            Output output = predictor.predict(input);
            output.getData().getAsString();
            Assert.assertEquals(output.getCode(), 500);

            input = new Input();
            input.add("value_error", "bad input");
            output = predictor.predict(input);
            output.getData().getAsString();
            Assert.assertEquals(output.getCode(), 424);
        }
    }

    @Test
    public void testRestartProcess()
            throws TranslateException, IOException, ModelException, InterruptedException {
        // the echo model's initialization waits while this file exists
        Path tmp = Files.createDirectories(Paths.get("build/tmp"));
        Path barrier = tmp.resolve("restart_barrier_" + RandomUtils.nextInt());
        Files.deleteIfExists(barrier);
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/echo"))
                        .optOption("restart_barrier", barrier.toAbsolutePath().toString())
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            Assert.assertNull(model.getProperty("failed"));
            Input input2 = new Input();
            input2.add("data", "input");
            Output output;
            Files.createFile(barrier);
            try {
                Input input = new Input();
                input.add("exit", "true");
                Assert.assertThrows(EngineException.class, () -> predictor.predict(input));
                Assert.assertEquals(model.getProperty("failed"), "1");

                output = predictor.predict(input2);
                Assert.assertEquals(output.getCode(), 503);
                JsonElement json =
                        JsonUtils.GSON.fromJson(output.getData().getAsString(), JsonElement.class);
                Assert.assertEquals(json.getAsJsonObject().get("code").getAsInt(), 503);
            } finally {
                Files.deleteIfExists(barrier);
            }
            for (int i = 0; i < 10 && output.getCode() != 200; ++i) {
                Thread.sleep(1000);
                output = predictor.predict(input2);
            }
            Assert.assertEquals(output.getCode(), 200);
        }
    }

    @Test
    public void testRestartProcessThatExitsWhileIdle() throws Exception {
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/echo"))
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel()) {
            Predictor<Input, Output> predictor = model.newPredictor();
            try {
                model.setProperty("retry_threshold", "10");
                PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
                Input input = new Input();
                input.add("data", "input");
                Assert.assertEquals(predictor.predict(input).getCode(), 200);

                ProcessHandle exited = process.getProcessHandle();
                kill(exited);
                // no request reaches the dead process: the end of its output, or its exit,
                // restarts it, once
                waitFor(
                        "the restart",
                        () -> "1".equals(model.getProperty("failed")) && process.isReady());
                Assert.assertNotEquals(process.getProcessHandle().pid(), exited.pid());
                Assert.assertEquals(predictor.predict(input).getCode(), 200);
                Assert.assertEquals(model.getProperty("failed"), "1");

                // a process stopped on purpose is neither counted nor restarted
                ProcessHandle last = process.getProcessHandle();
                predictor.close();
                last.onExit().get(10, TimeUnit.SECONDS);
                Thread.sleep(2000);
                Assert.assertEquals(model.getProperty("failed"), "1");
                Assert.assertNull(process.getProcessHandle());
            } finally {
                predictor.close();
            }
        }
    }

    @Test
    public void testRequestDuringRestartDoesNotRestartAgain() throws Exception {
        Path tmp = Files.createDirectories(Paths.get("build/tmp"));
        Path barrier = tmp.resolve("start_barrier_" + RandomUtils.nextInt());
        Files.deleteIfExists(barrier);
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/echo"))
                        .optOption("env", "ECHO_START_BARRIER=" + barrier.toAbsolutePath())
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            model.setProperty("retry_threshold", "10");
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            Input input = new Input();
            input.add("data", "input");
            Files.createFile(barrier);
            try {
                kill(process.getProcessHandle());
                waitFor("the restart to begin", () -> "1".equals(model.getProperty("failed")));
                // the new process waits at the barrier before it listens, so this request reaches
                // no process, and must neither wait for nor restart the one being started
                CompletableFuture<Throwable> request =
                        CompletableFuture.supplyAsync(
                                () -> {
                                    try {
                                        process.predictStandard(input, 10, false);
                                        return null;
                                    } catch (Throwable t) {
                                        return t;
                                    }
                                });
                Throwable failure = request.get(10, TimeUnit.SECONDS);
                Assert.assertTrue(failure instanceof EngineException, String.valueOf(failure));
            } finally {
                Files.deleteIfExists(barrier);
            }
            waitFor("the restart", process::isReady);
            Assert.assertEquals(model.getProperty("failed"), "1");
            Assert.assertEquals(predictor.predict(input).getCode(), 200);
        }
    }

    @Test
    public void testExitJustAfterARestartIsCountedOnce() throws Exception {
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/echo"))
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            model.setProperty("retry_threshold", "10");
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            Field lockField = PyProcess.class.getDeclaredField("lifecycleLock");
            lockField.setAccessible(true);
            ReentrantLock lock = (ReentrantLock) lockField.get(process);
            Field futureField = PyProcess.class.getDeclaredField("restartFuture");
            futureField.setAccessible(true);

            long restartBegan = System.nanoTime();
            kill(process.getProcessHandle());
            waitFor(
                    "the restart",
                    () -> "1".equals(model.getProperty("failed")) && process.isReady());
            // the new process dies right after its model loaded, while its restart still holds
            // the lock and is not done, as when the restart thread is descheduled there
            lock.lock();
            try {
                futureField.set(process, new CompletableFuture<Void>());
                kill(process.getProcessHandle());
                // a restart monitor first checks 5 seconds after the restart began, then every
                // second
                long checked =
                        Math.max(
                                restartBegan + TimeUnit.SECONDS.toNanos(7),
                                System.nanoTime() + TimeUnit.SECONDS.toNanos(2));
                while (System.nanoTime() < checked && !process.hasProcessExitedAbruptly()) {
                    Thread.sleep(50);
                }
                // a flag would make the next request count and restart the same death again
                Assert.assertFalse(process.hasProcessExitedAbruptly());
            } finally {
                lock.unlock();
            }
            // the end of the output of the process, or its exit, counts the death once and
            // restarts it
            waitFor(
                    "the second restart",
                    () -> "2".equals(model.getProperty("failed")) && process.isReady());
            Input input = new Input();
            input.add("data", "input");
            Assert.assertEquals(predictor.predict(input).getCode(), 200);
            Assert.assertEquals(model.getProperty("failed"), "2");
        }
    }

    @Test
    public void testExitJustAfterARestartLoadedTheModelIsRestarted() throws Exception {
        Path closeOutput = closeOutputFile();
        try (ZooModel<Input, Output> model = closeOutputCriteria(closeOutput).loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            model.setProperty("retry_threshold", "10");
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            Files.createFile(closeOutput);
            kill(process.getProcessHandle());
            // the new process ends its output before it answers the model load, so its restart
            // loads the model with the end of the process already seen. The end of the output
            // counts it, and restarts the process once the restart is done
            waitFor(
                    "the restarts",
                    () -> "2".equals(model.getProperty("failed")) && process.isReady());
            Assert.assertFalse(Files.exists(closeOutput));
            Input input = new Input();
            input.add("data", "input");
            Assert.assertEquals(predictor.predict(input).getCode(), 200);
            Assert.assertEquals(model.getProperty("failed"), "2");
        } finally {
            Files.deleteIfExists(closeOutput);
        }
    }

    @Test
    public void testExitJustAfterTheFirstLoadIsRestarted() throws Exception {
        Path closeOutput = closeOutputFile();
        Files.createFile(closeOutput);
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/echo"))
                        .optOption("close_output", closeOutput.toAbsolutePath().toString())
                        .optOption("retry_threshold", "10")
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            // the first process ends its output before it answers the model load
            waitFor(
                    "the restart",
                    () -> "1".equals(model.getProperty("failed")) && process.isReady());
            Assert.assertFalse(Files.exists(closeOutput));
            Input input = new Input();
            input.add("data", "input");
            Assert.assertEquals(predictor.predict(input).getCode(), 200);
            Assert.assertEquals(model.getProperty("failed"), "1");
        } finally {
            Files.deleteIfExists(closeOutput);
        }
    }

    @Test
    public void testExitJustAfterTheLoadInAsyncModeIsRestarted() throws Exception {
        Path closeOutput = closeOutputFile();
        Files.createFile(closeOutput);
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/async_echo"))
                        .optOption("close_output", closeOutput.toAbsolutePath().toString())
                        .optOption("retry_threshold", "10")
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            // the first process ends its output before it answers the model load. The end of
            // the output restarts it, and the close of its connection by that stop is not
            // counted again
            waitFor(
                    "the restart",
                    () -> "1".equals(model.getProperty("failed")) && process.isReady());
            Assert.assertFalse(Files.exists(closeOutput));
            Assert.assertEquals(generatedText(predictor.predict(asyncEchoInput(0))), ECHOED);
            Assert.assertEquals(model.getProperty("failed"), "1");
        } finally {
            Files.deleteIfExists(closeOutput);
        }
    }

    @Test
    public void testExitWhileItsOutputStaysOpenIsRestarted() throws Exception {
        Path outputHolder = outputHolderFile();
        Path holderPid = Paths.get(outputHolder + ".pid");
        Files.createFile(outputHolder);
        ProcessHandle holder = null;
        try (ZooModel<Input, Output> model = outputHolderCriteria(outputHolder).loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            model.setProperty("retry_threshold", "10");
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            holder = ProcessHandle.of(Long.parseLong(Files.readString(holderPid).trim())).get();
            ProcessHandle python = process.getProcessHandle();
            kill(python);
            // the process the model started keeps the output of the dead process open, so only
            // the exit of the process tells that it died
            Assert.assertTrue(holder.isAlive());
            waitFor(
                    "the restart",
                    () -> {
                        ProcessHandle current = process.getProcessHandle();
                        return current != null
                                && current.pid() != python.pid()
                                && process.isReady();
                    });
            Assert.assertEquals(model.getProperty("failed"), "1");
            Input input = new Input();
            input.add("data", "input");
            Assert.assertEquals(predictor.predict(input).getCode(), 200);
            Assert.assertEquals(model.getProperty("failed"), "1");
        } finally {
            if (holder != null) {
                holder.destroyForcibly();
            }
            Files.deleteIfExists(outputHolder);
            Files.deleteIfExists(holderPid);
        }
    }

    @Test
    public void testExitCallbackRunsOutsideTheCommonPool() throws Exception {
        Path outputHolder = outputHolderFile();
        Path holderPid = Paths.get(outputHolder + ".pid");
        Files.createFile(outputHolder);
        ProcessHandle holder = null;
        try (ZooModel<Input, Output> model = outputHolderCriteria(outputHolder).loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            model.setProperty("retry_threshold", "10");
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            holder = ProcessHandle.of(Long.parseLong(Files.readString(holderPid).trim())).get();
            ProcessHandle python = process.getProcessHandle();
            Field field = PyProcess.class.getDeclaredField("lifecycleLock");
            field.setAccessible(true);
            ReentrantLock lock = (ReentrantLock) field.get(process);
            lock.lock();
            try {
                kill(python);
                // the output of the dead process stays open, so only the callback of its exit
                // runs onProcessExit. It waits for the lock here, as it does for as long as a start
                // of the same process holds it, and /ping runs on the common pool
                Thread exit = waitForThreadIn("onProcessExit");
                Assert.assertFalse(exit instanceof ForkJoinWorkerThread, exit.getName());
            } finally {
                lock.unlock();
            }
            waitFor(
                    "the restart",
                    () -> {
                        ProcessHandle current = process.getProcessHandle();
                        return current != null
                                && current.pid() != python.pid()
                                && process.isReady();
                    });
        } finally {
            if (holder != null) {
                holder.destroyForcibly();
            }
            Files.deleteIfExists(outputHolder);
            Files.deleteIfExists(holderPid);
        }
    }

    @Test
    public void testLateReaderOfADeadProcessLeavesItsRestartAlone() throws Exception {
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/echo"))
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            model.setProperty("retry_threshold", "10");
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            Field field = PyProcess.class.getDeclaredField("latch");
            field.setAccessible(true);
            CountDownLatch paused = new CountDownLatch(1);
            CountDownLatch resume = new CountDownLatch(1);
            AtomicBoolean first = new AtomicBoolean(true);
            // the latch of the start that is done. The first reader that reads it at the end of
            // the output is held there, as a reader descheduled after it checked the id of its
            // process
            CountDownLatch done =
                    new CountDownLatch(0) {

                        /** {@inheritDoc} */
                        @Override
                        public long getCount() {
                            if (first.getAndSet(false)) {
                                paused.countDown();
                                try {
                                    resume.await(60, TimeUnit.SECONDS);
                                } catch (InterruptedException e) {
                                    Thread.currentThread().interrupt();
                                }
                                // as a latch not released yet, so that the reader releases the
                                // latch it finds next
                                return 1;
                            }
                            return super.getCount();
                        }
                    };
            field.set(process, done);
            ProcessHandle python = process.getProcessHandle();
            kill(python);
            Assert.assertTrue(paused.await(10, TimeUnit.SECONDS));
            // the other reader or the exit callback restarts the process, unless the stop waits
            // for the held reader
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(2);
            while (field.get(process) == done && System.nanoTime() < deadline) {
                Thread.sleep(50);
            }
            resume.countDown();
            // a reader that released the latch of the next start would make that start wait for
            // its process to end, as one that never started, and count the failure a second time
            waitFor(
                    "the restart",
                    () -> {
                        ProcessHandle current = process.getProcessHandle();
                        return current != null
                                && current.pid() != python.pid()
                                && process.isReady();
                    });
            Assert.assertEquals(model.getProperty("failed"), "1");
            Input input = new Input();
            input.add("data", "input");
            Assert.assertEquals(predictor.predict(input).getCode(), 200);
            Assert.assertEquals(model.getProperty("failed"), "1");
        }
    }

    @Test
    public void testFailedRequestDoesNotWaitForAnotherRestart() throws Exception {
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/echo"))
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            int id = process.getRestartCount();
            Field field = PyProcess.class.getDeclaredField("lifecycleLock");
            field.setAccessible(true);
            ReentrantLock lock = (ReentrantLock) field.get(process);

            // a request interrupted while it waits for the lock gives up, and keeps the interrupt
            AtomicBoolean gaveUp = new AtomicBoolean();
            Thread waiting =
                    new Thread(
                            () ->
                                    gaveUp.set(
                                            !process.restartFailedProcess(id)
                                                    && Thread.currentThread().isInterrupted()));
            lock.lock();
            try {
                waiting.start();
                waitFor("the request to wait for the lock", lock::hasQueuedThreads);
                waiting.interrupt();
                waiting.join(10000);
            } finally {
                lock.unlock();
            }
            Assert.assertTrue(gaveUp.get());
            Assert.assertNull(model.getProperty("failed"));
            Assert.assertTrue(process.isReady());

            lock.lock();
            try {
                // a request fails on the process while another thread holds the lock
                CompletableFuture<Boolean> request =
                        CompletableFuture.supplyAsync(() -> process.restartFailedProcess(id));
                waitFor("the request to wait for the lock", lock::hasQueuedThreads);
                // which stops the process, and keeps the lock as a restart does while it loads
                process.stopPythonProcess(true);
                Assert.assertFalse(request.get(10, TimeUnit.SECONDS));
            } finally {
                lock.unlock();
            }
            Assert.assertEquals(model.getProperty("failed"), "1");
            Assert.assertNull(process.getProcessHandle());

            // a request that gets the lock after the process was stopped does not stop it again
            int next = process.getRestartCount();
            Field count = PyProcess.class.getDeclaredField("restartCount");
            count.setAccessible(true);
            CompletableFuture<Boolean> request;
            lock.lock();
            try {
                request = CompletableFuture.supplyAsync(() -> process.restartFailedProcess(next));
                waitFor("the request to wait for the lock", lock::hasQueuedThreads);
                // the process is stopped, as stopPythonProcess does under the lock, and the lock
                // is released at once, so the request gets it with its process already stopped
                ((AtomicInteger) count.get(process)).incrementAndGet();
            } finally {
                lock.unlock();
            }
            Assert.assertFalse(request.get(10, TimeUnit.SECONDS));
            Assert.assertEquals(process.getRestartCount(), next + 1);
            Assert.assertEquals(model.getProperty("failed"), "1");
        }
    }

    @Test
    public void testFailedRequestWaitsForTheLockWhileItsProcessIsCurrent() throws Exception {
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/echo"))
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            int id = process.getRestartCount();
            Field field = PyProcess.class.getDeclaredField("lifecycleLock");
            field.setAccessible(true);
            ReentrantLock lock = (ReentrantLock) field.get(process);
            CompletableFuture<Boolean> request;
            lock.lock();
            try {
                request = CompletableFuture.supplyAsync(() -> process.restartFailedProcess(id));
                waitFor("the request to wait for the lock", lock::hasQueuedThreads);
                // longer than one wait for the lock: the request keeps waiting while its process
                // has not been stopped
                Thread.sleep(500);
                Assert.assertFalse(request.isDone());
            } finally {
                lock.unlock();
            }
            Assert.assertTrue(request.get(10, TimeUnit.SECONDS));
            waitFor("the restart", process::isReady);
            Assert.assertEquals(model.getProperty("failed"), "1");
        }
    }

    @Test
    public void testProcessExitInMpiModeIsLeftToTheNextRequest()
            throws IOException, ModelException {
        try (Model model = Model.newInstance("mpi", Device.cpu(), "Python")) {
            model.load(Paths.get("src/test/resources/echo"));
            PyEnv pyEnv = new PyEnv(true);
            pyEnv.setTensorParallelDegree(1);
            PyProcess process = new PyProcess(model, pyEnv, 0);
            process.onProcessExit(process.getRestartCount());
            Assert.assertEquals(process.getRestartCount(), 0);
            Assert.assertNull(model.getProperty("failed"));
        }
    }

    @Test
    public void testRestartInMpiModeKeepsItsMonitor() throws Exception {
        try (Model model = Model.newInstance("mpi", Device.cpu(), "Python")) {
            model.load(Paths.get("src/test/resources/echo"));
            PyEnv pyEnv = new PyEnv(true);
            pyEnv.setTensorParallelDegree(1);
            PyProcess process = new PyProcess(model, pyEnv, 0);
            try {
                waitFor(
                        "earlier restart monitors to end",
                        () -> threadIn("monitorRestart") == null);
                // the end of the output of an MPI process does not restart it, so the monitor
                // flags a new process that dies before its restart is done, for the next request
                Assert.assertTrue(process.restartFailedProcess(process.getRestartCount()));
                Thread monitor = waitForThreadIn("monitorRestart");
                Assert.assertFalse(monitor instanceof ForkJoinWorkerThread, monitor.getName());
            } finally {
                process.cleanUp();
            }
        }
    }

    @Test
    public void testExitCode() throws IOException, InterruptedException {
        Process exited = new ProcessBuilder("python3", "-c", "import sys; sys.exit(3)").start();
        Assert.assertTrue(exited.waitFor(10, TimeUnit.SECONDS));
        Assert.assertEquals(PyProcess.exitCode(exited), Integer.valueOf(3));

        Process running =
                new ProcessBuilder("python3", "-c", "import time; time.sleep(60)").start();
        try {
            Assert.assertNull(PyProcess.exitCode(running));
            // an interrupted caller gets no code without waiting, and keeps the interrupt
            Thread.currentThread().interrupt();
            Assert.assertNull(PyProcess.exitCode(running));
            Assert.assertTrue(Thread.interrupted());
        } finally {
            running.destroyForcibly();
        }
        Assert.assertNull(PyProcess.exitCode(null));
    }

    @Test
    public void testRetryRestartThatFails() throws Exception {
        Path failInit = failInitFile();
        try (ZooModel<Input, Output> model = failInitCriteria(failInit).loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            model.setProperty("retry_threshold", "5");
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            Files.writeString(failInit, "once");
            kill(process.getProcessHandle());
            // the crash and the start that fails are two failures
            waitFor("the failed start", () -> "2".equals(model.getProperty("failed")));
            // an abrupt exit seen during the failed start, as the restart monitor and the output
            // of an MPI process report one, must not restart the process the next start brings up
            Field field = PyProcess.class.getDeclaredField("processExitedAbruptly");
            field.setAccessible(true);
            ((AtomicInteger) field.get(process)).set(1);
            // and the next start works
            waitFor("the retry", process::isReady);
            Assert.assertFalse(Files.exists(failInit));
            Assert.assertFalse(process.isModelUnrecoverable());
            Assert.assertFalse(process.hasProcessExitedAbruptly());
            Input input = new Input();
            input.add("data", "input");
            Assert.assertEquals(predictor.predict(input).getCode(), 200);
            Assert.assertEquals(model.getProperty("failed"), "2");
        } finally {
            Files.deleteIfExists(failInit);
        }
    }

    @Test
    public void testFailureIsCountedBeforeTheProcessIsStopped() throws Exception {
        CountDownLatch counting = new CountDownLatch(1);
        CountDownLatch release = new CountDownLatch(1);
        NDManager manager = Engine.getEngine("Python").newBaseManager(Device.cpu());
        PyModel model =
                new PyModel("count", manager) {

                    /** {@inheritDoc} */
                    @Override
                    public void setProperty(String key, String value) {
                        if ("failed".equals(key)) {
                            counting.countDown();
                            try {
                                release.await(10, TimeUnit.SECONDS);
                            } catch (InterruptedException e) {
                                Thread.currentThread().interrupt();
                            }
                        }
                        super.setProperty(key, value);
                    }
                };
        try {
            PyProcess process = new PyProcess(model, new PyEnv(false), -1);
            CompletableFuture<Void> stop =
                    CompletableFuture.runAsync(() -> process.stopPythonProcess(true));
            Assert.assertTrue(counting.await(10, TimeUnit.SECONDS));
            // restartFailedProcess returns once restartCount moves, and its caller then reads
            // the failure count, so restartCount must not move before the failure is counted
            Assert.assertEquals(process.getRestartCount(), 0);
            release.countDown();
            stop.get(10, TimeUnit.SECONDS);
            Assert.assertEquals(process.getRestartCount(), 1);
            Assert.assertEquals(model.getProperty("failed"), "1");
        } finally {
            release.countDown();
            model.close();
        }
    }

    @Test
    public void testFailuresOfWorkersOfOneModelAreAllCounted() throws Exception {
        CountDownLatch counting = new CountDownLatch(1);
        CountDownLatch release = new CountDownLatch(1);
        AtomicBoolean first = new AtomicBoolean(true);
        NDManager manager = Engine.getEngine("Python").newBaseManager(Device.cpu());
        PyModel model =
                new PyModel("count", manager) {

                    /** {@inheritDoc} */
                    @Override
                    public void setProperty(String key, String value) {
                        if ("failed".equals(key) && first.getAndSet(false)) {
                            counting.countDown();
                            try {
                                release.await(10, TimeUnit.SECONDS);
                            } catch (InterruptedException e) {
                                Thread.currentThread().interrupt();
                            }
                        }
                        super.setProperty(key, value);
                    }
                };
        try {
            PyProcess one = new PyProcess(model, new PyEnv(false), -1);
            PyProcess two = new PyProcess(model, new PyEnv(false), -1);
            CompletableFuture<Void> stop =
                    CompletableFuture.runAsync(() -> one.stopPythonProcess(true));
            Assert.assertTrue(counting.await(10, TimeUnit.SECONDS));
            // another worker of the model fails while the first failure is being counted
            Thread other = new Thread(() -> two.stopPythonProcess(true));
            other.start();
            Field field = PyProcess.class.getDeclaredField("FAILURE_COUNT_LOCK");
            field.setAccessible(true);
            Object lock = field.get(null);
            waitFor(
                    "the second failure to wait or finish",
                    () -> !other.isAlive() || isBlockedOn(other, lock));
            release.countDown();
            stop.get(10, TimeUnit.SECONDS);
            other.join(10000);
            Assert.assertFalse(other.isAlive());
            Assert.assertEquals(model.getProperty("failed"), "2");
        } finally {
            release.countDown();
            model.close();
        }
    }

    @Test
    public void testInterruptedRetryMakesTheProcessUnrecoverable() throws Exception {
        Path failInit = failInitFile();
        try (ZooModel<Input, Output> model = failInitCriteria(failInit).loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            model.setProperty("retry_threshold", "100");
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            Files.writeString(failInit, "always");
            kill(process.getProcessHandle());
            // interrupt the restart while it waits between two starts; an interrupt that lands
            // in a start fails that start instead, so try again
            waitFor(
                    "the interrupted restart",
                    () -> {
                        Thread retry = retryWait();
                        if (retry != null) {
                            retry.interrupt();
                        }
                        return process.isModelUnrecoverable();
                    });
            // and the retries stop
            int failed = model.intProperty("failed", 0);
            Thread.sleep(3000);
            Assert.assertEquals(model.intProperty("failed", 0), failed);
            Assert.assertFalse(process.isReady());
        } finally {
            Files.deleteIfExists(failInit);
        }
    }

    @Test
    public void testErrorInRetryMakesTheProcessUnrecoverable() throws Exception {
        AtomicBoolean fail = new AtomicBoolean();
        NDManager manager = Engine.getEngine("Python").newBaseManager(Device.cpu());
        PyModel model =
                new PyModel("error", manager) {

                    /** {@inheritDoc} */
                    @Override
                    public Path getModelPath() {
                        if (fail.get()) {
                            // an Error, which the start does not turn into an EngineException
                            throw new AssertionError("model path unavailable");
                        }
                        return super.getModelPath();
                    }
                };
        try {
            model.load(Paths.get("src/test/resources/echo"));
            model.setProperty("retry_threshold", "100");
            Translator<Input, Output> translator =
                    new NoopServingTranslatorFactory()
                            .newInstance(Input.class, Output.class, model, Collections.emptyMap());
            try (Predictor<Input, Output> predictor =
                    model.newPredictor(translator, Device.cpu())) {
                PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
                fail.set(true);
                kill(process.getProcessHandle());
                // the crash and the start that fails are counted, and no retry follows
                waitFor("the failed restart", process::isModelUnrecoverable);
                Assert.assertEquals(model.getProperty("failed"), "2");
                Assert.assertFalse(process.isReady());
                fail.set(false);
            }
        } finally {
            fail.set(false);
            model.close();
        }
    }

    @Test
    public void testRestartRunsOutsideTheCommonPool() throws Exception {
        Path tmp = Files.createDirectories(Paths.get("build/tmp"));
        Path barrier = tmp.resolve("start_barrier_" + RandomUtils.nextInt());
        Files.deleteIfExists(barrier);
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/echo"))
                        .optOption("env", "ECHO_START_BARRIER=" + barrier.toAbsolutePath())
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            model.setProperty("retry_threshold", "10");
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            Files.createFile(barrier);
            try {
                kill(process.getProcessHandle());
                // the restart holds its thread while the new process waits at the barrier, and
                // /ping runs on the common pool
                Thread restart = waitForThreadIn("restartPythonProcess");
                Assert.assertFalse(restart instanceof ForkJoinWorkerThread, restart.getName());
            } finally {
                Files.deleteIfExists(barrier);
            }
            waitFor("the restart", process::isReady);
        }
    }

    @Test
    public void testInitFailureOutsideTheRetriesIsUnrecoverable() throws Exception {
        Path failInit = failInitFile();
        try (ZooModel<Input, Output> model = failInitCriteria(failInit).loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            // a start outside the restart retries, as the MPI mode restart makes
            process.stopPythonProcess(false);
            Files.writeString(failInit, "always");
            Assert.assertThrows(EngineException.class, process::startPythonProcess);
            Assert.assertTrue(process.isModelUnrecoverable());
        } finally {
            Files.deleteIfExists(failInit);
        }
    }

    @Test
    public void testRestartGivesUpAfterRetryThreshold() throws Exception {
        Path failInit = failInitFile();
        try (ZooModel<Input, Output> model = failInitCriteria(failInit).loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            model.setProperty("retry_threshold", "2");
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            Files.writeString(failInit, "always");
            kill(process.getProcessHandle());
            // the crash and two failed starts exceed the threshold, where the model is failed
            waitFor("the retries to stop", process::isModelUnrecoverable);
            Assert.assertEquals(model.getProperty("failed"), "3");
            Thread.sleep(3000);
            Assert.assertEquals(model.getProperty("failed"), "3");
            Assert.assertFalse(process.isReady());
            Input input = new Input();
            input.add("data", "input");
            Assert.assertThrows(EngineException.class, () -> predictor.predict(input));
        } finally {
            Files.deleteIfExists(failInit);
        }
    }

    @Test
    public void testExitAfterEveryStartStopsAtRetryThreshold() throws Exception {
        Path tmp = Files.createDirectories(Paths.get("build/tmp"));
        Path exitAfterLoad = tmp.resolve("exit_after_load_" + RandomUtils.nextInt());
        Files.deleteIfExists(exitAfterLoad);
        // every process of the echo model exits just after its model loaded while this file
        // exists
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/echo"))
                        .optOption("exit_after_load", exitAfterLoad.toAbsolutePath().toString())
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            model.setProperty("retry_threshold", "2");
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            Input input = new Input();
            input.add("data", "input");
            // a request that is done does not keep the exits after it from counting as idle
            Assert.assertEquals(predictor.predict(input).getCode(), 200);
            Files.createFile(exitAfterLoad);
            kill(process.getProcessHandle());
            // the kill and the exit after the first restart are restarted. The exit after the
            // second restart exceeds the threshold, and is not
            waitFor("the restarts to stop", process::isModelUnrecoverable);
            Assert.assertEquals(model.getProperty("failed"), "3");
            Thread.sleep(3000);
            Assert.assertEquals(model.getProperty("failed"), "3");
            Assert.assertNull(process.getProcessHandle());
            Assert.assertThrows(EngineException.class, () -> predictor.predict(input));
        } finally {
            Files.deleteIfExists(exitAfterLoad);
        }
    }

    @Test
    public void testExitDuringARequestIsRestartedPastRetryThreshold() throws Exception {
        Path tmp = Files.createDirectories(Paths.get("build/tmp"));
        Path wait = tmp.resolve("wait_" + RandomUtils.nextInt());
        Path waiting = Paths.get(wait + ".waiting");
        Files.deleteIfExists(waiting);
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/echo"))
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            ProcessHandle first = process.getProcessHandle();
            Files.createFile(wait);
            Input waitingInput = new Input();
            waitingInput.add("wait", wait.toAbsolutePath().toString());
            CompletableFuture<Throwable> request =
                    CompletableFuture.supplyAsync(
                            () -> {
                                try {
                                    predictor.predict(waitingInput);
                                    return null;
                                } catch (Throwable t) {
                                    return t;
                                }
                            });
            try {
                waitFor("the request to wait", () -> Files.exists(waiting));
                // the stop of the process ends the request, which can then give up before the
                // stop returns, as when the stopping thread is descheduled: the kill of the
                // process waits for that, so a request must count as running from before the stop
                CountDownLatch requestDone = new CountDownLatch(1);
                request.whenComplete((r, t) -> requestDone.countDown());
                Field processField = PyProcess.class.getDeclaredField("process");
                processField.setAccessible(true);
                Process live = (Process) processField.get(process);
                processField.set(process, new KillAfter(live, requestDone));
                // an exit seen by the end of the process output, or its exit callback, before
                // the request the process runs sees it. The default threshold (0) is exceeded by
                // this failure, and the process is restarted as a crash during a request is
                process.onProcessExit(process.getRestartCount());
                Assert.assertFalse(process.isModelUnrecoverable());
            } finally {
                Files.deleteIfExists(wait);
            }
            Throwable failure = request.get(30, TimeUnit.SECONDS);
            Assert.assertTrue(failure instanceof EngineException, String.valueOf(failure));
            waitFor("the restart", process::isReady);
            Assert.assertNotEquals(process.getProcessHandle().pid(), first.pid());
            Assert.assertEquals(model.getProperty("failed"), "1");
            Input input = new Input();
            input.add("data", "input");
            Assert.assertEquals(predictor.predict(input).getCode(), 200);
            Assert.assertFalse(process.isModelUnrecoverable());
        } finally {
            Files.deleteIfExists(wait);
            Files.deleteIfExists(waiting);
        }
    }

    @Test
    public void testCloseStopsRestartRetries() throws Exception {
        Path failInit = failInitFile();
        try (ZooModel<Input, Output> model = failInitCriteria(failInit).loadModel()) {
            Predictor<Input, Output> predictor = model.newPredictor();
            try {
                model.setProperty("retry_threshold", "100");
                PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
                Files.writeString(failInit, "always");
                kill(process.getProcessHandle());
                waitFor("the retries", () -> model.intProperty("failed", 0) >= 3);
                predictor.close();
                // closing stops the retries long before they are exhausted
                int failed = model.intProperty("failed", 0);
                Assert.assertTrue(failed < 10, "failures: " + failed);
                Assert.assertFalse(process.isModelUnrecoverable());
                Thread.sleep(3000);
                Assert.assertEquals(model.intProperty("failed", 0), failed);
                Assert.assertNull(process.getProcessHandle());
            } finally {
                predictor.close();
            }
        } finally {
            Files.deleteIfExists(failInit);
        }
    }

    @Test
    public void testExitWhileIdleInAsyncModeIsRestarted() throws Exception {
        try (ZooModel<Input, Output> model = asyncEchoCriteria().loadModel()) {
            Predictor<Input, Output> predictor = model.newPredictor();
            try {
                model.setProperty("retry_threshold", "10");
                PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
                Assert.assertEquals(generatedText(predictor.predict(asyncEchoInput(0))), ECHOED);

                ProcessHandle exited = process.getProcessHandle();
                kill(exited);
                // the end of its output, its exit and the close of its connection each see the
                // death, which is counted and restarted once
                waitFor(
                        "the restart",
                        () ->
                                "1".equals(model.getProperty("failed"))
                                        && replacedAndReady(process, exited));
                Assert.assertEquals(generatedText(predictor.predict(asyncEchoInput(0))), ECHOED);
                Thread.sleep(2000);
                Assert.assertEquals(model.getProperty("failed"), "1");

                // a process stopped on purpose is neither counted nor restarted, although the
                // stop closes its connection
                ProcessHandle last = process.getProcessHandle();
                predictor.close();
                last.onExit().get(10, TimeUnit.SECONDS);
                Thread.sleep(2000);
                Assert.assertEquals(model.getProperty("failed"), "1");
                Assert.assertNull(process.getProcessHandle());
            } finally {
                predictor.close();
            }
        }
    }

    @Test
    public void testExitWhileIdleInAsyncModeStopsAtRetryThreshold() throws Exception {
        try (ZooModel<Input, Output> model = asyncEchoCriteria().loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            model.setProperty("retry_threshold", "0");
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            Assert.assertEquals(generatedText(predictor.predict(asyncEchoInput(0))), ECHOED);
            kill(process.getProcessHandle());
            // the threshold (0, the default) is exceeded by this failure, so the process is left
            // stopped, and the worker terminates on its next request
            waitFor("the model to fail", process::isModelUnrecoverable);
            Assert.assertEquals(model.getProperty("failed"), "1");
            Thread.sleep(3000);
            Assert.assertEquals(model.getProperty("failed"), "1");
            Assert.assertNull(process.getProcessHandle());
            Assert.assertThrows(EngineException.class, () -> predictor.predict(asyncEchoInput(0)));
        }
    }

    @Test
    public void testExitDuringAnAsyncRequestIsRestartedPastRetryThreshold() throws Exception {
        try (ZooModel<Input, Output> model = asyncEchoCriteria().loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            model.setProperty("retry_threshold", "0");
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            ProcessHandle first = process.getProcessHandle();
            // an async request does not run through predictStandard: it waits for its response
            Output running = predictor.predict(asyncEchoInput(60));
            kill(first);
            // the threshold (0, the default) is exceeded by this failure, and the process is
            // restarted as a crash during a request is. The request is ended
            waitFor(
                    "the restart",
                    () ->
                            "1".equals(model.getProperty("failed"))
                                    && replacedAndReady(process, first));
            Assert.assertFalse(process.isModelUnrecoverable());
            Assert.assertEquals(running.getCode(), 500);
            Assert.assertEquals(generatedText(predictor.predict(asyncEchoInput(0))), ECHOED);
            Assert.assertEquals(model.getProperty("failed"), "1");
        }
    }

    @Test
    public void testConnectionCloseInAsyncModeRestartsTheProcess() throws Exception {
        try (ZooModel<Input, Output> model = asyncEchoCriteria().loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            model.setProperty("retry_threshold", "10");
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            ProcessHandle first = process.getProcessHandle();
            Channel channel = channelOf(process);
            // the process keeps running, but can no longer be reached
            channel.close().sync();
            // its exit code is waited for a second, outside the event loop of the connection,
            // which the other connections it serves would wait for
            Thread waiting = waitForThreadIn("exitCode");
            Assert.assertFalse(channel.eventLoop().inEventLoop(waiting));
            // meanwhile a request is refused as by a stopped process: sent to the closed
            // connection, it would fail and end the worker
            Assert.assertFalse(process.isReady());
            Assert.assertEquals(predictor.predict(asyncEchoInput(0)).getCode(), 503);
            waitFor(
                    "the restart",
                    () ->
                            "1".equals(model.getProperty("failed"))
                                    && replacedAndReady(process, first));
            first.onExit().get(10, TimeUnit.SECONDS);
            Assert.assertEquals(generatedText(predictor.predict(asyncEchoInput(0))), ECHOED);
            Assert.assertEquals(model.getProperty("failed"), "1");
        }
    }

    @Test
    public void testCloseOfAReplacedConnectionInAsyncModeIsIgnored() throws Exception {
        try (ZooModel<Input, Output> model = asyncEchoCriteria().loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            model.setProperty("retry_threshold", "10");
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            ProcessHandle handle = process.getProcessHandle();
            // as the close of the connection of a process that was replaced, seen after the new
            // process connected: the connection of the current process is open
            process.restartPythonWorkerAsyncMode();
            Thread.sleep(3000);
            Assert.assertNull(model.getProperty("failed"));
            Assert.assertEquals(process.getProcessHandle(), handle);
            Assert.assertTrue(process.isReady());
        }
    }

    @Test
    public void testCloseOfOneOfSeveralConnectionsInAsyncModeRestartsTheProcess() throws Exception {
        try (ZooModel<Input, Output> model = asyncEchoCriteria().loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            model.setProperty("retry_threshold", "10");
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            ProcessHandle first = process.getProcessHandle();
            Field connectionsField = PyProcess.class.getDeclaredField("connections");
            connectionsField.setAccessible(true);
            Object connections = connectionsField.get(process);
            Field pyEnvField = PyProcess.class.getDeclaredField("pyEnv");
            pyEnvField.setAccessible(true);
            // as in MPI mode, where the process has a connection to each of its ranks: one is
            // open, and the other closed (this one never connected)
            Connection open = (Connection) ((List<?>) connections).get(0);
            Connection closed =
                    new Connection(
                            (PyEnv) pyEnvField.get(process), 900, -1, "127.0.0.1", null, null);
            connectionsField.set(process, Arrays.asList(open, closed));
            try {
                process.restartPythonWorkerAsyncMode();
            } finally {
                connectionsField.set(process, connections);
            }
            waitFor(
                    "the restart",
                    () ->
                            "1".equals(model.getProperty("failed"))
                                    && replacedAndReady(process, first));
            Assert.assertEquals(generatedText(predictor.predict(asyncEchoInput(0))), ECHOED);
            Assert.assertEquals(model.getProperty("failed"), "1");
        }
    }

    @Test
    public void testSendToAClosedConnectionInAsyncModeRestartsTheProcess() throws Exception {
        try (ZooModel<Input, Output> model = asyncEchoCriteria().loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            model.setProperty("retry_threshold", "10");
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            ProcessHandle first = process.getProcessHandle();
            Field managerField = PyProcess.class.getDeclaredField("asyncRequestManager");
            managerField.setAccessible(true);
            AsyncRequestManager manager = (AsyncRequestManager) managerField.get(process);
            // a request that found the process ready meets its connection closed, and no close
            // callback runs, as for a close seen before the process became ready
            closeUnseen(process);
            Output refused = predictor.predict(asyncEchoInput(0));
            Assert.assertEquals(refused.getCode(), 503);
            JsonElement json =
                    JsonUtils.GSON.fromJson(refused.getData().getAsString(), JsonElement.class);
            Assert.assertEquals(json.getAsJsonObject().get("code").getAsInt(), 503);
            Assert.assertTrue(manager.isIdle());
            // the request restarts the process, and its worker keeps serving
            waitFor("the restart", () -> replacedAndReady(process, first));
            Assert.assertEquals(generatedText(predictor.predict(asyncEchoInput(0))), ECHOED);
            Assert.assertEquals(model.getProperty("failed"), "1");
        }
    }

    @Test
    public void testSendToAClosedConnectionInAsyncModeRestartsPastRetryThreshold()
            throws Exception {
        try (ZooModel<Input, Output> model = asyncEchoCriteria().loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            model.setProperty("retry_threshold", "0");
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            ProcessHandle first = process.getProcessHandle();
            closeUnseen(process);
            Assert.assertEquals(predictor.predict(asyncEchoInput(0)).getCode(), 503);
            // the close callback comes second. It would leave an idle exit stopped past the
            // threshold, but a request met this failure, which restarts as a failed request does
            process.restartPythonWorkerAsyncMode();
            waitFor("the restart", () -> replacedAndReady(process, first));
            Assert.assertFalse(process.isModelUnrecoverable());
            Assert.assertEquals(generatedText(predictor.predict(asyncEchoInput(0))), ECHOED);
            Assert.assertEquals(model.getProperty("failed"), "1");
        }
    }

    @Test
    public void testSendFailureOnAnOpenConnectionInAsyncModeThrows() throws Exception {
        try (ZooModel<Input, Output> model = asyncEchoCriteria().loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            Field connectionsField = PyProcess.class.getDeclaredField("connections");
            connectionsField.setAccessible(true);
            Object connections = connectionsField.get(process);
            Field pyEnvField = PyProcess.class.getDeclaredField("pyEnv");
            pyEnvField.setAccessible(true);
            Field managerField = PyProcess.class.getDeclaredField("asyncRequestManager");
            managerField.setAccessible(true);
            AsyncRequestManager manager = (AsyncRequestManager) managerField.get(process);
            // a send that fails while the connection stays open does not mean the process
            // stopped: the request fails, as before
            Connection open =
                    new Connection(
                            (PyEnv) pyEnvField.get(process), 900, -1, "127.0.0.1", null, null) {

                        @Override
                        boolean isConnected() {
                            return true;
                        }

                        @Override
                        CompletableFuture<Output> send(Input input) {
                            throw new IllegalStateException("Failed to send data to python.");
                        }
                    };
            connectionsField.set(process, Collections.singletonList(open));
            try {
                Assert.assertThrows(
                        EngineException.class, () -> predictor.predict(asyncEchoInput(0)));
            } finally {
                connectionsField.set(process, connections);
            }
            Assert.assertTrue(manager.isIdle());
            Assert.assertEquals(generatedText(predictor.predict(asyncEchoInput(0))), ECHOED);
            Assert.assertNull(model.getProperty("failed"));
        }
    }

    @Test
    public void testExitRestartBeforeTheRestartOfAFailedSendInAsyncModeSeesTheRequest()
            throws Exception {
        try (ZooModel<Input, Output> model = asyncEchoCriteria().loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            model.setProperty("retry_threshold", "0");
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            ProcessHandle first = process.getProcessHandle();
            int id = process.getRestartCount();
            Field lockField = PyProcess.class.getDeclaredField("lifecycleLock");
            lockField.setAccessible(true);
            ReentrantLock lock = (ReentrantLock) lockField.get(process);
            closeUnseen(process);
            CompletableFuture<Output> refused;
            // the exit restart takes the lock first, while the request whose send failed waits
            // for it to restart the process. The request still runs, so the exit is restarted as
            // one during a request is, past the threshold too
            lock.lock();
            try {
                refused =
                        CompletableFuture.supplyAsync(
                                () -> {
                                    try {
                                        return predictor.predict(asyncEchoInput(0));
                                    } catch (TranslateException e) {
                                        throw new AssertionError(e);
                                    }
                                });
                waitForThreadIn("restartFailedProcess");
                process.onProcessExit(id);
            } finally {
                lock.unlock();
            }
            Assert.assertEquals(refused.get(30, TimeUnit.SECONDS).getCode(), 503);
            Assert.assertFalse(process.isModelUnrecoverable());
            waitFor("the restart", () -> replacedAndReady(process, first));
            Assert.assertEquals(generatedText(predictor.predict(asyncEchoInput(0))), ECHOED);
            Assert.assertEquals(model.getProperty("failed"), "1");
        }
    }

    @Test
    public void testFailedSendAfterAReplacementInAsyncModeLeavesNoRequestInFlight()
            throws Exception {
        try (ZooModel<Input, Output> model = asyncEchoCriteria().loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            ProcessHandle first = process.getProcessHandle();
            Field readyIdField = PyProcess.class.getDeclaredField("readyId");
            readyIdField.setAccessible(true);
            int id = readyIdField.getInt(process);
            Field connectionsField = PyProcess.class.getDeclaredField("connections");
            connectionsField.setAccessible(true);
            Object connections = connectionsField.get(process);
            Field pyEnvField = PyProcess.class.getDeclaredField("pyEnv");
            pyEnvField.setAccessible(true);
            Field managerField = PyProcess.class.getDeclaredField("asyncRequestManager");
            managerField.setAccessible(true);
            AsyncRequestManager manager = (AsyncRequestManager) managerField.get(process);
            // the request read the id of a process that a restart has stopped since, before the
            // request was added, so no stop ends the request and its own restart does nothing
            Connection closed =
                    new Connection(
                            (PyEnv) pyEnvField.get(process), 900, -1, "127.0.0.1", null, null) {

                        @Override
                        boolean isConnected() {
                            return false;
                        }

                        @Override
                        CompletableFuture<Output> send(Input input) {
                            throw new IllegalStateException("Failed to send data to python.");
                        }
                    };
            connectionsField.set(process, Collections.singletonList(closed));
            readyIdField.setInt(process, id - 1);
            try {
                Assert.assertEquals(predictor.predict(asyncEchoInput(0)).getCode(), 503);
            } finally {
                readyIdField.setInt(process, id);
                connectionsField.set(process, connections);
            }
            // a request left in flight would make every later exit look busy to the threshold
            Assert.assertTrue(manager.isIdle());
            Assert.assertEquals(process.getProcessHandle().pid(), first.pid());
            Assert.assertEquals(generatedText(predictor.predict(asyncEchoInput(0))), ECHOED);
            Assert.assertNull(model.getProperty("failed"));
        }
    }

    @Test
    public void testConnectionCloseInAsyncModeUnderLoadIsCounted() throws Exception {
        try (ZooModel<Input, Output> model = asyncEchoCriteria().loadModel()) {
            model.setProperty("retry_threshold", "10");
            Predictor<Input, Output> predictor = model.newPredictor();
            try {
                PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
                ProcessHandle first = process.getProcessHandle();
                // as the model server's worker: an exception ends it, and its cleanup stops the
                // process, uncounted
                AtomicBoolean sending = new AtomicBoolean(true);
                CompletableFuture<Throwable> worker =
                        CompletableFuture.supplyAsync(
                                () -> {
                                    try {
                                        while (sending.get()) {
                                            predictor.predict(asyncEchoInput(0));
                                        }
                                        return null;
                                    } catch (Throwable t) {
                                        predictor.close();
                                        return t;
                                    }
                                });
                Thread.sleep(500);
                // the process keeps running, but can no longer be reached, while requests are
                // being sent
                channelOf(process).close().sync();
                waitFor(
                        "the restart",
                        () ->
                                "1".equals(model.getProperty("failed"))
                                        && replacedAndReady(process, first));
                sending.set(false);
                Assert.assertNull(worker.get(30, TimeUnit.SECONDS));
                Assert.assertEquals(generatedText(predictor.predict(asyncEchoInput(0))), ECHOED);
                Assert.assertEquals(model.getProperty("failed"), "1");
            } finally {
                predictor.close();
            }
        }
    }

    @Test
    public void testDeathDuringTheLoadInAsyncModeFailsTheLoad() throws Exception {
        Path dieInInit = dieInInitFile();
        Files.createFile(dieInInit);
        try {
            // the start holds lifecycleLock while it closes the connection of the process that
            // died, on the event loop that runs the close callback of that connection
            CompletableFuture<Throwable> load =
                    CompletableFuture.supplyAsync(
                            () -> {
                                try (ZooModel<Input, Output> model =
                                        dieInInitCriteria(dieInInit).loadModel()) {
                                    // the python process starts with the predictor
                                    model.newPredictor().close();
                                    return null;
                                } catch (Throwable t) {
                                    return t;
                                }
                            });
            Throwable failure = load.get(60, TimeUnit.SECONDS);
            Assert.assertTrue(failure instanceof EngineException, String.valueOf(failure));
        } finally {
            Files.deleteIfExists(dieInInit);
        }
    }

    @Test
    public void testDeathDuringARestartInAsyncModeIsRetried() throws Exception {
        Path dieInInit = dieInInitFile();
        try (ZooModel<Input, Output> model = dieInInitCriteria(dieInInit).loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            model.setProperty("retry_threshold", "10");
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            Files.writeString(dieInInit, "once");
            kill(process.getProcessHandle());
            // the first restart dies while it loads the model, and is retried
            waitFor(
                    "the restarts",
                    () -> "2".equals(model.getProperty("failed")) && process.isReady());
            Assert.assertFalse(Files.exists(dieInInit));
            Assert.assertEquals(generatedText(predictor.predict(asyncEchoInput(0))), ECHOED);
            Assert.assertEquals(model.getProperty("failed"), "2");
        } finally {
            Files.deleteIfExists(dieInInit);
        }
    }

    @Test
    public void testExitCodeIsWaitedForWithoutTheLock() throws Exception {
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/echo"))
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            model.setProperty("retry_threshold", "10");
            PyProcess process = ((PyPredictor<Input, Output>) predictor).getProcess();
            Field lockField = PyProcess.class.getDeclaredField("lifecycleLock");
            lockField.setAccessible(true);
            ReentrantLock lock = (ReentrantLock) lockField.get(process);
            // the process still runs, so its exit code is waited for a second, during which a
            // start or a stop, such as the unload of the model, must not wait for the lock
            ProcessHandle first = process.getProcessHandle();
            int id = process.getRestartCount();
            CompletableFuture<Void> exit =
                    CompletableFuture.runAsync(() -> process.onProcessExit(id));
            waitForThreadIn("exitCode");
            Assert.assertFalse(lock.isLocked());
            exit.get(30, TimeUnit.SECONDS);
            waitFor(
                    "the restart",
                    () ->
                            "1".equals(model.getProperty("failed"))
                                    && replacedAndReady(process, first));
        }
    }

    private static Criteria<Input, Output> asyncEchoCriteria() {
        return Criteria.builder()
                .setTypes(Input.class, Output.class)
                .optModelPath(Paths.get("src/test/resources/async_echo"))
                .optEngine("Python")
                .build();
    }

    private static Path dieInInitFile() throws IOException {
        Path tmp = Files.createDirectories(Paths.get("build/tmp"));
        Path dieInInit = tmp.resolve("die_in_init_" + RandomUtils.nextInt());
        Files.deleteIfExists(dieInInit);
        return dieInInit;
    }

    private static Criteria<Input, Output> dieInInitCriteria(Path dieInInit) {
        // the async echo model's initialization kills its process while this file exists
        return Criteria.builder()
                .setTypes(Input.class, Output.class)
                .optModelPath(Paths.get("src/test/resources/async_echo"))
                .optOption("die_in_init", dieInInit.toAbsolutePath().toString())
                .optEngine("Python")
                .build();
    }

    private static Input asyncEchoInput(int sleepTime) {
        Input input = new Input();
        input.add("{\"inputs\": \"request\", \"parameters\": {\"sleep_time\": " + sleepTime + "}}");
        input.addProperty("Content-Type", "application/json");
        return input;
    }

    private static String generatedText(Output output) {
        String ret = ((ChunkedBytesSupplier) output.getData()).getAsString();
        JsonElement json = JsonUtils.GSON.fromJson(ret, JsonElement.class);
        return json.getAsJsonObject().get("generated_text").getAsString();
    }

    private static Channel channelOf(PyProcess process) throws ReflectiveOperationException {
        Field connectionsField = PyProcess.class.getDeclaredField("connections");
        connectionsField.setAccessible(true);
        Connection connection =
                ((List<?>) connectionsField.get(process))
                        .stream().map(Connection.class::cast).findFirst().orElseThrow();
        Field channelField = Connection.class.getDeclaredField("channel");
        channelField.setAccessible(true);
        return (Channel) channelField.get(connection);
    }

    /**
     * Swaps the channel of the first connection of {@code process} for a closed one, so that a send
     * meets a closed connection while no close callback runs. The process and its own channel stay
     * up until the process is stopped.
     */
    private static void closeUnseen(PyProcess process) throws Exception {
        Field connectionsField = PyProcess.class.getDeclaredField("connections");
        connectionsField.setAccessible(true);
        Connection connection =
                ((List<?>) connectionsField.get(process))
                        .stream().map(Connection.class::cast).findFirst().orElseThrow();
        EmbeddedChannel closed = new EmbeddedChannel();
        closed.close().sync();
        Field channelField = Connection.class.getDeclaredField("channel");
        channelField.setAccessible(true);
        channelField.set(connection, closed);
    }

    /** Returns whether the process of {@code process} is no longer {@code old}, and is ready. */
    private static boolean replacedAndReady(PyProcess process, ProcessHandle old) {
        ProcessHandle current = process.getProcessHandle();
        return current != null && current.pid() != old.pid() && process.isReady();
    }

    private static Path failInitFile() throws IOException {
        Path tmp = Files.createDirectories(Paths.get("build/tmp"));
        Path failInit = tmp.resolve("fail_init_" + RandomUtils.nextInt());
        Files.deleteIfExists(failInit);
        return failInit;
    }

    private static Criteria<Input, Output> failInitCriteria(Path failInit) {
        // the echo model's initialization crashes while this file exists
        return Criteria.builder()
                .setTypes(Input.class, Output.class)
                .optModelPath(Paths.get("src/test/resources/echo"))
                .optOption("fail_init", failInit.toAbsolutePath().toString())
                .optEngine("Python")
                .build();
    }

    private static Path closeOutputFile() throws IOException {
        Path tmp = Files.createDirectories(Paths.get("build/tmp"));
        Path closeOutput = tmp.resolve("close_output_" + RandomUtils.nextInt());
        Files.deleteIfExists(closeOutput);
        return closeOutput;
    }

    private static Criteria<Input, Output> closeOutputCriteria(Path closeOutput) {
        return closeOutputCriteria("echo", closeOutput);
    }

    private static Criteria<Input, Output> closeOutputCriteria(String model, Path closeOutput) {
        // the model's initialization ends the output of its process, once, while this file exists
        return Criteria.builder()
                .setTypes(Input.class, Output.class)
                .optModelPath(Paths.get("src/test/resources", model))
                .optOption("close_output", closeOutput.toAbsolutePath().toString())
                .optEngine("Python")
                .build();
    }

    private static Path outputHolderFile() throws IOException {
        Path tmp = Files.createDirectories(Paths.get("build/tmp"));
        Path outputHolder = tmp.resolve("output_holder_" + RandomUtils.nextInt());
        Files.deleteIfExists(outputHolder);
        Files.deleteIfExists(Paths.get(outputHolder + ".pid"));
        return outputHolder;
    }

    private static Criteria<Input, Output> outputHolderCriteria(Path outputHolder) {
        // the echo model's initialization starts, once, a process that shares the output of its
        // process and outlives it, while this file exists
        return Criteria.builder()
                .setTypes(Input.class, Output.class)
                .optModelPath(Paths.get("src/test/resources/echo"))
                .optOption("output_holder", outputHolder.toAbsolutePath().toString())
                .optEngine("Python")
                .build();
    }

    private static boolean isBlockedOn(Thread thread, Object lock) {
        ThreadInfo info = ManagementFactory.getThreadMXBean().getThreadInfo(thread.getId());
        return info != null
                && info.getThreadState() == Thread.State.BLOCKED
                && info.getLockInfo() != null
                && info.getLockInfo().getIdentityHashCode() == System.identityHashCode(lock);
    }

    /** Returns the thread that waits in restartPythonProcess between two starts, or null. */
    private static Thread retryWait() {
        for (Map.Entry<Thread, StackTraceElement[]> entry : Thread.getAllStackTraces().entrySet()) {
            StackTraceElement[] stack = entry.getValue();
            int i = 0;
            while (i < stack.length && Thread.class.getName().equals(stack[i].getClassName())) {
                ++i;
            }
            if (i > 0
                    && i < stack.length
                    && stack[0].getMethodName().startsWith("sleep")
                    && PyProcess.class.getName().equals(stack[i].getClassName())
                    && "restartPythonProcess".equals(stack[i].getMethodName())) {
                return entry.getKey();
            }
        }
        return null;
    }

    /** Returns a thread that runs the given method of PyProcess, or null. */
    private static Thread threadIn(String method) {
        for (Map.Entry<Thread, StackTraceElement[]> entry : Thread.getAllStackTraces().entrySet()) {
            for (StackTraceElement frame : entry.getValue()) {
                if (PyProcess.class.getName().equals(frame.getClassName())
                        && method.equals(frame.getMethodName())) {
                    return entry.getKey();
                }
            }
        }
        return null;
    }

    private static Thread waitForThreadIn(String method) throws InterruptedException {
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(60);
        while (System.nanoTime() < deadline) {
            Thread thread = threadIn(method);
            if (thread != null) {
                return thread;
            }
            Thread.sleep(50);
        }
        throw new AssertionError("No thread runs " + method);
    }

    private static void kill(ProcessHandle process) throws Exception {
        Assert.assertTrue(process.destroyForcibly());
        process.onExit().get(10, TimeUnit.SECONDS);
    }

    private static void waitFor(String what, BooleanSupplier condition)
            throws InterruptedException {
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(60);
        while (!condition.getAsBoolean()) {
            if (System.nanoTime() > deadline) {
                Assert.fail("Timed out waiting for " + what);
            }
            Thread.sleep(50);
        }
    }

    @Test
    public void testEngineMetricsOffByDefault() throws IOException, ModelException {
        skipIfEngineMetricsSwitchIsSet();
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/echo"))
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            Assert.assertTrue(engineMetricsSockets(model).isEmpty());
            Assert.assertNotNull(predictor);
        }
    }

    @Test
    public void testEngineMetricsSocketLifecycle()
            throws IOException, ModelException, InterruptedException {
        skipIfEngineMetricsExporterIsMissing();
        System.setProperty(ENGINE_METRICS_SWITCH, "true");
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/echo"))
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel()) {
            Path socket;
            try (Predictor<Input, Output> predictor = model.newPredictor()) {
                Assert.assertNotNull(predictor);
                String label = EngineMetricsSources.deviceLabel(model.getNDManager().getDevice());
                Map<String, String> sockets = engineMetricsSockets(model);
                Assert.assertEquals(sockets.keySet().toArray(), new String[] {label});
                socket = Paths.get(sockets.get(label));
                Assert.assertTrue(
                        socket.startsWith(Paths.get(System.getProperty("java.io.tmpdir"))));
                Assert.assertTrue(socket.getFileName().toString().endsWith(".metrics"));
                // a socket, not a regular file
                Assert.assertTrue(
                        Files.readAttributes(socket, BasicFileAttributes.class).isOther());
                Assert.assertEquals(
                        Files.getPosixFilePermissions(socket),
                        PosixFilePermissions.fromString("rw-------"));
            }
            Assert.assertTrue(engineMetricsSockets(model).isEmpty());
            Assert.assertFalse(Files.exists(socket));
        }
    }

    @Test
    public void testEngineMetricsSocketSurvivesRestart()
            throws IOException, ModelException, InterruptedException {
        skipIfEngineMetricsExporterIsMissing();
        System.setProperty(ENGINE_METRICS_SWITCH, "true");
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/echo"))
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel();
                Predictor<Input, Output> predictor = model.newPredictor()) {
            Map<String, String> before = engineMetricsSockets(model);
            Assert.assertEquals(before.size(), 1);
            Path socket = Paths.get(before.values().iterator().next());
            Assert.assertTrue(Files.exists(socket));

            Input input = new Input();
            input.add("exit", "true");
            Assert.assertThrows(EngineException.class, () -> predictor.predict(input));
            // the worker restarts with the same identity
            Assert.assertEquals(engineMetricsSockets(model), before);

            Input input2 = new Input();
            input2.add("data", "input");
            Output output = null;
            for (int i = 0; i < 10 && (output == null || output.getCode() != 200); ++i) {
                Thread.sleep(1000);
                try {
                    output = predictor.predict(input2);
                } catch (TranslateException ignore) {
                    // ignore
                }
            }
            Assert.assertNotNull(output);
            Assert.assertEquals(output.getCode(), 200);
            Assert.assertEquals(engineMetricsSockets(model), before);
            Assert.assertTrue(Files.exists(socket));
        }
    }

    @Test
    public void testEngineMetricsSocketsOfSeveralWorkers()
            throws IOException, ModelException, InterruptedException {
        skipIfEngineMetricsExporterIsMissing();
        System.setProperty(ENGINE_METRICS_SWITCH, "true");
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/echo"))
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel()) {
            String device = EngineMetricsSources.deviceLabel(model.getNDManager().getDevice());
            String[] both = {device, device + "-1"};
            Predictor<Input, Output> p1 = model.newPredictor();
            try (Predictor<Input, Output> p2 = model.newPredictor()) {
                Assert.assertNotNull(p2);
                // the workers of one device are told apart by a number
                Map<String, String> sockets = engineMetricsSockets(model);
                Assert.assertEquals(sockets.keySet().toArray(), both);
                Path first = Paths.get(sockets.get(device));
                Path second = Paths.get(sockets.get(device + "-1"));
                Assert.assertNotEquals(first, second);
                Assert.assertTrue(Files.exists(first));
                Assert.assertTrue(Files.exists(second));

                // the first worker goes away, the second one keeps its label
                p1.close();
                sockets = engineMetricsSockets(model);
                Assert.assertEquals(sockets.keySet().toArray(), new String[] {device + "-1"});
                Assert.assertEquals(Paths.get(sockets.get(device + "-1")), second);
                Assert.assertFalse(Files.exists(first));
                Assert.assertTrue(Files.exists(second));

                // a new worker takes the free label
                try (Predictor<Input, Output> p3 = model.newPredictor()) {
                    Assert.assertNotNull(p3);
                    sockets = engineMetricsSockets(model);
                    Assert.assertEquals(sockets.keySet().toArray(), both);
                    Assert.assertEquals(Paths.get(sockets.get(device + "-1")), second);
                    Assert.assertTrue(Files.exists(Paths.get(sockets.get(device))));
                }
                Assert.assertEquals(
                        engineMetricsSockets(model).keySet().toArray(),
                        new String[] {device + "-1"});
            } finally {
                // does nothing if the predictor is closed already
                p1.close();
            }
            Assert.assertTrue(engineMetricsSockets(model).isEmpty());
        }
    }

    @Test
    public void testEngineMetricsSocketNotPublishedWhenStartFails()
            throws IOException, ModelException {
        skipIfEngineMetricsSwitchIsSet();
        System.setProperty(ENGINE_METRICS_SWITCH, "true");
        Criteria<Input, Output> criteria =
                Criteria.builder()
                        .setTypes(Input.class, Output.class)
                        .optModelPath(Paths.get("src/test/resources/oom"))
                        .optEngine("Python")
                        .build();
        try (ZooModel<Input, Output> model = criteria.loadModel()) {
            Assert.assertThrows(EngineException.class, model::newPredictor);
            Assert.assertTrue(engineMetricsSockets(model).isEmpty());

            // the failed worker did not keep the label of its device
            String label = EngineMetricsSources.deviceLabel(model.getNDManager().getDevice());
            Assert.assertEquals(EngineMetricsSources.publish(model, "/tmp/probe.metrics"), label);
            EngineMetricsSources.withdraw(model, label);
        }
    }

    private static Map<String, String> engineMetricsSockets(Model model) {
        Map<String, String> sockets = new TreeMap<>();
        for (Map.Entry<String, String> entry : model.getProperties().entrySet()) {
            String key = entry.getKey();
            if (key.startsWith(ENGINE_METRICS_PREFIX)) {
                sockets.put(key.substring(ENGINE_METRICS_PREFIX.length()), entry.getValue());
            }
        }
        return sockets;
    }

    private static void skipIfEngineMetricsSwitchIsSet() {
        if (System.getenv(ENGINE_METRICS_SWITCH) != null) {
            throw new SkipException(ENGINE_METRICS_SWITCH + " is set in the environment.");
        }
    }

    private static void skipIfEngineMetricsExporterIsMissing()
            throws IOException, InterruptedException {
        skipIfEngineMetricsSwitchIsSet();
        if (!Epoll.isAvailable() && !KQueue.isAvailable()) {
            throw new SkipException("Unix sockets are not available.");
        }
        // PyEnv.init() extracts the python files of the engine
        Engine.getEngine("Python");
        Path exporter = Paths.get(PyEnv.getEngineCacheDir(), "djl_python", "engine_metrics.py");
        if (Files.notExists(exporter)) {
            throw new SkipException(
                    "The python engine in this build has no engine metrics exporter.");
        }
        Process process =
                new ProcessBuilder(
                                new PyEnv(false).getPythonExecutable(),
                                "-c",
                                "import prometheus_client")
                        .redirectErrorStream(true)
                        .start();
        try (InputStream is = process.getInputStream()) {
            Utils.toString(is);
        }
        if (!process.waitFor(60, TimeUnit.SECONDS) || process.exitValue() != 0) {
            throw new SkipException("prometheus_client is not installed.");
        }
    }

    /** A process whose forced kill waits for a latch, up to 30 seconds. */
    private static final class KillAfter extends Process {

        private final Process process;
        private final CountDownLatch latch;

        KillAfter(Process process, CountDownLatch latch) {
            this.process = process;
            this.latch = latch;
        }

        @Override
        public Process destroyForcibly() {
            try {
                latch.await(30, TimeUnit.SECONDS);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
            return process.destroyForcibly();
        }

        @Override
        public void destroy() {
            process.destroy();
        }

        @Override
        public OutputStream getOutputStream() {
            return process.getOutputStream();
        }

        @Override
        public InputStream getInputStream() {
            return process.getInputStream();
        }

        @Override
        public InputStream getErrorStream() {
            return process.getErrorStream();
        }

        @Override
        public int waitFor() throws InterruptedException {
            return process.waitFor();
        }

        @Override
        public boolean waitFor(long timeout, TimeUnit unit) throws InterruptedException {
            return process.waitFor(timeout, unit);
        }

        @Override
        public int exitValue() {
            return process.exitValue();
        }

        @Override
        public boolean isAlive() {
            return process.isAlive();
        }

        @Override
        public long pid() {
            return process.pid();
        }

        @Override
        public ProcessHandle toHandle() {
            return process.toHandle();
        }
    }
}
