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
package ai.djl.serving.http;

import ai.djl.serving.ConfigManagerTest;
import ai.djl.serving.util.ConfigManager;

import io.netty.buffer.ByteBuf;
import io.netty.buffer.Unpooled;
import io.netty.channel.embedded.EmbeddedChannel;
import io.netty.handler.codec.http.DefaultFullHttpRequest;
import io.netty.handler.codec.http.FullHttpRequest;
import io.netty.handler.codec.http.FullHttpResponse;
import io.netty.handler.codec.http.HttpHeaderNames;
import io.netty.handler.codec.http.HttpMethod;
import io.netty.handler.codec.http.HttpResponseStatus;
import io.netty.handler.codec.http.HttpVersion;
import io.netty.util.ReferenceCountUtil;

import org.apache.commons.cli.ParseException;
import org.testng.Assert;
import org.testng.annotations.BeforeMethod;
import org.testng.annotations.Test;

import java.nio.charset.StandardCharsets;

public class ManagementOriginHandlerTest {

    private static final String HOST = "localhost:8080";
    private static final String FOREIGN_ORIGIN = "http://evil.example.com";
    private static final String SAME_ORIGIN = "http://localhost:8080";

    @BeforeMethod
    public void setUp() throws ParseException {
        ConfigManager.init(ConfigManagerTest.parseArguments(new String[0]));
    }

    @Test
    public void testCrossOriginRegisterModelBlocked() {
        FullHttpRequest req = request(HttpMethod.POST, "/models?url=https://evil.example.com/m");
        req.headers().set(HttpHeaderNames.ORIGIN, FOREIGN_ORIGIN);
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testSecFetchSiteCrossSiteBlocked() {
        FullHttpRequest req = request(HttpMethod.POST, "/models?url=https://evil.example.com/m");
        req.headers().set("Sec-Fetch-Site", "cross-site");
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testCrossOriginRegisterWorkflowBlocked() {
        FullHttpRequest req = request(HttpMethod.POST, "/workflows?url=https://evil.example.com/w");
        req.headers().set(HttpHeaderNames.ORIGIN, FOREIGN_ORIGIN);
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testCrossOriginDeleteModelBlocked() {
        FullHttpRequest req = request(HttpMethod.DELETE, "/models/mymodel");
        req.headers().set(HttpHeaderNames.ORIGIN, FOREIGN_ORIGIN);
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testCrossOriginScaleModelBlocked() {
        FullHttpRequest req = request(HttpMethod.PUT, "/models/mymodel?min_worker=1");
        req.headers().set(HttpHeaderNames.ORIGIN, FOREIGN_ORIGIN);
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testCrossOriginRegisterAdapterBlocked() {
        FullHttpRequest req = request(HttpMethod.POST, "/models/mymodel/adapters?name=a&src=s");
        req.headers().set(HttpHeaderNames.ORIGIN, FOREIGN_ORIGIN);
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testOriginNullBlocked() {
        FullHttpRequest req = request(HttpMethod.POST, "/models?url=https://evil.example.com/m");
        req.headers().set(HttpHeaderNames.ORIGIN, "null");
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testServerToServerJsonBodyAllowed() {
        // SageMaker multi-model endpoint registration: JSON body, no browser headers.
        FullHttpRequest req =
                jsonRequest(
                        HttpMethod.POST,
                        "/models",
                        "{\"model_name\":\"m\",\"url\":\"s3://bucket/model\"}");
        assertAllowed(req);
    }

    @Test
    public void testServerToServerQueryStringAllowed() {
        // curl / SDK style, no Origin and no Sec-Fetch-Site header.
        FullHttpRequest req = request(HttpMethod.POST, "/models?url=s3://bucket/model");
        assertAllowed(req);
    }

    @Test
    public void testSameOriginRegisterModelAllowed() {
        FullHttpRequest req = request(HttpMethod.POST, "/models?url=s3://bucket/model");
        req.headers().set(HttpHeaderNames.ORIGIN, SAME_ORIGIN);
        req.headers().set("Sec-Fetch-Site", "same-origin");
        assertAllowed(req);
    }

    @Test
    public void testGetModelsCrossOriginAllowed() {
        FullHttpRequest req = request(HttpMethod.GET, "/models");
        req.headers().set(HttpHeaderNames.ORIGIN, FOREIGN_ORIGIN);
        assertAllowed(req);
    }

    @Test
    public void testInferenceCrossOriginAllowed() {
        FullHttpRequest invocations = request(HttpMethod.POST, "/invocations");
        invocations.headers().set(HttpHeaderNames.ORIGIN, FOREIGN_ORIGIN);
        assertAllowed(invocations);

        FullHttpRequest predictions = request(HttpMethod.POST, "/predictions/mymodel");
        predictions.headers().set(HttpHeaderNames.ORIGIN, FOREIGN_ORIGIN);
        assertAllowed(predictions);

        FullHttpRequest invoke = request(HttpMethod.POST, "/models/mymodel/invoke");
        invoke.headers().set(HttpHeaderNames.ORIGIN, FOREIGN_ORIGIN);
        assertAllowed(invoke);
    }

    @Test
    public void testAllowlistedOriginAllowed() throws ReflectiveOperationException {
        ConfigManagerTest.setConfiguration(
                ConfigManager.getInstance(),
                "management_allowed_origins",
                "https://console.internal.example.com,https://ops.example.com");
        FullHttpRequest req = request(HttpMethod.POST, "/models?url=s3://bucket/model");
        req.headers().set(HttpHeaderNames.ORIGIN, "https://console.internal.example.com");
        assertAllowed(req);
    }

    @Test
    public void testRequireCustomHeaderMissingBlocked() throws ReflectiveOperationException {
        ConfigManagerTest.setConfiguration(
                ConfigManager.getInstance(), "management_require_custom_header", "true");
        // No Origin, so the default check passes; the custom header check must still reject.
        FullHttpRequest req = request(HttpMethod.POST, "/models?url=s3://bucket/model");
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testRequireCustomHeaderPresentAllowed() throws ReflectiveOperationException {
        ConfigManagerTest.setConfiguration(
                ConfigManager.getInstance(), "management_require_custom_header", "true");
        FullHttpRequest req = request(HttpMethod.POST, "/models?url=s3://bucket/model");
        req.headers().set("X-DJL-Management", "1");
        assertAllowed(req);
    }

    @Test
    public void testRequireJsonContentTypeRejectsOther() throws ReflectiveOperationException {
        ConfigManagerTest.setConfiguration(
                ConfigManager.getInstance(), "management_require_json_content_type", "true");
        FullHttpRequest req = request(HttpMethod.POST, "/models?url=s3://bucket/model");
        req.headers().set(HttpHeaderNames.CONTENT_TYPE, "text/plain");
        assertBlocked(req, HttpResponseStatus.UNSUPPORTED_MEDIA_TYPE.code());
    }

    @Test
    public void testRequireJsonContentTypeAllowsJson() throws ReflectiveOperationException {
        ConfigManagerTest.setConfiguration(
                ConfigManager.getInstance(), "management_require_json_content_type", "true");
        FullHttpRequest req =
                jsonRequest(
                        HttpMethod.POST,
                        "/models",
                        "{\"model_name\":\"m\",\"url\":\"s3://bucket/model\"}");
        assertAllowed(req);
    }

    @Test
    public void testCheckDisabledAllowsCrossOrigin() throws ReflectiveOperationException {
        ConfigManagerTest.setConfiguration(
                ConfigManager.getInstance(), "management_origin_check", "false");
        FullHttpRequest req = request(HttpMethod.POST, "/models?url=https://evil.example.com/m");
        req.headers().set(HttpHeaderNames.ORIGIN, FOREIGN_ORIGIN);
        assertAllowed(req);
    }

    @Test
    public void testReboundHostBlocked() {
        // Same-origin (Origin matches Host) but the host name is attacker controlled: the origin
        // check passes and the host check must catch it.
        FullHttpRequest req = requestWithHost(HttpMethod.POST, "/models", "attacker.example:8080");
        req.headers().set(HttpHeaderNames.ORIGIN, "http://attacker.example:8080");
        req.headers().set("Sec-Fetch-Site", "same-origin");
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testLoopbackAndIpHostsAllowed() {
        for (String host :
                new String[] {"localhost:8080", "127.0.0.1:8080", "10.1.2.3:8080", "[::1]:8080"}) {
            FullHttpRequest req =
                    requestWithHost(HttpMethod.POST, "/models?url=s3://bucket/model", host);
            // Keep a Sec-Fetch-Site variant so the matcher is exercised on a browser-marked
            // request too; with the gate removed the check runs regardless of the marker.
            req.headers().set("Sec-Fetch-Site", "same-origin");
            assertAllowed(req);
        }
    }

    @Test
    public void testAllowlistedHostAllowed() throws ReflectiveOperationException {
        ConfigManagerTest.setConfiguration(
                ConfigManager.getInstance(), "management_allowed_hosts", "myhost.internal");
        FullHttpRequest req =
                requestWithHost(
                        HttpMethod.POST, "/models?url=s3://bucket/model", "myhost.internal:8080");
        // Keep a Sec-Fetch-Site variant so the allow-list entry is exercised on a browser-marked
        // request too.
        req.headers().set("Sec-Fetch-Site", "same-origin");
        assertAllowed(req);
    }

    @Test
    public void testHostCheckDisabledAllowsForeignHost() throws ReflectiveOperationException {
        ConfigManagerTest.setConfiguration(
                ConfigManager.getInstance(), "management_host_check", "false");
        FullHttpRequest req =
                requestWithHost(
                        HttpMethod.POST, "/models?url=s3://bucket/model", "attacker.example:8080");
        // Carry a Sec-Fetch-Site marker as a browser-marked variant; with the flag off a foreign
        // host is allowed, which pins that the flag is honored.
        req.headers().set("Sec-Fetch-Site", "same-origin");
        assertAllowed(req);
    }

    @Test
    public void testForeignHostWithBrowserMarkerBlocked() {
        // A browser request (carries a Sec-Fetch marker) with an attacker-controlled host must be
        // rejected by the host check.
        FullHttpRequest req =
                requestWithHost(
                        HttpMethod.POST, "/models?url=s3://bucket/model", "attacker.example:8080");
        req.headers().set("Sec-Fetch-Site", "same-origin");
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testForeignHostSecFetchModeMarkerBlocked() {
        // Any Sec-Fetch-* header, not only Sec-Fetch-Site, marks a browser context.
        FullHttpRequest req = requestWithHost(HttpMethod.GET, "/models", "attacker.example:8080");
        req.headers().set("Sec-Fetch-Mode", "cors");
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testDnsNamedServerToServerBlockedByDefault() {
        // A server-to-server caller reaching the server by a DNS name that is not allowlisted sends
        // no browser headers, yet must be rejected by default: the same no-header same-origin shape
        // is exactly what a rebound page produces, so it can no longer be waved through.
        FullHttpRequest req =
                requestWithHost(
                        HttpMethod.POST, "/models?url=s3://bucket/model", "djl-serving:8080");
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testDnsNamedServerToServerAllowedWhenAllowlisted()
            throws ReflectiveOperationException {
        // The deployment opts the DNS name in through management_allowed_hosts.
        ConfigManagerTest.setConfiguration(
                ConfigManager.getInstance(), "management_allowed_hosts", "djl-serving");
        FullHttpRequest req =
                requestWithHost(
                        HttpMethod.POST, "/models?url=s3://bucket/model", "djl-serving:8080");
        assertAllowed(req);
    }

    @Test
    public void testDnsNamedServerToServerAllowedWhenCheckDisabled()
            throws ReflectiveOperationException {
        ConfigManagerTest.setConfiguration(
                ConfigManager.getInstance(), "management_host_check", "false");
        FullHttpRequest req = requestWithHost(HttpMethod.GET, "/models", "djl-serving:8080");
        assertAllowed(req);
    }

    @Test
    public void testMetricsScrapeDnsHostBlockedByDefault() {
        // A monitoring scrape of GET /metrics by a DNS name is rejected by default; the deployment
        // must allowlist the name or disable the check. GET /metrics is a management route only
        // when the engine metrics endpoint is enabled, so enable it for this case.
        System.setProperty("SERVING_ENGINE_METRICS", "true");
        try {
            FullHttpRequest req = requestWithHost(HttpMethod.GET, "/metrics", "djl-serving:8080");
            assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
        } finally {
            System.clearProperty("SERVING_ENGINE_METRICS");
        }
    }

    @Test
    public void testReboundGetModelsNoBrowserHeadersBlocked() {
        // The case that previously slipped through: a plain-http page whose host name re-resolves
        // to the server drives a same-origin no-cors GET that carries no Origin and no Sec-Fetch-*
        // header. With no browser marker to key on, the host check must still reject it.
        FullHttpRequest req = requestWithHost(HttpMethod.GET, "/models", "attacker.example:8080");
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testReboundLoggingGetNoBrowserHeadersBlocked() {
        // Same shape against a GET route that changes state: no Origin, no Sec-Fetch-*.
        FullHttpRequest req =
                requestWithHost(
                        HttpMethod.GET, "/server/logging?level=off", "attacker.example:8080");
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testForeignHostNoBrowserHeadersPostBlocked() {
        // POST to a non-allowlisted host name with no browser headers is rejected.
        FullHttpRequest req =
                requestWithHost(
                        HttpMethod.POST, "/models?url=s3://bucket/model", "attacker.example:8080");
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testLoopbackAndIpHostsNoBrowserHeadersAllowed() {
        // Loopback names and IP literals are accepted even with no browser headers, so the matcher
        // is exercised on the accepting path too.
        for (String host :
                new String[] {"localhost:8080", "127.0.0.1:8080", "10.1.2.3:8080", "[::1]:8080"}) {
            FullHttpRequest req =
                    requestWithHost(HttpMethod.POST, "/models?url=s3://bucket/model", host);
            assertAllowed(req);
        }
    }

    @Test
    public void testMissingHostBlocked() {
        // A missing Host header is rejected: HTTP/1.1 requires one and a well-behaved caller sends
        // it.
        FullHttpRequest req =
                new DefaultFullHttpRequest(
                        HttpVersion.HTTP_1_1, HttpMethod.POST, "/models?url=s3://bucket/model");
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testInferenceForeignHostNotBlocked() {
        FullHttpRequest invocations =
                requestWithHost(HttpMethod.POST, "/invocations", "attacker.example:8080");
        assertAllowed(invocations);

        FullHttpRequest predictions =
                requestWithHost(HttpMethod.POST, "/predictions/mymodel", "attacker.example:8080");
        assertAllowed(predictions);
    }

    @Test
    public void testMmeRegisterModelWithIpHostAllowed() {
        // SageMaker in-container caller: JSON body, no browser headers, loopback IP Host.
        ByteBuf content =
                Unpooled.copiedBuffer(
                        "{\"model_name\":\"m\",\"url\":\"s3://bucket/model\"}",
                        StandardCharsets.UTF_8);
        FullHttpRequest req =
                new DefaultFullHttpRequest(
                        HttpVersion.HTTP_1_1, HttpMethod.POST, "/models", content);
        req.headers().set(HttpHeaderNames.HOST, "127.0.0.1:8080");
        req.headers().set(HttpHeaderNames.CONTENT_TYPE, "application/json");
        req.headers().set(HttpHeaderNames.CONTENT_LENGTH, content.readableBytes());
        assertAllowed(req);
    }

    @Test
    public void testGetModelsForeignHostBlocked() {
        // A read is allowed by the origin check but still subject to the host check.
        FullHttpRequest req = requestWithHost(HttpMethod.GET, "/models", "attacker.example:8080");
        req.headers().set(HttpHeaderNames.ORIGIN, FOREIGN_ORIGIN);
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testConsoleWriteCrossOriginBlocked() {
        FullHttpRequest req = request(HttpMethod.POST, "/console/api/config");
        req.headers().set(HttpHeaderNames.ORIGIN, FOREIGN_ORIGIN);
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testConsoleWriteSameOriginAllowed() {
        FullHttpRequest req = request(HttpMethod.POST, "/console/api/config");
        req.headers().set(HttpHeaderNames.ORIGIN, SAME_ORIGIN);
        req.headers().set("Sec-Fetch-Site", "same-origin");
        assertAllowed(req);
    }

    @Test
    public void testConsoleRestartGetCrossOriginBlocked() {
        // restart changes state on GET, so the origin check must apply to it.
        FullHttpRequest req = request(HttpMethod.GET, "/console/api/restart");
        req.headers().set(HttpHeaderNames.ORIGIN, FOREIGN_ORIGIN);
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testConsoleRestartPostSameOriginForwarded() {
        // restart now requires POST; a same-origin POST clears both checks and is forwarded to the
        // downstream console handler.
        FullHttpRequest req = request(HttpMethod.POST, "/console/api/restart");
        req.headers().set(HttpHeaderNames.ORIGIN, SAME_ORIGIN);
        req.headers().set("Sec-Fetch-Site", "same-origin");
        assertAllowed(req);
    }

    @Test
    public void testStaticFileForeignHostAndOriginAllowed() {
        // A non-protected route (static console assets) is never inspected.
        FullHttpRequest req = requestWithHost(HttpMethod.GET, "/index.html", "attacker.example");
        req.headers().set(HttpHeaderNames.ORIGIN, FOREIGN_ORIGIN);
        assertAllowed(req);
    }

    @Test
    public void testLoggingGetCrossOriginBlocked() {
        // logging reconfigures on GET, so a cross-origin GET must be rejected.
        FullHttpRequest req = request(HttpMethod.GET, "/server/logging?level=debug");
        req.headers().set(HttpHeaderNames.ORIGIN, FOREIGN_ORIGIN);
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testLoggingGetNoOriginForwardedToDownstream() {
        // A no-header GET is not blocked by the origin handler: a server-to-server caller sends no
        // Origin, so the request is forwarded. The downstream logging handler now requires POST and
        // answers such a GET with 405; that end-to-end rejection is covered by ModelServerTest.
        FullHttpRequest req = request(HttpMethod.GET, "/server/logging?level=debug");
        assertAllowed(req);
    }

    @Test
    public void testLoggingPostNoOriginForwarded() {
        // The new primary path: a POST with no Origin and a loopback Host clears both checks and is
        // forwarded to the downstream logging handler.
        FullHttpRequest req = request(HttpMethod.POST, "/server/logging?level=debug");
        assertAllowed(req);
    }

    @Test
    public void testLoggingHeadCrossOriginBlocked() {
        // The logging handler does not restrict the method, so a read method other than GET still
        // reconfigures logging and must clear the origin check.
        FullHttpRequest req = request(HttpMethod.HEAD, "/server/logging?level=debug");
        req.headers().set(HttpHeaderNames.ORIGIN, FOREIGN_ORIGIN);
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testLoggingTrailingSegmentCrossOriginBlocked() {
        // A trailing path segment still routes to the logging handler downstream.
        FullHttpRequest req = request(HttpMethod.GET, "/server/logging/extra?level=debug");
        req.headers().set(HttpHeaderNames.ORIGIN, FOREIGN_ORIGIN);
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testLoggingPercentEncodedCrossOriginBlocked() {
        // The downstream handler matches the decoded path, so a percent-encoded path must too.
        FullHttpRequest req = request(HttpMethod.GET, "/server/%6cogging?level=debug");
        req.headers().set(HttpHeaderNames.ORIGIN, FOREIGN_ORIGIN);
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testRestartTrailingSegmentCrossOriginBlocked() {
        FullHttpRequest req = request(HttpMethod.GET, "/console/api/restart/extra");
        req.headers().set(HttpHeaderNames.ORIGIN, FOREIGN_ORIGIN);
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testAllowlistedOriginCrossSiteAllowed() throws ReflectiveOperationException {
        // An explicitly trusted origin stays allowed even when the browser labels the request
        // cross-site; the trusted Origin is consulted before the Sec-Fetch-Site rejection.
        ConfigManagerTest.setConfiguration(
                ConfigManager.getInstance(),
                "management_allowed_origins",
                "https://console.internal.example.com");
        FullHttpRequest req = request(HttpMethod.POST, "/models?url=s3://bucket/model");
        req.headers().set(HttpHeaderNames.ORIGIN, "https://console.internal.example.com");
        req.headers().set("Sec-Fetch-Site", "cross-site");
        assertAllowed(req);
    }

    @Test
    public void testUntrustedOriginCrossSiteStillBlocked() {
        // Without a trusted Origin, a cross-site request is still rejected with both headers set.
        FullHttpRequest req = request(HttpMethod.POST, "/models?url=https://evil.example.com/m");
        req.headers().set(HttpHeaderNames.ORIGIN, FOREIGN_ORIGIN);
        req.headers().set("Sec-Fetch-Site", "cross-site");
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testInferenceInvokePreflightForeignHostAllowed() {
        // On a BOTH connector the inference handler serves /models/{m}/invoke for every method,
        // including the OPTIONS preflight, so the management host check must not apply to it.
        FullHttpRequest req =
                requestWithHost(
                        HttpMethod.OPTIONS, "/models/mymodel/invoke", "attacker.example:8080");
        assertAllowed(req);
    }

    @Test
    public void testInferenceInvokePreflightCrossOriginAllowed() {
        FullHttpRequest req = request(HttpMethod.OPTIONS, "/models/mymodel/invoke");
        req.headers().set(HttpHeaderNames.ORIGIN, FOREIGN_ORIGIN);
        assertAllowed(req);
    }

    @Test
    public void testInferenceInvokeGetForeignHostAllowed() {
        FullHttpRequest req =
                requestWithHost(HttpMethod.GET, "/models/mymodel/invoke", "attacker.example:8080");
        assertAllowed(req);
    }

    @Test
    public void testManagementConnectorInvokePathForeignHostBlocked() {
        // A dedicated MANAGEMENT connector installs no inference handler, so an inference-looking
        // path still reaches a management operation (version deletion). A browser-marked request
        // with a foreign host must be host-checked.
        FullHttpRequest req =
                requestWithHost(
                        HttpMethod.DELETE, "/models/mymodel/1/invoke", "attacker.example:8080");
        req.headers().set("Sec-Fetch-Site", "same-origin");
        assertBlocked(
                req,
                HttpResponseStatus.FORBIDDEN.code(),
                new ManagementOriginHandler(false, false));
    }

    @Test
    public void testManagementConnectorInvokePathCrossOriginBlocked() {
        FullHttpRequest req =
                requestWithHost(HttpMethod.DELETE, "/models/mymodel/1/invoke", "localhost:8080");
        req.headers().set(HttpHeaderNames.ORIGIN, FOREIGN_ORIGIN);
        assertBlocked(
                req,
                HttpResponseStatus.FORBIDDEN.code(),
                new ManagementOriginHandler(false, false));
    }

    @Test
    public void testBothConnectorInvokePathStillExempt() {
        // On a BOTH connector the inference handler serves the invoke path, so it stays exempt.
        FullHttpRequest req =
                requestWithHost(
                        HttpMethod.DELETE, "/models/mymodel/1/invoke", "attacker.example:8080");
        assertAllowed(req, new ManagementOriginHandler(false, true));
    }

    @Test
    public void testMalformedPathRejected() {
        // Decoding a malformed percent-encoded path must return 400 and release the request rather
        // than letting the exception escape the handler and drop the connection.
        FullHttpRequest req = requestWithHost(HttpMethod.GET, "/models/%zz", "localhost:8080");
        assertBlocked(req, HttpResponseStatus.BAD_REQUEST.code());
    }

    @Test
    public void testPluginRouteMalformedPathRejected() {
        // A malformed percent-encoded path that matches no management route still reaches the
        // plugin-route decode. It must return 400 and release the request rather than letting the
        // decode exception escape the handler and drop the connection.
        FullHttpRequest req = requestWithHost(HttpMethod.GET, "/plugins/%zz", "localhost:8080");
        assertBlocked(req, HttpResponseStatus.BAD_REQUEST.code());
    }

    @Test
    public void testConfiguredUnderscoreHostAllowed() throws ReflectiveOperationException {
        // Connector accepts a configured name with an underscore, so the host check must too.
        ConfigManagerTest.setConfiguration(
                ConfigManager.getInstance(), "management_address", "http://model_server:8080");
        FullHttpRequest req =
                requestWithHost(
                        HttpMethod.POST, "/models?url=s3://bucket/model", "model_server:8080");
        assertAllowed(req);
    }

    @Test
    public void testConfiguredUnixAddressContributesNoHost() throws ReflectiveOperationException {
        // A hostless unix: address must not break handler construction nor allow a foreign host. A
        // browser-marked request with a foreign host is still rejected.
        ConfigManagerTest.setConfiguration(
                ConfigManager.getInstance(), "management_address", "unix:/tmp/djl.sock");
        FullHttpRequest req =
                requestWithHost(
                        HttpMethod.POST, "/models?url=s3://bucket/model", "attacker.example:8080");
        req.headers().set("Sec-Fetch-Site", "same-origin");
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testPluginsForeignHostBlocked() {
        // The plugin listing is a read, allowed by the origin check, but a browser-marked request
        // is still host-checked.
        FullHttpRequest req = requestWithHost(HttpMethod.GET, "/plugins", "attacker.example:8080");
        req.headers().set(HttpHeaderNames.ORIGIN, FOREIGN_ORIGIN);
        assertBlocked(req, HttpResponseStatus.FORBIDDEN.code());
    }

    @Test
    public void testPluginsLoopbackHostsAllowed() {
        for (String host : new String[] {"localhost:8080", "127.0.0.1:8080"}) {
            FullHttpRequest req = requestWithHost(HttpMethod.GET, "/plugins", host);
            assertAllowed(req);
        }
    }

    @Test
    public void testPluginsForeignOriginAllowedHostAllowed() {
        // Read-only route: a foreign Origin passes the origin check as long as the Host is allowed.
        FullHttpRequest req = requestWithHost(HttpMethod.GET, "/plugins", "localhost:8080");
        req.headers().set(HttpHeaderNames.ORIGIN, FOREIGN_ORIGIN);
        assertAllowed(req);
    }

    @Test
    public void testPluginsHostCheckDisabledAllowsForeignHost()
            throws ReflectiveOperationException {
        ConfigManagerTest.setConfiguration(
                ConfigManager.getInstance(), "management_host_check", "false");
        FullHttpRequest req = requestWithHost(HttpMethod.GET, "/plugins", "attacker.example:8080");
        assertAllowed(req);
    }

    private static FullHttpRequest requestWithHost(HttpMethod method, String uri, String host) {
        FullHttpRequest req = new DefaultFullHttpRequest(HttpVersion.HTTP_1_1, method, uri);
        req.headers().set(HttpHeaderNames.HOST, host);
        return req;
    }

    private static FullHttpRequest request(HttpMethod method, String uri) {
        FullHttpRequest req = new DefaultFullHttpRequest(HttpVersion.HTTP_1_1, method, uri);
        req.headers().set(HttpHeaderNames.HOST, HOST);
        return req;
    }

    private static FullHttpRequest jsonRequest(HttpMethod method, String uri, String body) {
        ByteBuf content = Unpooled.copiedBuffer(body, StandardCharsets.UTF_8);
        FullHttpRequest req =
                new DefaultFullHttpRequest(HttpVersion.HTTP_1_1, method, uri, content);
        req.headers().set(HttpHeaderNames.HOST, HOST);
        req.headers().set(HttpHeaderNames.CONTENT_TYPE, "application/json");
        req.headers().set(HttpHeaderNames.CONTENT_LENGTH, content.readableBytes());
        return req;
    }

    private static void assertBlocked(FullHttpRequest req, int expectedCode) {
        assertBlocked(req, expectedCode, new ManagementOriginHandler(false));
    }

    private static void assertBlocked(
            FullHttpRequest req, int expectedCode, ManagementOriginHandler handler) {
        EmbeddedChannel channel = new EmbeddedChannel(handler);
        channel.writeInbound(req);
        FullHttpResponse resp = channel.readOutbound();
        Assert.assertNotNull(resp, "Expected a rejection response");
        Assert.assertEquals(resp.status().code(), expectedCode);
        Assert.assertNull(channel.readInbound(), "Rejected request must not be forwarded");
        resp.release();
        channel.finishAndReleaseAll();
    }

    private static void assertAllowed(FullHttpRequest req) {
        assertAllowed(req, new ManagementOriginHandler(false));
    }

    private static void assertAllowed(FullHttpRequest req, ManagementOriginHandler handler) {
        EmbeddedChannel channel = new EmbeddedChannel(handler);
        channel.writeInbound(req);
        Assert.assertNull(channel.readOutbound(), "Expected no rejection response");
        Object forwarded = channel.readInbound();
        Assert.assertNotNull(forwarded, "Allowed request must be forwarded downstream");
        ReferenceCountUtil.release(forwarded);
        channel.finishAndReleaseAll();
    }
}
