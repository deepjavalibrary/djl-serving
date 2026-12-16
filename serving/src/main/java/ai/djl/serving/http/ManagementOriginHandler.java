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

import ai.djl.serving.util.ConfigManager;
import ai.djl.serving.util.NettyUtils;

import io.netty.channel.ChannelHandlerContext;
import io.netty.channel.ChannelInboundHandlerAdapter;
import io.netty.handler.codec.http.FullHttpRequest;
import io.netty.handler.codec.http.HttpHeaderNames;
import io.netty.handler.codec.http.HttpHeaderValues;
import io.netty.handler.codec.http.HttpHeaders;
import io.netty.handler.codec.http.HttpMethod;
import io.netty.handler.codec.http.HttpResponseStatus;
import io.netty.handler.codec.http.HttpUtil;
import io.netty.handler.codec.http.QueryStringDecoder;
import io.netty.util.NetUtil;
import io.netty.util.ReferenceCountUtil;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.net.URI;
import java.net.URISyntaxException;
import java.util.Collections;
import java.util.HashSet;
import java.util.Locale;
import java.util.Set;

/**
 * A {@link io.netty.channel.ChannelInboundHandler} that restricts cross-origin requests and
 * untrusted {@code Host} headers on the management API.
 *
 * <p>It is inserted ahead of the plugin dispatcher ({@link ConfigurableHttpRequestHandler}) and the
 * management request handlers for the {@code MANAGEMENT} and {@code BOTH} connectors, so it also
 * covers routes served by plugins such as the management console.
 *
 * <p>Two independent checks are applied:
 *
 * <ul>
 *   <li><b>Host check</b> ({@code management_host_check}, default {@code true}): the {@code Host}
 *       header of a request to a management route, a console API route ({@code /console/api/*}) or
 *       the plugin listing route ({@code /plugins}) that carries a browser marker (an {@code
 *       Origin} or a {@code Sec-Fetch-*} header) is inspected, regardless of method. A
 *       server-to-server caller that sends no such marker is not a browser and is left alone, so a
 *       deployment reached by a DNS name keeps working. Loopback names ({@code localhost}), IP
 *       literals (IPv4 and bracketed or bare IPv6, any address) and host names listed in {@code
 *       management_allowed_hosts} are accepted; the host names of the configured {@code
 *       management_address} and {@code inference_address} are accepted automatically. Any other
 *       host name, or a missing {@code Host} header, is rejected with {@code 403}. Inference routes
 *       ({@code /ping}, {@code /invocations}, {@code /predictions/*}, {@code /models/{m}/invoke},
 *       {@code /v1/chat/completions}, ...) are never inspected on a connector that serves them (a
 *       {@code BOTH} connector); on a dedicated {@code MANAGEMENT} connector there is no inference
 *       handler, so such a path reaches a management operation and stays protected.
 *   <li><b>Origin check</b> ({@code management_origin_check}, default {@code true}): the {@code
 *       Origin} and {@code Sec-Fetch-Site} headers of state-changing requests are inspected. A
 *       request is state changing when it uses a mutating method ({@code POST}, {@code PUT}, {@code
 *       DELETE}, {@code PATCH}) or is one of the known routes that change state on {@code GET}
 *       ({@code GET /server/logging}, {@code GET /console/api/restart}). Read-only requests pass
 *       the origin check (they remain subject to the host check). Server-to-server callers that
 *       send neither an {@code Origin} nor a {@code Sec-Fetch-Site} header are allowed. The extra
 *       {@code management_allowed_origins}, {@code management_require_custom_header}, {@code
 *       management_custom_header_name} and {@code management_require_json_content_type} keys
 *       further constrain state-changing requests.
 * </ul>
 */
public final class ManagementOriginHandler extends ChannelInboundHandlerAdapter {

    private static final Logger logger = LoggerFactory.getLogger(ManagementOriginHandler.class);

    private static final String SEC_FETCH_SITE = "Sec-Fetch-Site";
    private static final String SEC_FETCH_PREFIX = "sec-fetch-";
    private static final String CONSOLE_API_PREFIX = "/console/api/";
    private static final String PLUGINS_PATH_SEGMENT = "plugins";

    private boolean ssl;
    private boolean inferenceExempt;
    private boolean originCheckEnabled;
    private boolean hostCheckEnabled;
    private boolean requireCustomHeader;
    private String customHeaderName;
    private boolean requireJsonContentType;
    private Set<String> allowedOrigins;
    private Set<String> allowedHosts;
    private ManagementRequestHandler managementHandler;
    private AdapterManagementRequestHandler adapterHandler;
    private InferenceRequestHandler inferenceHandler;

    /**
     * Constructs a {@code ManagementOriginHandler} that exempts inference routes, as on a {@code
     * BOTH} connector where the inference handler serves them.
     *
     * @param ssl {@code true} if the connector terminates TLS, used to infer the default port of
     *     the request when the {@code Host} header omits it
     */
    public ManagementOriginHandler(boolean ssl) {
        this(ssl, true);
    }

    /**
     * Constructs a {@code ManagementOriginHandler}.
     *
     * @param ssl {@code true} if the connector terminates TLS, used to infer the default port of
     *     the request when the {@code Host} header omits it
     * @param inferenceExempt {@code true} if this connector serves inference routes (a {@code BOTH}
     *     connector) and they must stay exempt. On a dedicated {@code MANAGEMENT} connector there
     *     is no inference handler, so an inference-looking path still reaches a management
     *     operation and must not be exempted from the checks
     */
    public ManagementOriginHandler(boolean ssl, boolean inferenceExempt) {
        this.ssl = ssl;
        this.inferenceExempt = inferenceExempt;
        ConfigManager config = ConfigManager.getInstance();
        this.originCheckEnabled = config.isManagementOriginCheckEnabled();
        this.hostCheckEnabled = config.isManagementHostCheckEnabled();
        this.requireCustomHeader = config.isManagementRequireCustomHeader();
        this.customHeaderName = config.getManagementCustomHeaderName();
        this.requireJsonContentType = config.isManagementRequireJsonContentType();
        this.allowedOrigins = parseAllowedOrigins(config.getManagementAllowedOrigins());
        this.allowedHosts = buildAllowedHosts(config);
        this.managementHandler = new ManagementRequestHandler();
        this.adapterHandler = new AdapterManagementRequestHandler();
        this.inferenceHandler = new InferenceRequestHandler();
    }

    /** {@inheritDoc} */
    @Override
    public void channelRead(ChannelHandlerContext ctx, Object msg) throws Exception {
        if (!(msg instanceof FullHttpRequest)) {
            ctx.fireChannelRead(msg);
            return;
        }

        FullHttpRequest req = (FullHttpRequest) msg;
        boolean protectedRoute;
        try {
            protectedRoute = isProtectedRoute(req);
        } catch (IllegalArgumentException e) {
            // Matching the plugin route decodes the path, which throws on a malformed
            // percent-encoded path (for example /plugins/%zz). Answer with 400 through reject(),
            // which releases the aggregated request, rather than letting the exception escape
            // channelRead, drop the connection and leak the request buffer.
            logger.debug("Rejecting request with malformed path {}", req.uri(), e);
            reject(ctx, msg, HttpResponseStatus.BAD_REQUEST, "Request path could not be decoded.");
            return;
        }
        if (!protectedRoute) {
            // Inference routes, static files and anything else pass through untouched.
            ctx.fireChannelRead(msg);
            return;
        }

        HttpHeaders headers = req.headers();

        // The host check guards every method on a protected route: a rebound page can both drive a
        // state change and read a response, so reads are inspected too. Only requests that carry a
        // browser marker (an Origin or a Sec-Fetch-* header) are inspected: a browser always sends
        // one on such a request, while a server-to-server caller (SageMaker, the CLI, SDKs, curl, a
        // metrics scraper) sends none and may legitimately reach the server by a DNS name that is
        // not in the allow list.
        if (hostCheckEnabled
                && hasBrowserMarker(headers)
                && !isAllowedHost(headers.get(HttpHeaderNames.HOST))) {
            reject(
                    ctx,
                    msg,
                    HttpResponseStatus.FORBIDDEN,
                    "Request Host header is not accepted by the management API.");
            return;
        }

        boolean stateChanging;
        try {
            stateChanging = isStateChanging(req);
        } catch (IllegalArgumentException e) {
            // Decoding a malformed percent-encoded path (for example /models/%zz) throws. Answer
            // with 400 through reject(), which releases the aggregated request, rather than letting
            // the exception escape channelRead, drop the connection and leak the request buffer.
            logger.debug("Rejecting management request with malformed path {}", req.uri(), e);
            reject(ctx, msg, HttpResponseStatus.BAD_REQUEST, "Request path could not be decoded.");
            return;
        }
        if (!stateChanging) {
            // Read-only request: it has passed the host check and needs no origin inspection.
            ctx.fireChannelRead(msg);
            return;
        }

        if (originCheckEnabled) {
            String origin = headers.get(HttpHeaderNames.ORIGIN);
            boolean originTrusted =
                    origin != null && isAllowedOrigin(origin, headers.get(HttpHeaderNames.HOST));
            if (origin != null && !originTrusted) {
                reject(
                        ctx,
                        msg,
                        HttpResponseStatus.FORBIDDEN,
                        "Cross-origin request to the management API is not allowed.");
                return;
            }

            // Consult Sec-Fetch-Site only when the Origin has not already established trust. An
            // explicitly allowlisted or same-origin request stays allowed even if the browser
            // labels it cross-site or same-site, while a request that carries no trusted Origin is
            // still rejected when the browser reports a cross-site navigation.
            if (!originTrusted) {
                String secFetchSite = headers.get(SEC_FETCH_SITE);
                if (secFetchSite != null) {
                    String value = secFetchSite.trim().toLowerCase(Locale.ROOT);
                    if (!"same-origin".equals(value) && !"none".equals(value)) {
                        reject(
                                ctx,
                                msg,
                                HttpResponseStatus.FORBIDDEN,
                                "Cross-origin request to the management API is not allowed.");
                        return;
                    }
                }
            }
        }

        if (requireCustomHeader && !headers.contains(customHeaderName)) {
            reject(
                    ctx,
                    msg,
                    HttpResponseStatus.FORBIDDEN,
                    "Missing required header: " + customHeaderName + '.');
            return;
        }

        if (requireJsonContentType) {
            CharSequence mimeType = HttpUtil.getMimeType(req);
            if (mimeType == null
                    || !HttpHeaderValues.APPLICATION_JSON.contentEqualsIgnoreCase(mimeType)) {
                reject(
                        ctx,
                        msg,
                        HttpResponseStatus.UNSUPPORTED_MEDIA_TYPE,
                        "The management API requires Content-Type: application/json.");
                return;
            }
        }

        ctx.fireChannelRead(msg);
    }

    private boolean isProtectedRoute(FullHttpRequest req) {
        if (inferenceExempt && isInferenceRoute(req)) {
            // On the BOTH connector the inference handler precedes the management handlers in the
            // pipeline, so it serves these routes for every method, including OPTIONS preflights.
            // They are never a management operation and must stay exempt so that an inference
            // preflight is treated the same as the inference request it precedes. On a dedicated
            // MANAGEMENT connector there is no inference handler, so an inference-looking path such
            // as DELETE /models/{m}/{v}/invoke still reaches a management operation and must be
            // checked rather than exempted.
            return false;
        }
        return isManagementRoute(req) || isConsoleApiRoute(req) || isPluginManagementRoute(req);
    }

    private boolean isInferenceRoute(FullHttpRequest req) {
        try {
            return inferenceHandler.acceptInboundMessage(req);
        } catch (Exception e) {
            // If route matching fails, do not treat the request as inference; the management route
            // check below still decides whether it is protected.
            logger.debug("Failed to match inference route for {}", req.uri(), e);
            return false;
        }
    }

    private boolean isManagementRoute(FullHttpRequest req) {
        try {
            return managementHandler.acceptInboundMessage(req)
                    || adapterHandler.acceptInboundMessage(req);
        } catch (Exception e) {
            // If route matching fails, fall back to applying the check so that an unexpected
            // request is not silently exempted.
            logger.debug("Failed to match management route for {}", req.uri(), e);
            return true;
        }
    }

    private static boolean isConsoleApiRoute(FullHttpRequest req) {
        return path(req.uri()).startsWith(CONSOLE_API_PREFIX);
    }

    /**
     * Returns whether the request targets the plugin-management route served by a plugin. serving
     * cannot depend on the plugin module, so the route is matched here on the decoded path, on the
     * leading {@code /plugins} segment, tolerating a trailing path segment or a query string the
     * way the plugin's own handler matches it. The route is read-only, so like any read it stays
     * subject to the host check and clears the origin check.
     */
    private static boolean isPluginManagementRoute(FullHttpRequest req) {
        String[] segments = decodedSegments(req.uri());
        return segments.length >= 2 && PLUGINS_PATH_SEGMENT.equals(segments[1]);
    }

    /**
     * Returns whether the request can change server state and must therefore clear the origin
     * check.
     *
     * <p>Mutating methods always qualify. A small explicit set of routes change state on a read
     * method and are matched here so a cross-origin page cannot drive them with a simple request:
     * {@code /server/logging} reconfigures logging from a query parameter and {@code
     * /console/api/restart} exits the process. These routes are matched the way the downstream
     * handlers match them, on the decoded path and tolerating a trailing path segment, and for any
     * method, because those handlers do not all restrict the method. This keeps the origin check in
     * front of a request such as {@code HEAD /server/logging}, {@code GET /server/logging/extra} or
     * a percent-encoded variant that the handler still routes to the same operation.
     */
    private static boolean isStateChanging(FullHttpRequest req) {
        if (isMutatingMethod(req.method())) {
            return true;
        }
        String[] segments = decodedSegments(req.uri());
        if (segments.length >= 3 && "server".equals(segments[1]) && "logging".equals(segments[2])) {
            return true;
        }
        return segments.length >= 4
                && "console".equals(segments[1])
                && "api".equals(segments[2])
                && "restart".equals(segments[3]);
    }

    private boolean isAllowedOrigin(String origin, String host) {
        String normalized = origin.trim();
        if (normalized.isEmpty() || "null".equalsIgnoreCase(normalized)) {
            return false;
        }
        if (allowedOrigins.contains(normalized.toLowerCase(Locale.ROOT))) {
            return true;
        }
        return isSameOrigin(normalized, host);
    }

    private boolean isSameOrigin(String origin, String host) {
        if (host == null || host.isEmpty()) {
            return false;
        }

        URI uri;
        try {
            uri = new URI(origin);
        } catch (URISyntaxException e) {
            return false;
        }
        String originHost = uri.getHost();
        if (originHost == null) {
            return false;
        }
        int originPort = uri.getPort();
        if (originPort == -1) {
            originPort = "https".equalsIgnoreCase(uri.getScheme()) ? 443 : 80;
        }

        String hostName = host;
        int hostPort = ssl ? 443 : 80;
        int colon = host.lastIndexOf(':');
        if (colon > host.lastIndexOf(']')) {
            hostName = host.substring(0, colon);
            try {
                hostPort = Integer.parseInt(host.substring(colon + 1));
            } catch (NumberFormatException e) {
                return false;
            }
        }
        return originHost.equalsIgnoreCase(hostName) && originPort == hostPort;
    }

    /**
     * Returns whether the request carries a browser marker: an {@code Origin} or any {@code
     * Sec-Fetch-*} header. A browser sets one of these on the requests a cross-site page can drive;
     * a server-to-server caller (SageMaker, the CLI, SDKs, {@code curl}, a metrics scraper) sets
     * none.
     */
    private static boolean hasBrowserMarker(HttpHeaders headers) {
        if (headers.contains(HttpHeaderNames.ORIGIN)) {
            return true;
        }
        for (String name : headers.names()) {
            if (name.regionMatches(true, 0, SEC_FETCH_PREFIX, 0, SEC_FETCH_PREFIX.length())) {
                return true;
            }
        }
        return false;
    }

    /**
     * Returns whether the supplied {@code Host} header value is accepted.
     *
     * <p>Loopback names, IP literals of any address (IPv4 and IPv6, bracketed or bare) and the
     * configured allow list are accepted. A missing or empty header is rejected: HTTP/1.1 requires
     * a {@code Host} header and a well-behaved caller always sends one.
     */
    private boolean isAllowedHost(String hostHeader) {
        if (hostHeader == null) {
            return false;
        }
        String value = hostHeader.trim();
        if (value.isEmpty()) {
            return false;
        }
        String hostName = extractHostName(value);
        if (hostName == null || hostName.isEmpty()) {
            return false;
        }
        if (NetUtil.isValidIpV4Address(hostName) || NetUtil.isValidIpV6Address(hostName)) {
            return true;
        }
        String lower = hostName.toLowerCase(Locale.ROOT);
        if ("localhost".equals(lower)) {
            return true;
        }
        return allowedHosts.contains(lower);
    }

    /**
     * Extracts the host name from a {@code Host} header value, discarding the port and the brackets
     * of an IPv6 literal.
     *
     * @param host the raw header value
     * @return the bare host name, or {@code null} if a bracketed literal is malformed
     */
    private static String extractHostName(String host) {
        if (host.startsWith("[")) {
            int end = host.indexOf(']');
            if (end < 0) {
                return null;
            }
            return host.substring(1, end);
        }
        int colon = host.indexOf(':');
        if (colon < 0) {
            return host;
        }
        if (host.indexOf(':', colon + 1) >= 0) {
            // More than one colon and no brackets: a bare IPv6 literal, which cannot carry a port.
            return host;
        }
        return host.substring(0, colon);
    }

    private void reject(
            ChannelHandlerContext ctx, Object msg, HttpResponseStatus status, String message) {
        try {
            if (msg instanceof FullHttpRequest) {
                FullHttpRequest req = (FullHttpRequest) msg;
                // Log the method and path, but not the query string or any header value, which can
                // carry a model URL or other caller-supplied data.
                logger.info(
                        "Blocked management request {} {}: {}",
                        req.method(),
                        path(req.uri()),
                        message);
            } else {
                logger.info("Blocked management request: {}", message);
            }
            ErrorResponse error = new ErrorResponse(status.code(), status.reasonPhrase(), message);
            NettyUtils.sendJsonResponse(ctx, error, status);
        } finally {
            ReferenceCountUtil.release(msg);
        }
    }

    private static boolean isMutatingMethod(HttpMethod method) {
        return HttpMethod.POST.equals(method)
                || HttpMethod.PUT.equals(method)
                || HttpMethod.DELETE.equals(method)
                || HttpMethod.PATCH.equals(method);
    }

    private static String path(String uri) {
        int q = uri.indexOf('?');
        return q < 0 ? uri : uri.substring(0, q);
    }

    /**
     * Splits the decoded request path into segments the way the downstream request handlers do, so
     * route matching here cannot be evaded with percent-encoding or a trailing path segment.
     *
     * @param uri the raw request URI
     * @return the decoded path split on {@code '/'}
     */
    private static String[] decodedSegments(String uri) {
        return new QueryStringDecoder(uri).path().split("/");
    }

    private static Set<String> parseAllowedOrigins(String origins) {
        if (origins == null || origins.isBlank()) {
            return Collections.emptySet();
        }
        Set<String> set = new HashSet<>();
        for (String origin : origins.split(",")) {
            String trimmed = origin.trim();
            if (!trimmed.isEmpty()) {
                set.add(trimmed.toLowerCase(Locale.ROOT));
            }
        }
        return Collections.unmodifiableSet(set);
    }

    private static Set<String> buildAllowedHosts(ConfigManager config) {
        Set<String> set = new HashSet<>();
        String configured = config.getManagementAllowedHosts();
        if (configured != null && !configured.isBlank()) {
            for (String host : configured.split(",")) {
                String trimmed = host.trim();
                if (!trimmed.isEmpty()) {
                    set.add(trimmed.toLowerCase(Locale.ROOT));
                }
            }
        }
        addAddressHost(set, config.getManagementAddress());
        addAddressHost(set, config.getInferenceAddress());
        return Collections.unmodifiableSet(set);
    }

    private static void addAddressHost(Set<String> set, String address) {
        if (address == null || address.isBlank()) {
            return;
        }
        String host = extractConfiguredHost(address.trim());
        if (host != null && !host.isEmpty()) {
            set.add(host.toLowerCase(Locale.ROOT));
        }
    }

    /**
     * Extracts the host of a configured server address the way {@link
     * ai.djl.serving.util.Connector} parses it, so a configured authority is recognised even when
     * it is not a strictly valid {@link URI} host, such as a name containing an underscore ({@code
     * http://model_server:8080}) for which {@link URI#getHost()} returns {@code null}. A hostless
     * address, such as a {@code unix:} domain socket, yields {@code null} and contributes no
     * allowed host.
     *
     * @param address the configured server address
     * @return the bare host name, or {@code null} if the address carries none
     */
    private static String extractConfiguredHost(String address) {
        int scheme = address.indexOf("://");
        if (scheme < 0) {
            return null;
        }
        String authority = address.substring(scheme + 3);
        int slash = authority.indexOf('/');
        if (slash >= 0) {
            authority = authority.substring(0, slash);
        }
        if (authority.isEmpty()) {
            return null;
        }
        return extractHostName(authority);
    }
}
