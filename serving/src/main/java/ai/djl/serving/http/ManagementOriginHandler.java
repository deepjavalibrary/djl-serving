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
 * A {@link io.netty.channel.ChannelInboundHandler} that restricts cross-origin requests to the
 * mutating management API.
 *
 * <p>It is inserted ahead of the management request handlers for the {@code MANAGEMENT} and {@code
 * BOTH} connectors. Only mutating methods ({@code POST}, {@code PUT}, {@code DELETE}, {@code
 * PATCH}) on routes served by the management pipeline are inspected; read-only methods, inference
 * routes and any other path pass through untouched. Server-to-server callers that send neither an
 * {@code Origin} nor a {@code Sec-Fetch-Site} header are allowed. The behaviour is controlled by
 * the {@code management_origin_check}, {@code management_allowed_origins}, {@code
 * management_require_custom_header}, {@code management_custom_header_name} and {@code
 * management_require_json_content_type} configuration keys.
 */
public final class ManagementOriginHandler extends ChannelInboundHandlerAdapter {

    private static final Logger logger = LoggerFactory.getLogger(ManagementOriginHandler.class);

    private static final String SEC_FETCH_SITE = "Sec-Fetch-Site";

    private boolean ssl;
    private boolean originCheckEnabled;
    private boolean requireCustomHeader;
    private String customHeaderName;
    private boolean requireJsonContentType;
    private Set<String> allowedOrigins;
    private ManagementRequestHandler managementHandler;
    private AdapterManagementRequestHandler adapterHandler;

    /**
     * Constructs a {@code ManagementOriginHandler}.
     *
     * @param ssl {@code true} if the connector terminates TLS, used to infer the default port of
     *     the request when the {@code Host} header omits it
     */
    public ManagementOriginHandler(boolean ssl) {
        this.ssl = ssl;
        ConfigManager config = ConfigManager.getInstance();
        this.originCheckEnabled = config.isManagementOriginCheckEnabled();
        this.requireCustomHeader = config.isManagementRequireCustomHeader();
        this.customHeaderName = config.getManagementCustomHeaderName();
        this.requireJsonContentType = config.isManagementRequireJsonContentType();
        this.allowedOrigins = parseAllowedOrigins(config.getManagementAllowedOrigins());
        this.managementHandler = new ManagementRequestHandler();
        this.adapterHandler = new AdapterManagementRequestHandler();
    }

    /** {@inheritDoc} */
    @Override
    public void channelRead(ChannelHandlerContext ctx, Object msg) throws Exception {
        if (!(msg instanceof FullHttpRequest)) {
            ctx.fireChannelRead(msg);
            return;
        }

        FullHttpRequest req = (FullHttpRequest) msg;
        if (!isMutatingMethod(req.method()) || !isManagementRoute(req)) {
            ctx.fireChannelRead(msg);
            return;
        }

        HttpHeaders headers = req.headers();

        if (originCheckEnabled) {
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

            String origin = headers.get(HttpHeaderNames.ORIGIN);
            if (origin != null && !isAllowedOrigin(origin, headers.get(HttpHeaderNames.HOST))) {
                reject(
                        ctx,
                        msg,
                        HttpResponseStatus.FORBIDDEN,
                        "Cross-origin request to the management API is not allowed.");
                return;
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

    private void reject(
            ChannelHandlerContext ctx, Object msg, HttpResponseStatus status, String message) {
        try {
            logger.info("Blocked management request: {}", message);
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
}
