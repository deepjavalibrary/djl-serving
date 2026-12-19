# Global Configuration

This covers configurations that are used globally and as part of startup for DJL Serving.

## Command line parameters

User can use the following parameters to start djl-serving, those parameters will override default behavior:

```
djl-serving -h

usage: djl-serving [OPTIONS]
 -f,--config-file <CONFIG-FILE>    Path to the configuration properties file.
 -h,--help                         Print this help.
 -m,--models <MODELS>              Models to be loaded at startup.
 -s,--model-store <MODELS-STORE>   Model store location where models can be loaded.
```

Details about the models, model-store, and workflows can be found in the equivalent configuration properties.

## config.properties file

DJL Serving use a `config.properties` file to store configurations.

### Configure listening port

DJL Serving only allows localhost access by default.

* inference_address: inference API binding address, default: http://127.0.0.1:8080
* management_address: management API binding address, default: http://127.0.0.1:8080

Here are a couple of examples:

```properties
# bind inference API to all network interfaces with SSL enabled
inference_address=https://0.0.0.0:8443

# bind inference API to private network interfaces
inference_address=https://172.16.1.10:8443
```

### Configure initial models and workflows

**Model Store**

The `model_store` config property can be used to define a directory where each file/folder in it is a model to be loaded.
It will then attempt to load all of them by default.
Here is an example:

```properties
model_store=build/models
```

**Load Models**

The `load_models` config property can be used to define a list of models (or workflows) to be loaded.
The list should be defined as a comma separated list of urls to load models from.

Each model can be defined either as a URL directly or optionally with prepended endpoint data like `[EndpointData]=modelUrl`.
The endpoint is a list of data items separated by commas.
The possible variations are:

- `[modelName]`
- `[modelName:version]`
- `[modelName:version:engine]`
- `[modelName:version:engine:deviceNames]`

The version can be an arbitrary string.
The engines uses the standard DJL `Engine` names.

Possible deviceNames strings include `*` for all devices and a `;` separated list of device names following the format defined in DJL `Device.fromName`.
If no device is specified, it will use the DJL default device (usually GPU if available else CPU).

```properties
load_models=djl://ai.djl.zoo/mlp,[mlp:v1:PyTorch:*]=https://resources.djl.ai/test-models/mlp.zip
```

**Workflows**

Use the `load_models` config property to define initial workflows that should be loaded on startup.

```properties
load_models=https://resources.djl.ai/test-models/basic-serving-workflow.json
```

View the [workflow documentation](workflows.md) to see more information about workflows and their configuration format.

### Enable SSL

For users who want to enable HTTPs, you can change `inference_address` or `management_addrss`
protocol from http to https, for example: `inference_addrss=https://127.0.0.1`.
This will make DJL Serving listen on localhost 443 port to accepting https request.

User also must provide certificate and private keys to enable SSL. DJL Serving support two ways to configure SSL:

1. Use keystore
    * keystore: Keystore file location, if multiple private key entry in the keystore, first one will be picked.
    * keystore_pass: keystore password, key password (if applicable) MUST be the same as keystore password.
    * keystore_type: type of keystore, default: PKCS12

2. Use private-key/certificate files
    * private_key_file: private key file location, support both PKCS8 and OpenSSL private key.
    * certificate_file: X509 certificate chain file location.

#### Self-signed certificate example

This is a quick example to enable SSL with self-signed certificate

##### User java keytool to create keystore

```bash
keytool -genkey -keyalg RSA -alias djl -keystore keystore.p12 -storepass changeit -storetype PKCS12 -validity 3600 -keysize 2048 -dname "CN=www.MY_DOMSON.com, OU=Cloud Service, O=model server, L=Palo Alto, ST=California, C=US"
```

Config following property in config.properties:

```properties
inference_address=https://127.0.0.1:8443
management_address=https://127.0.0.1:8444
keystore=keystore.p12
keystore_pass=changeit
keystore_type=PKCS12
```

##### User OpenSSL to create private key and certificate

```bash
# generate a private key with the correct length
openssl genrsa -out private-key.pem 2048

# generate corresponding public key
openssl rsa -in private-key.pem -pubout -out public-key.pem

# create a self-signed certificate
openssl req -new -x509 -key private-key.pem -out cert.pem -days 360

# convert pem to pfx/p12 keystore
openssl pkcs12 -export -inkey private-key.pem -in cert.pem -out keystore.p12
```

Config following property in config.properties:

```properties
inference_address=https://127.0.0.1:8443
management_address=https://127.0.0.1:8444
keystore=keystore.p12
keystore_pass=changeit
keystore_type=PKCS12
```

## Environment variables

User can set environment variables to change DJL Serving behavior, following is a list of
system environment variables that user can be set for DJL Serving:

| Key               | Type    | Description                                                                                                                                                                                                                                                                                                                                                                                                                                               |
|-------------------|---------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| JAVA_HOME         | env var | JDK home path                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| MODEL_SERVER_HOME | env var | DJLServing home directory, default: Installation directory (e.g. /usr/local/Cellar/djl-serving/<djl-version>/)                                                                                                                                                                                                                                                                                                                                            |
| DEFAULT_JVM_OPTS  | env var | default: `-Dlog4j.configurationFile=${APP_HOME}/conf/log4j2.xml`<br>Override default JVM startup options and system properties.                                                                                                                                                                                                                                                                                                                           |
| JAVA_OPTS         | env var | default: `-Xms1g -Xmx1g -XX:+ExitOnOutOfMemoryError`<br>Add extra JVM options.                                                                                                                                                                                                                                                                                                                                                                            |
| SERVING_OPTS      | env var | default: N/A<br>Add serving related JVM options.<br>Some of DJL configuration can only be configured by JVM system properties, user has to set DEFAULT_JVM_OPTS environment variable to configure them.<br>- `-Dai.djl.pytorch.num_interop_threads=2`, this will override interop threads for PyTorch<br>- `-Dai.djl.pytorch.num_threads=2`, this will override OMP_NUM_THREADS for PyTorch<br>- `-Dai.djl.logging.level=debug` change DJL loggging level |
| SERVING_ENGINE_METRICS | env var | default: `false`<br>Set to `true` to serve the metrics that the inference engine records inside the Python workers (for example vLLM) at `GET /server/metrics` and `GET /metrics`, see [get metrics](management_api.md#get-metrics). The `lmi` container image sets it to `true`.                                                                                                                                                                         |
| DJL_ENABLE_CONSOLE_API | env var | default: `false`<br>Set to `true` to serve the management console API at `/console/api/*`, see [management console](console.md). It is off by default because it has no authentication of its own and can upload files, install dependencies and rewrite `config.properties`; enable it only where the port serving it is reachable by the operator alone, which with the default single-port configuration is also the inference port.                                        |
| DJL_ENABLE_CONSOLE_WRITE | env var | default: `false`<br>Set to `true` to allow the management console API operations that change the server: upload, add and delete dependency, rewrite `config.properties`, and restart. Requires `DJL_ENABLE_CONSOLE_API` as well; while unset those operations return 405 and the read-only ones still work. Defence in depth rather than authentication, since the console API verifies no credential.                                                                       |

**Note:** Above system environment variable has higher priority than the default value in the container.

### Global Model Server settings

Global settings are configured at model server level. Change to these settings usually requires
restart model server to take effect.

Most of the model server specific configuration can be configured in `conf/config.properties` file.
You can find the configuration keys here:
[ConfigManager.java](https://github.com/deepjavalibrary/djl-serving/blob/master/serving/src/main/java/ai/djl/serving/util/ConfigManager.java#L52-L79)

Each configuration key can also be overridden by environment variable with `SERVING_` prefix, for example:

```
export SERVING_JOB_QUEUE_SIZE=1000 # This will override JOB_QUEUE_SIZE in the config
```

Similar to system environment variable, global environment variable has higher priority than config.properties.

`WEB_ROOT` names the directory the static file plugin serves the console pages from, relative to
the model server home, and defaults to `public`. It must name a directory strictly below the
server home: a value that is rooted or absolute, that resolves outside the home, or that selects
the home itself (`.`, or empty) is refused and `public` is served instead, with a warning in the
log. A symbolic link at the directory, or at one above it, is not followed either, because it
could otherwise point the root at `conf`, `logs` or `deps` and serve those as static files. The
server home itself may still be reached through a symbolic link.

#### Restricting cross-origin requests to the management API

The management API changes server state: it registers models and workflows (including from a URL),
scales, updates and unregisters them, and manages adapters. When the management API shares a port
with the inference API (the default single-port configuration, and how SageMaker runs), a web page
in a browser that can reach that port could otherwise drive these mutations from another site. The
following keys restrict that. The origin check (`management_origin_check`) only inspects requests
that carry a browser `Origin` header or a `Sec-Fetch-*` header, so it does not affect
server-to-server callers (SageMaker, the CLI, SDKs and `curl`), which send neither. The host check
(`management_host_check`) inspects the `Host` header of every request on a protected route
regardless of such markers, because a page whose host name resolves to the server can drive
same-origin requests that carry none; a server-to-server caller reached by a DNS name is therefore
subject to it and must list that name in `management_allowed_hosts`. All of them are
`config.properties` keys and can be overridden with a `SERVING_` prefixed environment variable.

| Key                                   | Type    | Default           | Description                                                                                                                                                                                                                                                             |
|---------------------------------------|---------|-------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| management_origin_check               | boolean | `true`            | Reject state-changing requests to the management API (and the management-console API routes) when they carry a cross-origin `Origin` header, an `Origin: null`, or a `Sec-Fetch-Site` of `cross-site` / `same-site`. State-changing means a mutating method (`POST`, `PUT`, `DELETE`, `PATCH`) or a route that changes state on `GET` (`/server/logging`, `/console/api/restart`). Requests with neither header, and read-only methods, are unaffected. |
| management_allowed_origins            | string  | empty             | Comma separated list of extra origins (for example `https://console.example.com`) that are treated as trusted in addition to the request's own origin. This list is independent of `cors_allowed_origin`: a CORS grant does not by itself authorize a management mutation from that origin.                                                                                                                   |
| management_require_custom_header      | boolean | `false`           | When `true`, also require a custom request header on management mutations and reject those without it. Off by default because server-to-server callers do not send one.                                                                                                  |
| management_custom_header_name         | string  | `X-DJL-Management` | The header name checked when `management_require_custom_header` is enabled.                                                                                                                                                                                             |
| management_require_json_content_type  | boolean | `false`           | When `true`, require `Content-Type: application/json` on management mutations. Off by default because the query-string form of the management API sends no body. It also rejects a state-changing request that legitimately carries no JSON body (for example `DELETE /models/{m}`, a query-string `PUT /models/{m}?min_worker=2`, or a multipart console upload), so enable it only where every management mutation sends a JSON body. |
| management_host_check                 | boolean | `true` (`false` when `SAGEMAKER_MULTI_MODEL=true`) | Restrict the `Host` header on every request to the management API, the management-console API routes (`/console/api/*`) and the plugin listing route (`/plugins`), for all methods and regardless of whether the request carries a browser marker. Loopback names (`localhost`), IP literals (IPv4 and IPv6, any address) and the host names of the configured `management_address` / `inference_address` are accepted; any other host name, or a missing `Host` header, is rejected with `403`. A deployment reached by a DNS name (a Kubernetes or compose service name, an EC2 private DNS name, or a monitoring scraper of `/metrics`) must list that name in `management_allowed_hosts` or those requests get `403`. Inference routes (`/ping`, `/invocations`, `/predictions/*`, `/models/{m}/invoke`, `/v1/chat/completions`, ...) are never inspected on a connector that also serves inference. The default is `true`, except `false` when the environment variable `SAGEMAKER_MULTI_MODEL` equals `true` (a SageMaker multi-model endpoint container, whose management routes are called by the hosting platform and are not reachable from a browser); an explicitly set value (here or via `SERVING_MANAGEMENT_HOST_CHECK`) always wins. |
| management_allowed_hosts              | string  | empty             | Comma separated list of extra host names (for example `console.example.com`) accepted by the `Host` header check in addition to loopback, IP literals and the configured server addresses. Set this when the management API is reached through a DNS name.               |

### Per model settings

There two type of model settings, `options` and `arguments`. options are used at model loading time,
arguments are used by `Translator` for pre/post processing.

You can provide extra settings with environment variable, prefix with `OPTION_` for options and `ARGS_`
for arguments. See: [model configurations](configurations_model.md) for more details.

**Note:** per model environment will NOT override values in `serving.properties`.

### Worker response-code health / circuit breaker (Python engine)

By default a Python worker is only marked failed when its process or socket dies. A worker that is
alive but returns an application error code (for example HTTP 424 on a `BrokenProcessPool`) on every
request is not detected. The following **optional, default-off** settings add per-worker response-code
health tracking. Each can be set as an environment variable (shown) or as the equivalent lower-cased
model property in `serving.properties` (`worker_error_threshold`, `worker_error_window_seconds`,
`worker_error_action`, `worker_error_metric`); the model property takes precedence, mirroring
`SERVING_RETRY_THRESHOLD` / `retry_threshold`.

| Key                                 | Type | Default | Description                                                                                                                                                                                                                                                                                             |
|-------------------------------------|------|---------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| SERVING_WORKER_ERROR_THRESHOLD      | int  | 0       | Number of non-200 responses (code >= 300, e.g. 424 / 5xx) a single worker may return within the window before the circuit breaker fires. `0` (default) disables the breaker action entirely — behavior is unchanged.                                                                                       |
| SERVING_WORKER_ERROR_WINDOW_SECONDS | int  | 60      | Length of the sliding window over which errors are counted.                                                                                                                                                                                                                                             |
| SERVING_WORKER_ERROR_ACTION         | str  | fail    | Action when the breaker trips. `fail`: increment the existing `failed` counter so `ModelInfo.getStatus` reacts (respecting `SERVING_RETRY_THRESHOLD` / `SERVING_FAIL_FAST` / `SERVING_HEALTH_CHECK_OVERRIDE`), leaving the worker running. `restart`: additionally tear down and asynchronously restart the worker. |
| SERVING_WORKER_ERROR_METRIC         | bool | false   | Emit a per-worker `WorkerResponseError` / `WorkerResponseErrorWindow` metric on each non-200 response, even when the breaker action is disabled (`threshold=0`). This is the lowest-risk first step: turn it on to alarm on worker error rate without changing routing/health behavior.                     |

When enabled, the tracking hook lives in `PyProcess.predictStandard`, so it covers both the standard
predict path and the rolling-batch path (rolling batches flow through `predictStandard`). The async
engine path is not yet covered.

## Appendix

### How to configure logging

#### Option 1: enable debug log:

```
export SERVING_OPTS="-Dai.djl.logging.level=debug"
```

#### Option 2: use your log4j2.xml

```
export DEFAULT_JVM_OPTS="-Dlog4j.configurationFile=/MY_CONF/log4j2.xml
```

DJLServing provides a few built-in `log4j2-XXX.xml` files in DJLServing containers.
Use the following environment variable to print HTTP access log to console:

```
export DEFAULT_JVM_OPTS="-Dlog4j.configurationFile=/usr/local/djl-serving-0.28.0/conf/log4j2-access.xml
```

Use the following environment variable to print both access log, server metrics and model metrics to console:

```
export DEFAULT_JVM_OPTS="-Dlog4j.configurationFile=/usr/local/djl-serving-0.28.0/conf/log4j2-console.xml
```

