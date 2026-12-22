# Custom providers

There are two ways to add a provider, depending on whether it speaks a protocol
pidrei already implements. Use the smallest one that works.

| Requirement | Use |
|-------------|-----|
| Models behind an API pidrei implements | `models.json` |
| Change an existing provider's endpoint or headers | `models.json`, or a by-name registration |
| Discover models from a live service | An extension provider with a model refresh |
| A `/login` flow | An extension provider with OAuth auth |
| A wire protocol pidrei does not implement | An extension provider with its own stream |

## By configuration

If the endpoint is OpenAI- or Anthropic-compatible, no code is needed — add it
to `models.json`:

```jsonc
{
  "providers": {
    "my-gateway": {
      "name": "My Gateway",
      "baseUrl": "https://gateway.internal/v1",
      "api": "openai-completions",
      "apiKey": "$GATEWAY_API_KEY",
      "models": [{ "id": "big-model", "contextWindow": 128000 }]
    }
  }
}
```

See [models.md](models.md) for every field. This covers most cases: the majority
of third-party endpoints are OpenAI-compatible.

## From an extension

For a provider with its own wire format, its own auth flow, or a dynamic model
list, register it from an [extension](extensions.md). It follows the same
loading, trust, reload and error rules as any extension, and it runs in
pidrei's process with access to credentials, prompts, tool definitions and
responses — treat it as trusted code, and never log tokens, authorization
headers or provider payloads.

```python
from pidrei_ai.registry import create_provider


async def extension(pi):
    provider = create_provider(
        id="my-provider",
        name="My Provider",
        base_url="https://api.example.com",
        auth=...,
        models=[...],
        api=...,
    )
    pi.register_provider(provider)
```

`create_provider` takes:

| Argument | Purpose |
|----------|---------|
| `id` | Provider id, used everywhere else |
| `name` | Display name |
| `base_url` | API root |
| `headers` | Static headers |
| `auth` | A `ProviderAuth` describing how credentials are obtained |
| `models` | Static model list: chat `Model`s, plus any `ImageModel`s and `ClassifierModel`s |
| `fetch_models` | Async callable returning models of any type, for dynamic catalogs |
| `filter_models` | Narrow the chat models based on the resolved credential |
| `filter_all_models` | The same across every model type |
| `api` | The chat wire implementation |
| `images` | Image-generation implementations keyed by image model `api` |
| `classifiers` | Classifier implementations keyed by classifier model `api` |

A provider needs at least one of `api`, `images` or `classifiers`.

`pi.register_provider(name, config)` is the by-name form, taking the same
camelCase config shape `models.json` uses (plus `oauth`, `refreshModels`,
`streamSimple`, `images` and `classifiers`). Prefer a complete provider for
anything beyond static endpoint and model metadata; `models.json` overrides
still compose on top of either form. A by-name registration with only
`baseUrl` or `headers` keeps the provider's built-in models of every
operation; one with `models` replaces the provider's models across chat,
image and classifier operations. A definition without `type` is a chat model;
image and classifier models name theirs. Their implementations come from
`images` and `classifiers`, keyed by `api`; a model on a built-in image or
classifier API, such as `typesafe-system-one`, works without one. A model on a
built-in API of another type is rejected.

### Redirect an existing provider

Register only the fields that should change. This keeps the provider's
built-in catalog, authentication, API implementation and compatibility
settings:

```python
async def extension(pi):
    pi.register_provider(
        "anthropic",
        {
            "baseUrl": "https://gateway.example.com/anthropic",
            "headers": {"X-Gateway-Key": "$GATEWAY_API_KEY"},
        },
    )
```

Use this form for a proxy or gateway that keeps the upstream protocol. Don't
copy the built-in model list into the extension: that turns a small endpoint
override into a catalog replacement that can drift.

### Register a compatible endpoint

When a service implements a supported protocol but has its own model catalog,
register the endpoint and only the models the service actually exposes:

```python
async def extension(pi):
    pi.register_provider(
        "acme",
        {
            "name": "Acme AI",
            "baseUrl": "https://api.acme.example/v1",
            "apiKey": "$ACME_API_KEY",
            "api": "openai-completions",
            "models": [
                {
                    "type": "chat",
                    "id": "acme-chat",
                    "name": "Acme Chat",
                    "reasoning": False,
                    "input": ["text"],
                    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                    "contextWindow": 128000,
                    "maxTokens": 8192,
                },
            ],
        },
    )
```

Prefer `models.json` for this case when no extension code is needed. Use an
extension when registration depends on runtime discovery, custom
authentication, or code shared with other extension features.

### Register mixed-operation models

An omitted `type` means `"chat"`; image and classifier models need an
explicit `type`, and an implementation keyed by their `api` in `images` and
`classifiers` unless the API is a built-in one. A mixed-operation provider
registers them together:

```python
async def generate_images(model, context, options=None): ...
async def classify(model, context, options=None): ...


pi.register_provider(
    "media-tools",
    {
        "apiKey": "$MEDIA_TOOLS_API_KEY",
        "models": [
            {
                "type": "image",
                "id": "image-v1",
                "name": "Image V1",
                "api": "media-images",
                "baseUrl": "https://media.example.com/v1",
                "input": ["text"],
                "output": ["image"],
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            },
            {
                "type": "classifier",
                "id": "classifier-v1",
                "name": "Classifier V1",
                "api": "media-classifier",
                "baseUrl": "https://media.example.com/v1",
                "input": ["text"],
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                "contextWindow": 64000,
            },
        ],
        "images": {"media-images": SimpleNamespace(generate_images=generate_images)},
        "classifiers": {"media-classifier": SimpleNamespace(classify=classify)},
    },
)
```

Model-level `baseUrl` values take precedence over the provider endpoint. Equal
model IDs in different operations stay distinct, including their
model-specific headers.

Registrations made while extensions are still loading are queued and applied
once the model registry exists, so an extension can register from its factory
without deferring to an event, and those providers are visible to startup
model selection and `--list-models`. Calls made later take effect
immediately. `pi.unregister_provider(name)` removes the registration and
restores any built-in behavior it replaced.

## Model refresh

`fetch_models` is for catalogs that come from a live service. It receives a
`RefreshModelsContext` and returns the current model list, which pidrei
merges over the static `models` by type and id (dropping models of types it
does not know) and persists in `models-store.json`, so
the last snapshot is restored at the next startup even offline. It is not
called when `context.allow_network` is false; pass `context.cancel` into
blocking I/O so a refresh can be cancelled. A provider that must not persist
its list (a local server's loaded models, say) implements `refresh_models`
itself and publishes only an in-memory `update` through `context.publish`.

The by-name form's `refreshModels` is async and returns camelCase model
definitions of any type, which replace that registration's models.

Set a model's `prompt_cache` (`promptCache` in the by-name form) only when you
know the provider's cache lifetime; without it that model is never
cache-warmed. Likewise set `compat` switches only for differences verified
against the real server.

Set `rank` and `label` when a catalog lists the same model more than once, or
lists entries users rarely want. `/model` and `/scoped-models` show `label`
next to the model ID, and model search matches it. A higher `rank` (default 0)
moves the model below similar search matches, while a clearly better match
still wins. `--list-models` sorts by rank within each provider, and a fuzzy
`--model` pattern that matches several models picks the lowest rank first.

`rank` is one scale across all providers, not an order within your provider:
search and `--model` compare it between models of different providers. A model
with rank 1 sorts below similar matches from every provider that leaves `rank`
unset, and a fuzzy `--model` pattern without a provider prefix picks it only
when no lower-ranked model matches. Give a rank only to entries that are second
choices for everyone, such as duplicates and helper models.

## Authentication

`ProviderAuth` describes what a credential is and how to obtain it — an API key
read from an environment variable, or an OAuth flow. In the by-name form,
`apiKey` and `headers` values use the `models.json` syntax — `$NAME`, a leading
`!command`, `$$` and `$!` escapes (see [models.md](models.md#keys-and-headers)).

An OAuth provider appears in `/login` once registered. Its flow is UI-neutral:
it receives callbacks to open an authorization URL, show a device code, report
progress, prompt for input or offer a choice of login methods, so it works in
whatever interface is active. Honor the interaction's cancel token during
network requests. `pidrei_ai.auth.oauth` has the built-in flows to read as
prior art.

Press Enter (`tui.select.confirm`) to open the device-login URL and copy the
code, or log in manually. Providers can disable either action with
`open_browser_on_confirm: False` or `copy_code_on_confirm: False` in the
`on_device_code` info or native `AuthEvent` notifications.

Credentials are stored in `~/.pidrei/agent/auth.json` at mode `0600` and
refreshed automatically when they expire.

## Streaming

Reuse one of pidrei-ai's API implementations whenever the protocol matches:
pass `anthropic_messages_api()`, `openai_completions_api()`,
`openai_responses_api()`, `google_generative_ai_api()`, `google_vertex_api()`,
`azure_openai_responses_api()`, `mistral_conversations_api()` or
`bedrock_converse_stream_api()` (each from `pidrei_ai.api.<name>_lazy`) as
`api`. The provider still owns auth, base URL, headers, filtering and
discovery, while message conversion, tool handling, usage, cancellation and
compatibility behavior stay the built-in ones.

### Request transport

Every built-in HTTP implementation sends its requests through the `fetch`
request option, so a provider that reuses one can intercept the exchange
without reimplementing the protocol. The callable receives the prepared
`pidrei_http.http.Request` (final URL, method, headers and serialized body,
after the implementation's own conversions) and the provider-scoped `env`,
and returns a `pidrei_http.http.Response`. It runs once per attempt, so
retries go through it too, and whatever it returns is handled as a response:
a non-2xx status is interpreted, retried or reported exactly as one from the
network would be.

```python
from pidrei_http import http


async def logging_fetch(request, *, env=None):
    print(request.method, request.url, request.headers.get("content-length"))
    return await http.default_fetch(request, env=env)
```

`http.default_fetch` is the normal transport (the pooled client, honoring
proxy settings in `env`); forward `env` when delegating so a scoped proxy
override still applies. To send a different body, build a new request rather
than editing the prepared one, as its `content-length` and `host` headers are
already set: `http.Request(request.method, request.url, headers=..., json=...,
timeout=request.timeout)`. A fetch may also answer without the network by
returning `http.Response(status, headers=..., json=...)` or a response with a
streaming body; the implementation closes whatever response it receives. A
wrapper that reuses a built-in implementation sets the option on the options
it forwards. WebSocket transports ignore it, and the Google Vertex
implementation's ADC token requests do not go through it. The Amazon Bedrock
implementation is the exception: it cannot send through `fetch`, so a custom
one ends the stream with an error before any request is sent.

Write your own stream only when none fits, and study `pidrei_ai/api/` first.
The context it receives is a normalized transcript: read the system prompt and
tools with `get_current_system_prompt(context.messages)` and
`get_current_tools(context.messages)` from `pidrei_ai.utils.transcript`, and
call `collapse_system_messages(context)` if the model cannot take system
messages mid-conversation. A stream must:

1. Build an assistant message with provider, model, timestamp, content and
   zeroed usage.
2. Emit one `start` event once request setup succeeds (setup failures may go
   straight to `error`), then balanced text, thinking and tool-call events,
   updating the message before each event that exposes it. Tool-call
   arguments must be parsed by `toolcall_end`.
3. Finish with usage, cost and a concrete stop reason, then exactly one
   terminal `done` or `error` event; cancellation becomes an aborted result.
   Error and aborted messages need an `error_message`.
4. Call `options.on_payload` before sending (using any replacement payload it
   returns) and `options.on_response` before consuming the response body,
   await `options.on_provider_stream_event(provider_event, model)` (when set)
   for each parsed provider event before normalizing it, pass through
   `options.cancel` and `options.env`, and send through `options.fetch` when
   it is set. Extensions' request hooks and stream observers depend on these.

## Context overflow

pidrei compacts and retries when a request fails with a recognized overflow
error. If your service words it differently, rewrite only that provider's
overflow errors from a `message_end` handler in the same extension, prefixing
`error_message` with `context_length_exceeded`. Never rewrite rate limits or
transient failures — those take the normal retry path.

## Attribution headers

pidrei identifies itself to providers that credit the calling application
(OpenRouter's leaderboard, NVIDIA's billing origin, OpenCode's client name).
They are recognized by provider name or by base URL, so a custom provider
whose `base_url` points at one of them gets the same headers. Any other
custom provider gets no attribution headers unless it adds its own via
`headers`.

## Testing

`pidrei --list-models` shows whether a provider loaded and which models it
offers. `/model` does the same interactively. A provider that raises during
registration is reported as a diagnostic and skipped, leaving the rest working.

Beyond a few manual prompts, cover plain and empty responses, tool calls and
results, images if supported, usage and cost, abort, context overflow,
malformed or partial streams, Unicode boundaries, switching providers
mid-session, and auth refresh and cancellation; pidrei-ai's provider tests
show the behavior expected of built-in providers. `/reload` picks up changes
to a provider extension in a running session.
