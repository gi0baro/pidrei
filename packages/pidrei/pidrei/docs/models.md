# Custom models

`~/.pidrei/agent/models.json` adds providers and models, or overrides fields on
built-in ones. pidrei reads it at startup and again each time `/model` opens, so
edits apply without a restart; it never writes the file, so it is yours to
hand-edit. `//` and `/* */` comments are allowed.

Use it when an endpoint speaks an API pidrei already implements — Ollama, LM
Studio, vLLM, SGLang, most proxies. A provider with its own protocol or login
flow needs an extension instead: see [custom-provider.md](custom-provider.md).

Built-in providers start from the bundled catalog and may overlay newer catalog
data fetched from pi.dev. The cached overlay keeps working offline;
`pidrei update --models` forces a refresh.

Keys are camelCase because they are the same shape as the upstream catalog
(models.dev and pi's), so definitions copy across between the two projects
unchanged.

## Shape

```jsonc
{
  "$schema": "https://raw.githubusercontent.com/gi0baro/pidrei/master/packages/pidrei/pidrei/schemas/models.schema.json",
  "providers": {
    "my-provider": {
      "name": "My Provider",
      "baseUrl": "https://api.example.com/v1",
      "api": "openai-completions",
      "apiKey": "sk-...",           // prefer an env var or /login
      "headers": { "X-Extra": "1" },
      "models": [
        {
          "id": "my-model-large",
          "name": "My Model (large)",
          "reasoning": true,
          "input": ["text", "image"],
          "contextWindow": 200000,
          "maxTokens": 8192,
          "cost": { "input": 3.0, "output": 15.0, "cacheRead": 0.3, "cacheWrite": 3.75 }
        }
      ]
    }
  }
}
```

Only `providers` is required at the top level, and only `id` is required on a
model. [Models configuration](models-configuration.md) lists every field.

## Provider fields

| Field | Meaning |
|-------|---------|
| `name` | Display name |
| `baseUrl` | API root |
| `api` | Wire protocol its chat models speak (see below) |
| `apiKey` | Key, `$NAME` reference or `!command` (see below) |
| `headers` | Extra headers on every request; values resolve like `apiKey` |
| `authHeader` | Send the key as `Authorization` rather than the API's default |
| `compat` | Compatibility switches for near-compliant endpoints |
| `models` | Model definitions |
| `modelOverrides` | Patch fields on chat models that already exist |
| `imageModelOverrides`, `classifierModelOverrides` | The same for image and decision models |

`api` picks the wire format, not the vendor: `openai-completions`,
`openai-responses`, `anthropic-messages`, `google-generative-ai` and the other
adapters pidrei implements. Most third-party endpoints are
`openai-completions`.

Set `compat` switches only for differences you have verified in the
endpoint's requests or responses, not because it advertises OpenAI or
Anthropic compatibility.

## Keys and headers

`apiKey` and `headers` values resolve the same way:

- `$NAME` or `${NAME}` interpolates an environment variable, also inside a
  larger string (`${PREFIX}_suffix`). A missing variable leaves the value
  unresolved.
- A leading `!` runs the rest as a shell command and uses its stdout. Commands
  run at request time and pidrei does not cache them; wrap a slow or
  rate-limited helper in your own caching script.
- `$$` is a literal `$` and `$!` a literal `!`. Anything else is a literal —
  `MY_API_KEY` without `$` is the key itself.

A model whose provider has no usable credential still loads but is hidden from
`/model` and `--list-models`, so keyless local servers need a placeholder key
(`"apiKey": "ollama"`) or a `/login` entry. The availability check only looks
for configuration; it never runs `!command` values.

When several sources exist, `--api-key` wins, then the credential `/login`
stored in `auth.json`, then `apiKey` from this file, then the provider's
environment variables or ambient cloud credentials.

## Model fields

| Field | Meaning |
|-------|---------|
| `type` | `chat` (default), `classifier` or `image` (see [Declare decision and image models](#declare-decision-and-image-models)) |
| `id` | Model id sent to the API — **required** |
| `name` | Display name |
| `reasoning` | Whether the model supports reasoning |
| `thinkingLevelMap` | Map pidrei's levels onto the API's own values |
| `input` | Modalities: `text`, `image`, `audio` |
| `contextWindow` | Total context in tokens |
| `maxTokens` | Maximum output tokens |
| `cost` | `input` / `output` / `cacheRead` / `cacheWrite` per million tokens, and optional `tiers` |
| `inputLimits` | Request limits and image preprocessing for this model (see below) |
| `promptCache` | Best-effort prompt cache lifetime in seconds per retention tier (see below) |
| `samplingParams` | Free-form sampling parameters merged into the request body (see below) |
| `samplingParamsByThinkingLevel` | `samplingParams` overrides per thinking level (see below) |
| `headers` | Extra headers for this model only |
| `compat` | Per-model compatibility switches |

## Image input limits

`inputLimits.images.resize` configures how new images are encoded before they
enter conversation history:

```jsonc
{
  "id": "vision-model",
  "input": ["text", "image"],
  "inputLimits": {
    "images": { "resize": { "maxWidth": 1568, "maxHeight": 1568, "maxBytes": 524288, "jpegQuality": 75 } }
  }
}
```

`maxBytes` is the maximum base64-encoded payload size. Omitted fields keep the
conservative defaults (2000×2000, 4.5 MiB encoded, JPEG quality 80). The
selected model's profile applies to `@file` attachments, the `read` tool and
images returned by tools; images are encoded once, so switching models does
not rewrite history. `images.autoResize` in settings disables resizing. A
`modelOverrides` entry deep-merges `inputLimits`. The catalog may also record
`maxRequestBytes`, `images.maxPerMessage` and `images.maxPerRequest`; pidrei
does not yet rewrite or reject history based on them.

## Prompt cache lifetimes

`promptCache` states how long the provider keeps a prompt cache entry alive
for each retention tier pidrei can request (`short` is the default tier;
`long` is used when `PIDREI_CACHE_RETENTION=long`). Values are seconds and are
estimates: providers publish ranges, so pick the conservative end.

```jsonc
{ "id": "claude-sonnet-5", "promptCache": { "short": 300, "long": 3600 } }
```

Cache warming (the `cacheWarming` setting: `"off"`, `"streaming"`, which warms
only during agent runs, or `"idle"` — the default — which also warms for up to
30 minutes between runs; also in `/settings`) re-sends the last request with a
one-token output budget shortly before the entry expires, when the expected
avoided cache-miss cost outweighs the refresh. A model without a lifetime for
the tier a request used is never warmed. The built-in catalog fills this in
for direct Anthropic and for the Claude models of GitHub Copilot; a
`promptCache` override opts in a proxy whose backing cache you know (merged
per tier).

## Mapping thinking levels

Use `thinkingLevelMap` to choose which thinking levels `/thinking` offers and
which provider value pidrei sends for each:

```jsonc
{
  "id": "reasoning-model",
  "reasoning": true,
  "thinkingLevelMap": { "minimal": null, "xhigh": "xhigh", "max": "max" }
}
```

A string is sent to the provider as the effort value, and `null` hides the
level. Levels left out use the provider's default value for `off` through
`high`. `xhigh` and `max` are opt-in: pidrei offers them only when the map
gives them a string, which must be a value the provider accepts. Set the map
in `models.json`, on a custom model or in a `modelOverrides` entry for a
built-in model, not in `settings.json`.

## Sampling by thinking level

OpenAI-compatible APIs support free-form `samplingParams` model defaults and
`samplingParamsByThinkingLevel` overrides. The latter uses pidrei's
thinking-level keys (`off`, `minimal`, `low`, `medium`, `high`, `xhigh`, and
`max`), not provider values from `thinkingLevelMap`:

```jsonc
{
  "id": "qwen-thinking-model",
  "reasoning": true,
  "samplingParams": { "temperature": 1.0, "top_p": 0.95 },
  "samplingParamsByThinkingLevel": {
    "off": { "temperature": 0.7, "top_p": 0.8 },
    "high": { "top_k": 20 }
  }
}
```

pidrei first clamps unsupported thinking levels, then merges model
`samplingParams`, the effective level's override, and request-level
`samplingParams` in that order. Later values win per key. Missing levels
inherit the model defaults. `modelOverrides` merges per-level entries per key
with the base model. These fields apply only to `openai-completions`,
`openai-responses`, and `azure-openai-responses`; other APIs ignore them.

## Overriding a built-in model

A `models` entry whose type and `id` match an existing model on that provider
replaces it; a new one is added alongside the built-in list. To change a few
fields instead, `modelOverrides` patches chat models without redefining them,
and `imageModelOverrides` and `classifierModelOverrides` patch
[image and decision models](#declare-decision-and-image-models). They apply to
built-in, custom and extension-registered models; unknown ids are ignored.
Override `headers` win over those of the model.

```jsonc
{
  "providers": {
    "anthropic": {
      "modelOverrides": {
        "claude-sonnet-4-5": { "maxTokens": 16384 }
      }
    }
  }
}
```

To route a built-in provider through a proxy, set only its `baseUrl`. Its
models and authentication stay unchanged:

```jsonc
{
  "providers": {
    "anthropic": { "baseUrl": "https://proxy.example.com/v1" }
  }
}
```

## Tiered pricing

```jsonc
"cost": {
  "input": 1.25,
  "output": 10.0,
  "tiers": [
    { "inputTokensAbove": 200000, "input": 2.5, "output": 15.0 }
  ]
}
```

<a id="classifier-models"></a>

## Decision models

Decision models (listed in pidrei's API under the `classifier` model type) do
not chat. They answer typed questions about JSON state: pick one of several
choices, answer yes or no, or give a score, each with probabilities. pidrei
includes TypeSafe's Jev model from these providers, Cloudflare's Clef, Clef
Flash, and Clef Omni models from Workers AI and OpenRouter, Clef 2 from
Workers AI, OpenAI's GPT-6 Luna through the
[Decisions API](https://developers.openai.com/api/docs/guides/decisions),
GPT-6 Luna Decisions and Microsoft-Decision-1 through GitHub Copilot, Gemini
Decision 1 and GPT-6 Luna Decision through OpenCode Zen and Go, and Baseten's
bison-1, groundhog-1, elephant-1, mammoth-1, and joey-1:

| Provider | Model IDs | Authentication |
|---|---|---|
| `typesafe` | `jev-latest` | `TYPESAFE_API_KEY` |
| `openrouter` | `typesafe/jev-1.13`, `typesafe/jev-1.14`, `~typesafe/jev-latest`, `cloudflare/clef`, `cloudflare/clef-flash`, `cloudflare/clef-omni` | `OPENROUTER_API_KEY` or `/login` |
| `cloudflare-workers-ai` | `typesafe/jev`, `typesafe/jev-1.14.0`, `@cf/cloudflare/clef-2`, `@cf/cloudflare/clef`, `@cf/cloudflare/clef-flash`, `@cf/cloudflare/clef-omni` | `CLOUDFLARE_API_KEY` and `CLOUDFLARE_ACCOUNT_ID` |
| `vercel-ai-gateway` | `typesafe-ai/jev` | `AI_GATEWAY_API_KEY` |
| `opencode` | `jev-1.13`, `jev-1.13-free`, `jev-1.14`, `gemini-decision-1`, `gpt-6-luna-decision` | `OPENCODE_API_KEY` |
| `opencode-go` | `jev-1.14`, `gemini-decision-1`, `gpt-6-luna-decision` | `OPENCODE_API_KEY` |
| `openai` | `gpt-6-luna` | `OPENAI_API_KEY` |
| `baseten` | `decision-models/baseten-bison-latest`, `decision-models/baseten-groundhog-latest`, `decision-models/baseten-elephant-9b-latest`, `decision-models/baseten-mammoth-27b-latest`, `decision-models/baseten-joey-2b-latest` | `BASETEN_API_KEY` |
| `github-copilot` | `gpt-6-luna-decisions`, `microsoft-decision-1` | `COPILOT_GITHUB_TOKEN` or `/login` |

OpenAI's Decisions API needs an API key. Sign in with ChatGPT credentials do
not work with it, so `gpt-6-luna` is not listed as available while `openai` is
logged in through `/login`, even when `OPENAI_API_KEY` is set; log out of
`openai` to use the key. The API rejects inputs above 922K tokens, but requests
that run longer than about five seconds, currently above roughly 600K input
tokens, fail with a gateway timeout.

Which GitHub Copilot decision models an account can use depends on its plan:
Microsoft-Decision-1 is limited to Business and Enterprise, and organizations
can turn models off. With `/login`, pidrei lists only the decision models in
the account's Copilot model catalog. With `COPILOT_GITHUB_TOKEN` it lists
both.

Decision models do not appear in `/model`. The model reaches them through
the [`codemode`](cli.md#enable-codemode) tool, which is off unless an MCP server turned it on. Enable
it with `"defaultTools": ["+codemode"]` in
[settings](configuration.md#agent-directory).
Scripts then list decision models with
`models.get_available_of_type("classifier")` and call
`models.classify(model, {"state": ..., "questions": ...})`:

```python
jev = await models.get_model_of_type("classifier", "typesafe", "jev-latest")
assert jev is not None
result = await models.classify(
    jev,
    {
        "state": {"message": "The change works, thanks."},
        "questions": {
            "approved": {
                "type": "bool",
                "instructions": "Does the user approve of the result?",
                "criteria": {"true": "Approval", "false": "No approval"},
            },
        },
    },
)
result["answers"]
```

[Codemode](codemode.md#classify) describes the question and answer types.

Decision models whose `input` includes `"image"` also judge images passed in
`images`; other decision models return an error for them. Image input works
with GPT-6 Luna, with Jev from `typesafe` and `cloudflare-workers-ai`, with Clef
from `cloudflare-workers-ai`, with the Baseten models, and with the OpenRouter
models whose catalog lists image input. Jev takes PNG and JPEG images, and image input is experimental on
TypeSafe's own API. Clef takes PNG, JPEG, and WebP images, at most 32 per
request for Clef 2 and four for the other Clef models. Jev from
`vercel-ai-gateway` and `opencode` takes text only.

Each System One service takes images in its own request format, set by the
model's `compat.imageInput`. Built-in models set it, so overriding a provider's
`baseUrl` keeps it. A custom provider that proxies another service's
decision models sets it in its provider-level `compat` in `models.json` (see
[System One compatibility](models-configuration.md#typesafe-system-one)).
OpenRouter in particular answers requests in TypeSafe's format without an error
but drops the images.

When the service reports token counts, as all System One services do,
`result["usage"]` carries them with their cost. pidrei adds the usage of a
script's `classify()` calls to the `codemode` tool result, so it counts toward
the session cost in the footer and `/session`. The cost uses the model's
catalog price; models without one, such as TypeSafe's direct `jev-latest`,
report tokens at no cost.

From the SDK, list classifier models with
`model_runtime.get_available_of_type("classifier")` and call
`model_runtime.classify(model, ClassifierContext(state=..., questions=...))`.

Extensions call decision models through `ctx.model_registry.classify()`, without
codemode, and find them with
`ctx.model_registry.find_of_type("classifier", provider, id)`.
[Virtual models](virtual-models.md#route-requests) can use them to route
requests; see the `jev_router.py` example.

Image models, such as OpenRouter's `google/gemini-2.5-flash-image`, generate
images from a prompt and optional input images. Like decision models, they
do not appear in `/model`; the model reaches them through the
[`codemode`](cli.md#enable-codemode) tool. Scripts list them with
`models.get_available_of_type("image")` and call
`models.generate_images(model, {"input": ...}, aspect_ratio=None, size=None)`.
The result's `output` holds base64 image blocks, which `image()` attaches to
the `codemode` result so the model sees them:

```python
painter = await models.get_model_of_type("image", "openrouter", "google/gemini-2.5-flash-image")
assert painter is not None
result = await models.generate_images(
    painter,
    {"input": [{"type": "text", "text": "A red fox in the snow, watercolor"}]},
    aspect_ratio="16:9",
    size="2K",
)
if result["stopReason"] != "stop":
    text(result.get("errorMessage"))
    exit()
for block in result["output"]:
    if block["type"] == "image":
        image(block)
```

`input` can also contain `{"type": "image", "data": ..., "mimeType": ...}`
blocks to edit or use as references. pidrei adds the usage of a script's image
calls to the `codemode` tool result, like classifier calls. Generated images
are not saved to disk. [Codemode](codemode.md#generate-images) describes the
full API.

Extensions generate images through
`ctx.model_registry.generate_images(model, ImagesContext(input=...))`, without
codemode.

## Declare decision and image models

A `models` entry with `"type": "classifier"` declares a decision model, and one
with `"type": "image"` an image model. Such an entry needs its own `api` (the
provider-level `api` applies to chat models) and a base URL, its own or the
provider's. An entry that replaces the provider's model of the same type and
`id` keeps that model's `api` and base URL when it sets none. A chat model and a
decision model may share an `id`, as when one server serves the same weights for
both:

```jsonc
{
  "providers": {
    "home": {
      "baseUrl": "http://localhost:4000/v1",
      "api": "openai-completions",
      "apiKey": "home",
      "models": [
        { "id": "gemma4" },
        { "type": "classifier", "id": "gemma4", "api": "typesafe-system-one", "contextWindow": 32768 }
      ]
    }
  }
}
```

pidrei versions before 1.11.0.0 ignore `type`: they read the second entry as a
chat model, which replaces the first one.

Every built-in decision and image API works on any provider:

| Type | Built-in APIs |
|---|---|
| `classifier` | `typesafe-system-one`, `cloudflare-workers-ai-system-one`, `openai-decisions` |
| `image` | `openrouter-images`, `openrouter-chat-images` |

A provider's own implementation of an API takes precedence, such as
Cloudflare's, which fills in the account ID. An entry on a built-in API of
another model type is rejected, such as an entry without `type` on
`typesafe-system-one`.

`modelOverrides` changes chat models only. `imageModelOverrides` and
`classifierModelOverrides` change image and decision models, so a chat model and
an image model with the same `id`, such as OpenRouter's
`google/gemini-3-pro-image`, can each be changed:

```jsonc
{
  "providers": {
    "typesafe": {
      "classifierModelOverrides": {
        "jev-latest": { "name": "Jev", "inputLimits": { "images": { "maxPerRequest": 2 } } }
      }
    }
  }
}
```

## Validating

A malformed `models.json` does not stop pidrei — it reports the failing path at
startup and continues without your custom entries. `/model` lists the models
that loaded and have usable auth; `--list-models` prints the same from the
command line.
