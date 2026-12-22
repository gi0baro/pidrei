"""Mirror of pi coding-agent src/core/model-config.ts.

Immutable, credential-blind models.json snapshot. Provider configs stay in
their raw camelCase dict shape (pi keeps the frozen TypeBox-validated JS
objects); the composer converts to typed models at composition time.

pi validates with TypeBox; here the equivalent JSON Schema runs through
`jsonschema`. Validation-error *text* differs from TypeBox's; the message
frame ("Invalid models.json schema:\\n... \\n\\nFile: path") is preserved.
"""

import copy
import json
from typing import Any

import jsonschema
from tonio.colored import fs

from pidrei_ai.providers.compat_schema import PROVIDER_COMPAT_SCHEMA, SYSTEM_ONE_COMPAT_SCHEMA
from pidrei_ai.providers.model_schema import (
    MODEL_COST_SCHEMA,
    MODEL_INPUT_LIMITS_SCHEMA,
    MODEL_INPUT_MODALITY_SCHEMA,
    MODEL_PROMPT_CACHE_SCHEMA,
    THINKING_LEVEL_MAP_SCHEMA,
)

from ..utils.json_util import strip_json_comments
from ..utils.paths import normalize_path
from ..utils.text import strip_bom


def _non_empty_string(description: str) -> dict[str, Any]:
    return {"type": "string", "minLength": 1, "description": description}


_SAMPLING_PARAMS = {"type": "object", "additionalProperties": {}}
_SAMPLING_PARAMS_BY_THINKING_LEVEL = {
    "type": "object",
    "properties": dict.fromkeys(("off", "minimal", "low", "medium", "high", "xhigh", "max"), _SAMPLING_PARAMS),
    "description": "samplingParams per thinking level, merged over samplingParams.",
}

_SAMPLING_PARAMS_FIELD = {
    **_SAMPLING_PARAMS,
    "description": "Fields merged into every request body. Applies only to OpenAI-compatible APIs.",
}
_HEADERS = {
    "type": "object",
    "additionalProperties": {"type": "string"},
    "description": "Request headers. Values resolve like apiKey.",
}

# Model fields shared by models entries and modelOverrides entries. Defaults apply only to models entries.
_MODEL_FIELD_DESCRIPTIONS = {
    "name": "Display name, also matched by --model patterns.",
    "reasoning": "Whether the model supports thinking.",
    "contextWindow": "Context window in tokens.",
    "maxTokens": "Maximum output tokens.",
    "output": 'Output modalities. Must include "image"; "text" means the model can also return text.',
}

_INPUT_MODALITIES = {"type": "array", "items": MODEL_INPUT_MODALITY_SCHEMA}

# An image model's output modalities.
_OUTPUT_MODALITIES = {
    "type": "array",
    "items": {"anyOf": [{"type": "string", "const": "text"}, {"type": "string", "const": "image"}]},
    "contains": {"type": "string", "const": "image"},
    "description": _MODEL_FIELD_DESCRIPTIONS["output"],
}

# The ID and name every models entry has, listed before its api.
_MODEL_IDENTITY_FIELDS = {
    "id": _non_empty_string("Model ID sent to the API."),
    "name": _non_empty_string(_MODEL_FIELD_DESCRIPTIONS["name"]),
}

# The other fields every models entry has, whatever its type.
_MODEL_DEFINITION_FIELDS = {
    "baseUrl": _non_empty_string("Overrides the provider baseUrl."),
    "input": {**_INPUT_MODALITIES, "default": ["text"]},
    "inputLimits": MODEL_INPUT_LIMITS_SCHEMA,
    "cost": MODEL_COST_SCHEMA,
    "headers": _HEADERS,
}

# The api of image and classifier entries: the provider api describes its chat models.
_NON_CHAT_API = _non_empty_string(
    "API for this model. Required unless the entry replaces the provider's model of the same type and ID, whose api "
    "it then keeps; the provider api applies to chat models only."
)

_CHAT_MODEL_DEFINITION = {
    "type": "object",
    "required": ["id"],
    "properties": {
        "type": {"type": "string", "const": "chat", "default": "chat", "description": "A chat model."},
        **_MODEL_IDENTITY_FIELDS,
        "api": _non_empty_string("Overrides the provider api."),
        **_MODEL_DEFINITION_FIELDS,
        "reasoning": {"type": "boolean", "default": False, "description": _MODEL_FIELD_DESCRIPTIONS["reasoning"]},
        "thinkingLevelMap": THINKING_LEVEL_MAP_SCHEMA,
        "promptCache": MODEL_PROMPT_CACHE_SCHEMA,
        "contextWindow": {
            "type": "number",
            "exclusiveMinimum": 0,
            "default": 128000,
            "description": _MODEL_FIELD_DESCRIPTIONS["contextWindow"],
        },
        "maxTokens": {
            "type": "number",
            "exclusiveMinimum": 0,
            "default": 16384,
            "description": _MODEL_FIELD_DESCRIPTIONS["maxTokens"],
        },
        "samplingParams": _SAMPLING_PARAMS_FIELD,
        "samplingParamsByThinkingLevel": _SAMPLING_PARAMS_BY_THINKING_LEVEL,
        "compat": PROVIDER_COMPAT_SCHEMA,
    },
}

_CONTEXT_WINDOW = {
    "type": "number",
    "exclusiveMinimum": 0,
    "description": _MODEL_FIELD_DESCRIPTIONS["contextWindow"],
}

_IMAGE_MODEL_DEFINITION = {
    "type": "object",
    "required": ["type", "id"],
    "properties": {
        "type": {"type": "string", "const": "image", "description": "An image generation model."},
        **_MODEL_IDENTITY_FIELDS,
        "api": _NON_CHAT_API,
        **_MODEL_DEFINITION_FIELDS,
        "output": {**_OUTPUT_MODALITIES, "default": ["image"]},
    },
}

_CLASSIFIER_MODEL_DEFINITION = {
    "type": "object",
    "required": ["type", "id", "contextWindow"],
    "properties": {
        "type": {"type": "string", "const": "classifier", "description": "A decision model."},
        **_MODEL_IDENTITY_FIELDS,
        "api": _NON_CHAT_API,
        **_MODEL_DEFINITION_FIELDS,
        "contextWindow": _CONTEXT_WINDOW,
        "compat": SYSTEM_ONE_COMPAT_SCHEMA,
    },
}

_MODEL_DEFINITION = {"anyOf": [_CHAT_MODEL_DEFINITION, _IMAGE_MODEL_DEFINITION, _CLASSIFIER_MODEL_DEFINITION]}

# pi's `PartialModelCostSchema`: `ModelCostSchema` without `required`, every rate optional.
_PARTIAL_MODEL_COST = {key: value for key, value in MODEL_COST_SCHEMA.items() if key != "required"}

# Override fields every model type has.
_MODEL_OVERRIDE_FIELDS = {
    "name": _non_empty_string(_MODEL_FIELD_DESCRIPTIONS["name"]),
    "input": _INPUT_MODALITIES,
    "inputLimits": MODEL_INPUT_LIMITS_SCHEMA,
    "cost": _PARTIAL_MODEL_COST,
    "headers": _HEADERS,
}

_MODEL_OVERRIDE = {
    "type": "object",
    "properties": {
        "name": _MODEL_OVERRIDE_FIELDS["name"],
        "reasoning": {"type": "boolean", "description": _MODEL_FIELD_DESCRIPTIONS["reasoning"]},
        "thinkingLevelMap": THINKING_LEVEL_MAP_SCHEMA,
        "input": _MODEL_OVERRIDE_FIELDS["input"],
        "inputLimits": _MODEL_OVERRIDE_FIELDS["inputLimits"],
        "cost": _MODEL_OVERRIDE_FIELDS["cost"],
        "promptCache": MODEL_PROMPT_CACHE_SCHEMA,
        "contextWindow": _CONTEXT_WINDOW,
        "maxTokens": {"type": "number", "exclusiveMinimum": 0, "description": _MODEL_FIELD_DESCRIPTIONS["maxTokens"]},
        "samplingParams": _SAMPLING_PARAMS_FIELD,
        "samplingParamsByThinkingLevel": _SAMPLING_PARAMS_BY_THINKING_LEVEL,
        "headers": _MODEL_OVERRIDE_FIELDS["headers"],
        "compat": PROVIDER_COMPAT_SCHEMA,
    },
}

_IMAGE_MODEL_OVERRIDE = {
    "type": "object",
    "properties": {**_MODEL_OVERRIDE_FIELDS, "output": _OUTPUT_MODALITIES},
}

_CLASSIFIER_MODEL_OVERRIDE = {
    "type": "object",
    "properties": {
        **_MODEL_OVERRIDE_FIELDS,
        "contextWindow": _CONTEXT_WINDOW,
        "compat": SYSTEM_ONE_COMPAT_SCHEMA,
    },
}


def _provider_config(model_definition: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "name": _non_empty_string("Display name."),
            "baseUrl": _non_empty_string("API base URL. Also applies to the provider's built-in models."),
            "apiKey": _non_empty_string('Literal key, "$NAME" environment interpolation, or "!command" output.'),
            "api": _non_empty_string(
                'API for the provider\'s chat models, such as "openai-completions", "openai-responses", '
                '"anthropic-messages", or "google-generative-ai".'
            ),
            "headers": _HEADERS,
            "compat": PROVIDER_COMPAT_SCHEMA,
            "authHeader": {
                "type": "boolean",
                "default": False,
                "description": "Whether to send the resolved API key as Authorization: Bearer.",
            },
            "models": {"type": "array", "items": model_definition},
            "modelOverrides": {"type": "object", "additionalProperties": _MODEL_OVERRIDE},
            "imageModelOverrides": {"type": "object", "additionalProperties": _IMAGE_MODEL_OVERRIDE},
            "classifierModelOverrides": {"type": "object", "additionalProperties": _CLASSIFIER_MODEL_OVERRIDE},
        },
    }


def _models_config(provider_config: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "required": ["providers"],
        "properties": {
            "$schema": {"type": "string"},
            "providers": {"type": "object", "additionalProperties": provider_config},
        },
    }


_PROVIDER_CONFIG = _provider_config(_MODEL_DEFINITION)

MODELS_CONFIG_SCHEMA: dict[str, Any] = _models_config(_PROVIDER_CONFIG)

# Entry schemas rendered into docs/models-configuration.md.
MODELS_JSON_SCHEMAS: dict[str, Any] = {
    "provider": _PROVIDER_CONFIG,
    "models": {
        "chat": _CHAT_MODEL_DEFINITION,
        "image": _IMAGE_MODEL_DEFINITION,
        "classifier": _CLASSIFIER_MODEL_DEFINITION,
    },
    "modelOverride": _MODEL_OVERRIDE,
    "imageModelOverride": _IMAGE_MODEL_OVERRIDE,
    "classifierModelOverride": _CLASSIFIER_MODEL_OVERRIDE,
}

_VALIDATOR = jsonschema.Draft202012Validator(MODELS_CONFIG_SCHEMA)

# models.json with its models entries left open. Each entry matches one of three schemas; errors are
# reported against the one its `type` selects, not against all three.
_SHAPE_VALIDATOR = jsonschema.Draft202012Validator(_models_config(_provider_config({})))

_MODEL_DEFINITION_VALIDATORS = {
    model_type: jsonschema.Draft202012Validator(schema) for model_type, schema in MODELS_JSON_SCHEMAS["models"].items()
}


def _models_config_errors(value: Any) -> list[str]:
    """The schema errors of a models.json value, one line each. Runs only for a file that failed validation."""
    lines = _validation_error_lines(_SHAPE_VALIDATOR, value)
    # The value failed validation, so any part of it may be malformed: walk only what is there.
    providers = value.get("providers") if isinstance(value, dict) else None
    for provider_id, provider in (providers if isinstance(providers, dict) else {}).items():
        models = provider.get("models") if isinstance(provider, dict) else None
        for index, entry in enumerate(models if isinstance(models, list) else []):
            lines.extend(_model_entry_errors(entry, f"providers.{provider_id}.models.{index}"))
    return lines


def _model_entry_errors(entry: Any, path: str) -> list[str]:
    """The errors of one models entry against the schema its `type` (omitted: chat) selects."""
    selected = entry.get("type", "chat") if isinstance(entry, dict) else "chat"
    validator = _MODEL_DEFINITION_VALIDATORS.get(selected) if isinstance(selected, str) else None
    if validator is None:
        return [f'  - {path}.type: must be "chat", "image" or "classifier"']
    return _validation_error_lines(validator, entry, path)


def _validation_error_lines(validator: jsonschema.Draft202012Validator, value: Any, prefix: str = "") -> list[str]:
    errors = sorted(validator.iter_errors(value), key=lambda e: list(map(str, e.absolute_path)))
    return [f"  - {_format_validation_path(error, prefix)}: {error.message}" for error in errors]


def _format_validation_path(error: jsonschema.ValidationError, prefix: str) -> str:
    path = ".".join([*([prefix] if prefix else []), *(str(part) for part in error.absolute_path)])
    if error.validator == "required":
        missing = error.message.split("'")[1] if "'" in error.message else None
        if missing:
            return f"{path}.{missing}" if path else missing
    return path or "root"


class ModelConfig:
    """One immutable load of models.json."""

    def __init__(self, providers: dict[str, dict[str, Any]], error: str | None = None):
        self._providers = providers
        self._error = error

    @staticmethod
    async def load(models_json_path: str | None) -> ModelConfig:
        if not models_json_path:
            return ModelConfig({})
        path = normalize_path(models_json_path)

        try:
            content = await fs.Path(path).read_text(encoding="utf-8")
        except FileNotFoundError:
            return ModelConfig({})
        except Exception as error:
            return ModelConfig({}, f"Failed to load models.json: {error}\n\nFile: {path}")

        try:
            parsed = json.loads(strip_json_comments(strip_bom(content)))
        except Exception as error:
            return ModelConfig({}, f"Failed to parse models.json: {error}\n\nFile: {path}")

        if not _VALIDATOR.is_valid(parsed):
            errors = "\n".join(_models_config_errors(parsed)) or "Unknown schema error"
            return ModelConfig({}, f"Invalid models.json schema:\n{errors}\n\nFile: {path}")

        providers = {provider_id: copy.deepcopy(provider) for provider_id, provider in parsed["providers"].items()}
        return ModelConfig(providers)

    def get_provider(self, provider_id: str) -> dict[str, Any] | None:
        return self._providers.get(provider_id)

    def get_provider_ids(self) -> list[str]:
        return list(self._providers.keys())

    def get_error(self) -> str | None:
        return self._error
