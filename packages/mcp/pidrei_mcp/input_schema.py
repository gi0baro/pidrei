"""Mirror of pi mcp src/input-schema.ts: an MCP tool's input schema in the
shape LLM tool APIs accept."""

import re
from typing import Any


def normalize_mcp_input_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """The tool's input schema as an object schema. Tool parameters must be
    objects, MCP servers may omit `type`, and some providers reject object
    schemas without `properties`. Other keywords are kept."""
    return {
        **schema,
        "type": schema["type"] if schema.get("type") is not None else "object",
        **({"properties": {}} if "properties" not in schema else {}),
    }


# Property names every provider accepts: Anthropic rejects a whole request with a tool schema that has another.
# Matched with `fullmatch`: Python's `$` also matches before a final newline.
_PROPERTY_NAME = re.compile(r"[a-zA-Z0-9_.-]{1,64}")

# Keywords whose values are data, so their keys are not property names.
_DATA_KEYWORDS = frozenset(("const", "enum", "default", "examples"))


def is_mcp_input_schema_declarable(schema: Any) -> bool:
    """Whether every property name in the input schema, at any depth, is one
    LLM tool APIs accept. A tool with another name (`$vectorSearch`,
    `StartTime<`) cannot be declared to the model, only called by programs
    such as codemode scripts."""
    # The server's schema is wire input of any JSON shape.
    if isinstance(schema, list):
        return all(is_mcp_input_schema_declarable(item) for item in schema)
    if not isinstance(schema, dict):
        return True
    for key, value in schema.items():
        if key == "properties" and isinstance(value, dict):
            if not all(
                _PROPERTY_NAME.fullmatch(name) and is_mcp_input_schema_declarable(prop) for name, prop in value.items()
            ):
                return False
        elif key not in _DATA_KEYWORDS and not is_mcp_input_schema_declarable(value):
            return False
    return True
