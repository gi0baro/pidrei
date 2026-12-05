"""Mirror of pi mcp src/protocol/http-headers.ts.

HTTP headers that MCP 2026-07-28 mirrors from the request body:
`Mcp-Method`, `Mcp-Name`, and `Mcp-Param-*` for tool arguments a tool's
input schema marks with `x-mcp-header`.
"""

import base64
import re
from dataclasses import dataclass
from typing import Any, Literal

from .jsonrpc import is_object, js_string


@dataclass(frozen=True, slots=True)
class ToolHeaderBinding:
    """One tool argument mirrored into a header: the `properties` path to it
    and the header name part."""

    path: tuple[str, ...]
    header: str


@dataclass(frozen=True, slots=True)
class ValidToolHeaderBindings:
    bindings: tuple[ToolHeaderBinding, ...]
    kind: Literal["valid"] = "valid"


@dataclass(frozen=True, slots=True)
class InvalidToolHeaderBindings:
    reason: str
    kind: Literal["invalid"] = "invalid"


# A tool's header bindings, or why its `x-mcp-header` annotations are invalid.
type ToolHeaderBindings = ValidToolHeaderBindings | InvalidToolHeaderBindings

_HEADER_ANNOTATION = "x-mcp-header"
# `fullmatch` for pi's anchored patterns (Python's `$` also matches before a
# trailing newline); DOTALL for pi's `s` flag.
_BASE64_SENTINEL = re.compile(r"=\?base64\?.*\?=", re.DOTALL)
# RFC 9110 token characters.
_HEADER_TOKEN = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")
_PRIMITIVE_TYPES = frozenset(("string", "integer", "boolean"))
# Input schemas come from the server; deeper nesting is not worth walking.
_MAX_SCHEMA_DEPTH = 64
# Keywords whose values are instance data, not schemas, so an `x-mcp-header` key in them is no annotation.
_DATA_KEYWORDS = frozenset(("const", "default", "enum", "examples"))


def encode_header_value(value: str) -> str:
    """A header value for `value`: as is when it is plain ASCII without
    leading or trailing whitespace, otherwise Base64 of its UTF-8 in the
    `=?base64?...?=` form. Values that look like that form are encoded too,
    so they are not mistaken for it."""
    # JavaScript's `trim()` and Python's `strip()` differ only on characters
    # outside printable ASCII, which make the value non-plain either way.
    plain = value == value.strip() and _BASE64_SENTINEL.fullmatch(value) is None
    plain = plain and all(0x20 <= ord(char) <= 0x7E for char in value)
    if plain:
        return value
    # Node's UTF-8 encoder writes a lone surrogate as U+FFFD, where Python's
    # raises: a round trip through UTF-16 pairs the valid surrogates and
    # replaces the lone ones.
    text = value.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    return f"=?base64?{base64.b64encode(text.encode('utf-8')).decode('ascii')}?="


def standard_request_headers(method: str, params: Any) -> dict[str, str]:
    """`Mcp-Method`, and `Mcp-Name` for the methods that name a tool, prompt,
    or resource."""
    headers = {"Mcp-Method": method}
    if method == "resources/read":
        name = params.get("uri") if is_object(params) else None
    elif method in ("tools/call", "prompts/get"):
        name = params.get("name") if is_object(params) else None
    else:
        name = None
    if isinstance(name, str):
        headers["Mcp-Name"] = encode_header_value(name)
    return headers


def tool_header_bindings(input_schema: dict[str, Any]) -> ToolHeaderBindings:
    """The arguments a tool mirrors into headers (wire input). Annotations
    are valid only on `string`, `integer`, and `boolean` properties reached
    from the schema root through `properties` alone, with non-empty token
    names that are unique ignoring case. Clients on HTTP exclude tools with
    an invalid annotation."""
    bindings: list[ToolHeaderBinding] = []
    seen: set[str] = set()
    problem: str | None = None

    def visit(schema: Any, path: tuple[str, ...] | None, depth: int) -> None:
        nonlocal problem
        if problem is not None or depth > _MAX_SCHEMA_DEPTH:
            return
        if isinstance(schema, list):
            for item in schema:
                visit(item, None, depth + 1)
            return
        if not is_object(schema):
            return
        if _HEADER_ANNOTATION in schema:
            if path is None:
                problem = f"{_HEADER_ANNOTATION} outside of nested properties"
                return
            header, reason = _read_annotation(schema, seen)
            if header is None:
                problem = reason
                return
            seen.add(header.lower())
            bindings.append(ToolHeaderBinding(path, header))
        for key, value in schema.items():
            if key == "properties" and path is not None and is_object(value):
                for name, prop in value.items():
                    visit(prop, (*path, name), depth + 1)
            elif key != _HEADER_ANNOTATION and key not in _DATA_KEYWORDS:
                visit(value, None, depth + 1)

    properties = input_schema.get("properties")
    if is_object(properties):
        for name, prop in properties.items():
            visit(prop, (name,), 1)
    for key, value in input_schema.items():
        if key == _HEADER_ANNOTATION:
            if problem is None:
                problem = f"{_HEADER_ANNOTATION} on the schema root"
        elif key != "properties" and key not in _DATA_KEYWORDS:
            visit(value, None, 1)
    if problem is not None:
        return InvalidToolHeaderBindings(problem)
    return ValidToolHeaderBindings(tuple(bindings))


def _read_annotation(schema: dict[str, Any], seen: set[str]) -> tuple[str | None, str]:
    """The header name of a property's annotation, or None and why the
    annotation is invalid."""
    header = schema[_HEADER_ANNOTATION]

    def invalid(reason: str) -> tuple[None, str]:
        return None, f"{_HEADER_ANNOTATION} {reason}"

    if not isinstance(header, str) or header == "":
        return invalid("must be a non-empty string")
    if _HEADER_TOKEN.fullmatch(header) is None:
        return invalid(f'"{header}" is not a valid header name')
    if header.lower() in seen:
        return invalid(f'"{header}" is not unique')
    schema_type = schema.get("type")
    types = [entry for entry in schema_type if entry != "null"] if isinstance(schema_type, list) else [schema_type]
    if len(types) != 1 or not isinstance(types[0], str) or types[0] not in _PRIMITIVE_TYPES:
        return invalid(f'"{header}" must be on a string, integer, or boolean property')
    return header, ""


def tool_param_headers(bindings: tuple[ToolHeaderBinding, ...], args: dict[str, Any] | None) -> dict[str, str]:
    """`Mcp-Param-*` headers for a tool call. Arguments that are absent,
    null, or not primitive get no header."""
    headers: dict[str, str] = {}
    for binding in bindings:
        value: Any = args
        for key in binding.path:
            value = value.get(key) if is_object(value) else None
        encoded = _param_header_value(value)
        if encoded is not None:
            headers[f"Mcp-Param-{binding.header}"] = encoded
    return headers


def _param_header_value(value: Any) -> str | None:
    if isinstance(value, str):
        return encode_header_value(value)
    # `bool` before `int`: True is an int in Python, a boolean in JSON.
    if isinstance(value, bool):
        return "true" if value else "false"
    # pi's `Number.isInteger`: a JSON `1.0` is the integer 1, printed `1`.
    if isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
        return js_string(value)
    return None
