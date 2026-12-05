"""Mirror of pi coding-agent src/core/mcp-config-schema.ts.

Source of the published `mcp.json` schema (`schemas/mcp.schema.json`).

The shared `mcpServers` fields come from pidrei-mcp's `config_schema`, the
owner of that shape. This module re-annotates some of them with pidrei's
behavior (`${NAME}` and `!cmd` values, the session working directory,
pidrei's OAuth defaults) while keeping pidrei-mcp's validation keywords, adds
pidrei's fields (`exposure`, `toolExposure`, `auth`, `autoEnableCodemode`,
project overrides), and assembles the published document. Runtime validation
stays in `mcp_servers.py` and pidrei-mcp, which keep unknown fields for
forward compatibility; the published schema rejects them so editors flag
mistyped keys. `tests/test_config_schemas.py` pins agreement with the
runtime validators. Known, intentional differences:

- Cross-field rules stay prose in descriptions: bare override entries and
  `auth` being limited to one file, `auth` requiring https except on loopback
  hosts, `cimd` restrictions, and matching `callbackPort` and `callbackUrl`
  ports.
- URL patterns approximate the runtime's WHATWG URL parser: they accept
  canonical spellings only (lowercase scheme and loopback host, `//`, no
  whitespace), so `HTTPS://`, `http:host` or `http://LOCALHOST/cb` are
  flagged though they load, and they do not catch every malformed URL (such
  as an out-of-range port) that the runtime rejects. The patterns are
  ECMAScript's, which editors run; nothing validates with them at run time.
- An entry with both `url` and `command` is flagged, although the runtime
  connects it over HTTP and keeps `command` as an unknown field.
- Server names that differ only in `-` and `_` collide at load time, which a
  schema cannot see.
"""

from typing import Any

from pidrei_mcp.config_schema import (
    MCP_HTTP_SERVER_PROPERTIES,
    MCP_OAUTH_PROPERTIES,
    MCP_SERVER_BASE_PROPERTIES,
    MCP_STDIO_SERVER_PROPERTIES,
)

from .mcp_servers import MCP_EXPOSURE_ALIASES, MCP_EXPOSURES, McpExposure


__all__ = ["MCP_CONFIG_SCHEMA", "MCP_EXPOSURE_SCHEMA", "MCP_OAUTH_SCHEMA"]

# One description per exposure: a new exposure without one fails at import.
_EXPOSURE_DESCRIPTIONS: dict[McpExposure, str] = {
    "codemode": "Callable from codemode scripts, but not declared to the model (default).",
    "deferred": "Not declared to the model until tool_search loads it; then called directly.",
    "direct": "Declared to the model like a built-in tool.",
    "hidden": "Registered but unreachable.",
}


def _mcp_exposure(**annotations: Any) -> dict[str, Any]:
    return {
        "anyOf": [
            *({"const": exposure, "description": _EXPOSURE_DESCRIPTIONS[exposure]} for exposure in MCP_EXPOSURES),
            *(
                {"const": alias, "deprecated": True, "description": f'Alias for "{exposure}".'}
                for alias, exposure in MCP_EXPOSURE_ALIASES.items()
            ),
        ],
        **annotations,
    }


MCP_EXPOSURE_SCHEMA: dict[str, Any] = _mcp_exposure(description="How tools reach the model.")


def _tool_exposure_field() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": MCP_EXPOSURE_SCHEMA,
        "description": (
            "Exposure of single tools, overriding `exposure`. Keys are tool names as the server offers them, "
            "or patterns where `*` matches any characters. An exact name wins over patterns; among patterns, "
            'the first match wins. hidden removes tools, so "exposure": "hidden" with overrides for a few '
            "tools exposes only those."
        ),
    }


def _annotated(schema: dict[str, Any], **annotations: Any) -> dict[str, Any]:
    """A shared field of pidrei-mcp with pidrei's annotations; its validation keywords stay pidrei-mcp's."""
    return {**schema, **annotations}


def _shared_server_fields() -> dict[str, Any]:
    return {
        **MCP_SERVER_BASE_PROPERTIES,
        "description": _annotated(
            MCP_SERVER_BASE_PROPERTIES["description"],
            description=(
                "What the server offers, in a sentence. Lists the server in the system prompt, ranks its tools "
                "in tool search, and is returned by codemode's describe_namespace()."
            ),
        ),
        "timeout": _annotated(
            MCP_SERVER_BASE_PROPERTIES["timeout"],
            default=60,
            description="Per-request timeout in seconds. Progress notifications from the server reset it.",
        ),
        "exposure": _mcp_exposure(description="How the server's tools reach the model.", default="codemode"),
        "toolExposure": _tool_exposure_field(),
    }


# pidrei has no Client ID Metadata Document of its own: `auto` registers dynamically, and `cimd` uses
# Pi's document (`_pi_settings` and `CLIENT_METADATA_BASE_URL` in `extensions/mcp/oauth.py`).
_CLIENT_REGISTRATION_DESCRIPTIONS = {
    "auto": "Dynamic client registration, since pidrei has no Client ID Metadata Document of its own (default).",
    "dcr": "Always dynamic client registration.",
    "cimd": (
        "Always Pi's Client ID Metadata Document on pi.dev, so pidrei signs in as Pi; sign-in fails without "
        "support. Cannot be combined with clientId or clientName."
    ),
}

MCP_OAUTH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        **MCP_OAUTH_PROPERTIES,
        "clientSecret": _annotated(
            MCP_OAUTH_PROPERTIES["clientSecret"],
            description="May reference environment variables (${NAME}) or run a command (!cmd).",
        ),
        "clientName": _annotated(
            MCP_OAUTH_PROPERTIES["clientName"],
            description=(
                "client_name sent with dynamic client registration, for servers that only accept known clients. "
                "Default: pidrei."
            ),
        ),
        "clientRegistration": _annotated(
            MCP_OAUTH_PROPERTIES["clientRegistration"],
            anyOf=[
                {**option, "description": _CLIENT_REGISTRATION_DESCRIPTIONS[option["const"]]}
                for option in MCP_OAUTH_PROPERTIES["clientRegistration"]["anyOf"]
            ],
            description=(
                "How pidrei identifies itself without clientId. auto (default) and dcr: dynamic client "
                "registration, since pidrei has no Client ID Metadata Document of its own. cimd: Pi's Client ID "
                "Metadata Document on pi.dev, so pidrei signs in as Pi; cannot be combined with clientId or "
                "clientName, and callbackUrl must be /callback on localhost or 127.0.0.1."
            ),
        ),
    },
    "additionalProperties": False,
    "description": "OAuth client settings for servers that do not support dynamic client registration.",
}

_MCP_STDIO_SERVER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        **MCP_STDIO_SERVER_PROPERTIES,
        "command": _annotated(
            MCP_STDIO_SERVER_PROPERTIES["command"],
            description=(
                "One executable, not a shell command string; its arguments go in args. A leading ~/ names the "
                "home directory."
            ),
        ),
        "env": _annotated(
            MCP_STDIO_SERVER_PROPERTIES["env"],
            description=(
                "Added to the server's environment. Values may reference environment variables (${NAME}) or "
                "run a command (!cmd)."
            ),
        ),
        "cwd": _annotated(
            MCP_STDIO_SERVER_PROPERTIES["cwd"],
            description="Relative paths resolve against the session working directory.",
        ),
        **_shared_server_fields(),
    },
    "required": ["command"],
    "additionalProperties": False,
    "description": "A server started as a local program that speaks MCP over stdin and stdout.",
}

_MCP_HTTP_SERVER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        **MCP_HTTP_SERVER_PROPERTIES,
        "headers": _annotated(
            MCP_HTTP_SERVER_PROPERTIES["headers"],
            description=(
                "Sent with every request. Values may reference environment variables (${NAME}) or run a command (!cmd)."
            ),
        ),
        "oauth": MCP_OAUTH_SCHEMA,
        "auth": {
            "type": "object",
            "properties": {
                "provider": {"type": "string", "minLength": 1, "description": "A provider name, as used with /login."}
            },
            "required": ["provider"],
            "additionalProperties": False,
            "description": (
                "Send the credential of a pidrei provider instead of using OAuth. Allowed only in the user-level "
                "mcp.json, and requires an https url except on loopback hosts, since the credential is sent "
                "to url."
            ),
        },
        **_shared_server_fields(),
    },
    "required": ["url"],
    "additionalProperties": False,
    "description": "A server reached over streamable HTTP.",
}

_MCP_SERVER_OVERRIDE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "enabled": {"type": "boolean", "description": "Overrides the user-level server's enabled state."},
        "exposure": _mcp_exposure(description="Overrides the user-level server's exposure."),
        "toolExposure": _tool_exposure_field(),
    },
    "additionalProperties": False,
    "description": (
        "A project entry without command, url, or type: overrides only enabled, exposure, and toolExposure of "
        "the user-level server with the same name and keeps the rest. Only valid in a project mcp.json."
    ),
}

MCP_CONFIG_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "$schema": {"type": "string"},
        "mcpServers": {
            "type": "object",
            "patternProperties": {
                "^[A-Za-z0-9_-]+$": {
                    "anyOf": [_MCP_STDIO_SERVER_SCHEMA, _MCP_HTTP_SERVER_SCHEMA, _MCP_SERVER_OVERRIDE_SCHEMA]
                }
            },
            "additionalProperties": False,
            "description": (
                "Servers by name. Names may contain only letters, digits, _, and -; names that differ only in - "
                "and _ count as the same server."
            ),
        },
        "autoEnableCodemode": {
            "type": "boolean",
            "default": True,
            "description": (
                "Activate the codemode tool when a server with codemode exposure connects. A project value "
                "overrides the user-level one."
            ),
        },
    },
    "additionalProperties": False,
    "title": "PiDrei MCP Servers",
    "description": "MCP server configuration for the pidrei coding agent (mcp.json).",
}
