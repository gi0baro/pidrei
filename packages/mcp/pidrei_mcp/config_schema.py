"""Mirror of pi mcp src/config-schema.ts.

The shared `mcpServers` shape as a JSON Schema: the parts an application
composes into a published schema for its own config file, as pidrei does for
`mcp.json`. pi builds it with pi-schema's builders and derives the
configuration types from it; here it is the JSON Schema those builders emit,
as plain dicts, and the TypedDicts in `config.py` stay.

`validate_mcp_server_config` in `config.py` stays the trust boundary: it
keeps unknown fields for the application and enforces the cross-field rules a
schema cannot express (transport selection, port agreement, `cimd`
restrictions). The assembled entry schemas are closed, which published
schemas want so editors flag mistyped keys; an application that adds fields
of its own spreads the property maps into its own objects. pi's `opt()` marks
the optional ones; here every field is optional but `command` (stdio) and
`url` (HTTP), which the application lists in its object's `required`.

Not imported by the package root (pi's `./config-schema` subpath), and
nothing here is changed after import: compose with copies.
"""

from typing import Any

from .protocol.types import STATELESS_PROTOCOL_VERSION


__all__ = [
    "MCP_HTTP_SERVER_PROPERTIES",
    "MCP_HTTP_SERVER_SCHEMA",
    "MCP_OAUTH_PROPERTIES",
    "MCP_OAUTH_SCHEMA",
    "MCP_SERVER_BASE_PROPERTIES",
    "MCP_STDIO_SERVER_PROPERTIES",
    "MCP_STDIO_SERVER_SCHEMA",
]

_LOOPBACK_URL = r"(localhost|127\.0\.0\.1|\[::1\])"

# Fields every server entry may have.
MCP_SERVER_BASE_PROPERTIES: dict[str, Any] = {
    "description": {"type": "string", "description": "What the server offers, in a sentence."},
    "enabled": {
        "type": "boolean",
        "description": "Set to false to keep the entry without connecting.",
        "default": True,
    },
    "timeout": {"type": "number", "exclusiveMinimum": 0, "description": "Per-request timeout in seconds."},
    "protocol": {
        "anyOf": [
            {
                "const": "auto",
                "description": "initialize, and the stateless revision only for servers that reject it (default).",
            },
            {
                "const": STATELESS_PROTOCOL_VERSION,
                "description": "Only the stateless revision, also for servers that speak both.",
            },
        ],
        "description": "MCP protocol revision to use.",
        "default": "auto",
    },
}

# OAuth client settings for servers that do not support dynamic client registration.
MCP_OAUTH_PROPERTIES: dict[str, Any] = {
    "clientId": {
        "type": "string",
        "description": (
            "Pre-registered client id. Without it, the application registers a client with the authorization server."
        ),
    },
    "clientSecret": {
        "type": "string",
        "description": "As configured; the application decides whether it may reference variables.",
    },
    "callbackPort": {
        "type": "integer",
        "minimum": 1,
        "maximum": 65535,
        "description": (
            "Port of the loopback callback server, for clients registered with a fixed redirect URI. Without "
            "callbackUrl, the redirect URI is http://127.0.0.1:<port>/callback."
        ),
    },
    "callbackUrl": {
        "type": "string",
        "pattern": f"^http://{_LOOPBACK_URL}(:[0-9]+)?(/[^?#]*)?$",
        "description": (
            "Redirect URI registered for clientId: an http URI on localhost, 127.0.0.1, or [::1] without "
            "query or fragment. Without a port, the callback server listens on callbackPort or a free port, "
            "which is added to the URI; when both name a port, they must match."
        ),
    },
    "scope": {
        "type": "string",
        "description": "Scopes to request, separated by spaces. Default: the scopes the server advertises.",
    },
    "clientName": {
        "type": "string",
        "pattern": r"\S",
        "description": "client_name sent with dynamic client registration. Default: the application's name.",
    },
    "clientRegistration": {
        "anyOf": [
            {
                "const": "auto",
                "description": (
                    "The application's Client ID Metadata Document when the authorization server supports them "
                    "for public clients, otherwise dynamic client registration (default)."
                ),
            },
            {"const": "dcr", "description": "Always dynamic client registration."},
            {
                "const": "cimd",
                "description": (
                    "Always the Client ID Metadata Document; sign-in fails without support. Cannot be combined "
                    "with clientId or clientName."
                ),
            },
        ],
        "description": "How the application identifies itself without clientId.",
    },
    "authServerMetadataUrl": {
        "type": "string",
        "pattern": rf"^(https://\S|http://{_LOOPBACK_URL}([:/]|$))",
        "description": (
            "Authorization server metadata document (RFC 8414 or OpenID Connect discovery) to use instead of "
            "discovery through the server, for servers that advertise a wrong authorization server or none. "
            "The document is trusted as configured. Must use https, except on loopback hosts."
        ),
    },
}

MCP_OAUTH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": MCP_OAUTH_PROPERTIES,
    "additionalProperties": False,
    "description": "OAuth client settings for servers that do not support dynamic client registration.",
}

# Fields of a server started as a local program that speaks MCP over stdin and stdout (`command` is required).
MCP_STDIO_SERVER_PROPERTIES: dict[str, Any] = {
    "type": {"const": "stdio"},
    "command": {
        "type": "string",
        "description": "One executable, not a shell command string; its arguments go in args.",
    },
    "args": {"type": "array", "items": {"type": "string"}, "description": "Arguments passed to command."},
    "env": {
        "type": "object",
        "additionalProperties": {"type": "string"},
        "description": (
            "Added to the environment. The application decides whether values may reference variables (${NAME})."
        ),
    },
    "cwd": {"type": "string", "description": "The application decides what relative paths resolve against."},
}

# Fields of a server reached over Streamable HTTP (`url` is required).
MCP_HTTP_SERVER_PROPERTIES: dict[str, Any] = {
    "type": {"anyOf": [{"const": "http"}, {"const": "streamable-http"}]},
    "url": {
        "type": "string",
        "pattern": r"^https?://\S",
        "description": "Streamable HTTP endpoint. The legacy SSE transport is not supported.",
    },
    "headers": {
        "type": "object",
        "additionalProperties": {"type": "string"},
        "description": "Sent with every request. The application decides whether values may reference variables.",
    },
    "oauth": MCP_OAUTH_SCHEMA,
}

MCP_STDIO_SERVER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {**MCP_STDIO_SERVER_PROPERTIES, **MCP_SERVER_BASE_PROPERTIES},
    "required": ["command"],
    "additionalProperties": False,
    "description": "A server started as a local program that speaks MCP over stdin and stdout.",
}

MCP_HTTP_SERVER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {**MCP_HTTP_SERVER_PROPERTIES, **MCP_SERVER_BASE_PROPERTIES},
    "required": ["url"],
    "additionalProperties": False,
    "description": "A server reached over Streamable HTTP.",
}
