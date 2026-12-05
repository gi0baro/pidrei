"""Mirror of pi mcp test/config-schema.test.ts.

pi checks entries with pi-schema's `compile(...).check`; here the schemas
run through `jsonschema` (Draft 2020-12), used directly: pidrei-mcp's tests
import no other pidrei package.
"""

import json

import jsonschema

from pidrei_mcp import validate_mcp_server_config
from pidrei_mcp.config_schema import MCP_HTTP_SERVER_SCHEMA, MCP_STDIO_SERVER_SCHEMA


check_stdio = jsonschema.Draft202012Validator(MCP_STDIO_SERVER_SCHEMA).is_valid
check_http = jsonschema.Draft202012Validator(MCP_HTTP_SERVER_SCHEMA).is_valid


# config schema


def test_agrees_with_the_validator_on_the_shared_fields():
    # Entries the validator accepts must validate against the entry schemas.
    stdio_entries = [
        {"command": "npx", "args": ["-y", "server"], "env": {"KEY": "value"}, "cwd": "./tools"},
        {"type": "stdio", "command": "server", "description": "Local tools", "enabled": False, "timeout": 30},
    ]
    for entry in stdio_entries:
        assert validate_mcp_server_config("server", entry)["kind"] == "stdio", json.dumps(entry)
        assert check_stdio(entry), json.dumps(entry)
    http_entries = [
        {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer x"}},
        {"type": "streamable-http", "url": "https://example.com/mcp"},
        {
            "url": "https://example.com/mcp",
            "oauth": {
                "clientId": "client",
                "clientSecret": "secret",
                "callbackUrl": "http://127.0.0.1:8080/cb",
                "callbackPort": 8080,
                "scope": "read write",
                "clientName": "app",
                "clientRegistration": "dcr",
                "authServerMetadataUrl": "https://example.okta.com/.well-known/openid-configuration",
            },
        },
    ]
    for entry in http_entries:
        assert validate_mcp_server_config("server", entry)["kind"] == "http", json.dumps(entry)
        assert check_http(entry), json.dumps(entry)

    # Field values both the validator and the schemas reject.
    invalid_stdio = [
        {"command": "server", "timeout": 0},
        {"command": "server", "args": "-y server"},
        {"command": "server", "env": {"KEY": 42}},
    ]
    for entry in invalid_stdio:
        assert validate_mcp_server_config("server", entry)["kind"] == "invalid", json.dumps(entry)
        assert not check_stdio(entry), json.dumps(entry)
    invalid_http = [
        {"url": "ftp://example.com/mcp"},
        {"url": "https://"},
        {"url": "https://example.com/mcp", "oauth": {"callbackPort": 0}},
        {"url": "https://example.com/mcp", "oauth": {"callbackUrl": "http://example.com/cb"}},
        {"url": "https://example.com/mcp", "oauth": {"callbackUrl": "http://localhost/cb?x=1"}},
        {"url": "https://example.com/mcp", "oauth": {"clientName": "  "}},
        {"url": "https://example.com/mcp", "oauth": {"clientRegistration": "manual"}},
        {"url": "https://example.com/mcp", "oauth": {"authServerMetadataUrl": "http://example.com/metadata"}},
    ]
    for entry in invalid_http:
        assert validate_mcp_server_config("server", entry)["kind"] == "invalid", json.dumps(entry)
        assert not check_http(entry), json.dumps(entry)


def test_rejects_unknown_fields_that_the_validator_keeps_for_the_application():
    entry = {"command": "server", "exposure": "direct"}
    assert validate_mcp_server_config("server", entry)["kind"] == "stdio"
    assert not check_stdio(entry)
