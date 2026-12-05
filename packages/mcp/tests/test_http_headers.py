"""Mirror of pi mcp test/http-headers.test.ts."""

import pytest

from pidrei_mcp.protocol.http_headers import (
    ToolHeaderBinding,
    ValidToolHeaderBindings,
    encode_header_value,
    standard_request_headers,
    tool_header_bindings,
    tool_param_headers,
)


# encode_header_value


# The examples of the 2026-07-28 Streamable HTTP spec.
@pytest.mark.parametrize(
    ("value", "encoded"),
    [
        ("us-west1", "us-west1"),
        ("us west 1", "us west 1"),
        ("", ""),
        ("Hello, \N{CJK UNIFIED IDEOGRAPH-4E16}\N{CJK UNIFIED IDEOGRAPH-754C}", "=?base64?SGVsbG8sIOS4lueVjA==?="),
        (" padded ", "=?base64?IHBhZGRlZCA=?="),
        ("line1\nline2", "=?base64?bGluZTEKbGluZTI=?="),
        ("\tindented", "=?base64?CWluZGVudGVk?="),
        ("=?base64?literal?=", "=?base64?PT9iYXNlNjQ/bGl0ZXJhbD89?="),
    ],
)
def test_encodes_value_as_encoded(value, encoded):
    assert encode_header_value(value) == encoded


def test_encodes_a_lone_surrogate_as_node_does():
    # pidrei-only: Node's UTF-8 encoder writes a lone surrogate as U+FFFD, where Python's raises.
    assert encode_header_value("a\ud800") == "=?base64?Ye+/vQ==?="


# standard_request_headers


def test_names_the_method_and_the_tool_prompt_or_resource_where_the_method_has_one():
    assert standard_request_headers("tools/list", {}) == {"Mcp-Method": "tools/list"}
    assert standard_request_headers("tools/call", {"name": "my-tool"}) == {
        "Mcp-Method": "tools/call",
        "Mcp-Name": "my-tool",
    }
    assert standard_request_headers("prompts/get", {"name": "greet"}) == {
        "Mcp-Method": "prompts/get",
        "Mcp-Name": "greet",
    }
    assert standard_request_headers("resources/read", {"uri": "file:///a%20b.txt"}) == {
        "Mcp-Method": "resources/read",
        "Mcp-Name": "file:///a%20b.txt",
    }
    assert (
        standard_request_headers("tools/call", {"name": "caf\N{LATIN SMALL LETTER E WITH ACUTE}"})["Mcp-Name"]
        == "=?base64?Y2Fmw6k=?="
    )


# tool_header_bindings


def test_collects_annotations_reached_through_properties_including_nested_objects():
    assert tool_header_bindings(
        {
            "type": "object",
            "properties": {
                "region": {"type": "string", "x-mcp-header": "Region"},
                "options": {
                    "type": "object",
                    "properties": {"verbose": {"type": ["boolean", "null"], "x-mcp-header": "Verbose"}},
                },
                "count": {"type": "integer", "x-mcp-header": "Count"},
                "query": {"type": "string"},
            },
        }
    ) == ValidToolHeaderBindings(
        (
            ToolHeaderBinding(("region",), "Region"),
            ToolHeaderBinding(("options", "verbose"), "Verbose"),
            ToolHeaderBinding(("count",), "Count"),
        )
    )


def test_ignores_the_key_in_instance_data():
    assert tool_header_bindings(
        {"type": "object", "properties": {"config": {"type": "object", "default": {"x-mcp-header": "nope"}}}}
    ) == ValidToolHeaderBindings(())


# The invalid tools of the conformance scenario `http-invalid-tool-headers`.
@pytest.mark.parametrize(
    ("_case", "properties"),
    [
        ("empty", {"value": {"type": "string", "x-mcp-header": ""}}),
        ("object", {"data": {"type": "object", "x-mcp-header": "Data"}}),
        ("array", {"items": {"type": "array", "items": {"type": "string"}, "x-mcp-header": "Items"}}),
        ("null", {"nil": {"type": "null", "x-mcp-header": "Nil"}}),
        ("number", {"ratio": {"type": "number", "x-mcp-header": "Ratio"}}),
        ("untyped", {"value": {"x-mcp-header": "Value"}}),
        (
            "duplicate",
            {
                "field1": {"type": "string", "x-mcp-header": "Region"},
                "field2": {"type": "string", "x-mcp-header": "Region"},
            },
        ),
        (
            "duplicate ignoring case",
            {
                "field1": {"type": "string", "x-mcp-header": "MyField"},
                "field2": {"type": "string", "x-mcp-header": "myfield"},
            },
        ),
        ("space", {"value": {"type": "string", "x-mcp-header": "My Region"}}),
        ("colon", {"value": {"type": "string", "x-mcp-header": "Region:Primary"}}),
        ("non-ASCII", {"value": {"type": "string", "x-mcp-header": "R\N{LATIN SMALL LETTER E WITH ACUTE}gion"}}),
        ("control character", {"value": {"type": "string", "x-mcp-header": "Region\t1"}}),
        ("array items", {"list": {"type": "array", "items": {"type": "string", "x-mcp-header": "Item"}}}),
        ("composition", {"value": {"anyOf": [{"type": "string", "x-mcp-header": "Value"}]}}),
    ],
)
def test_rejects_an_annotation_that_is(_case, properties):
    assert tool_header_bindings({"type": "object", "properties": properties}).kind == "invalid"


def test_rejects_annotations_in_definitions_and_on_the_root():
    assert (
        tool_header_bindings({"type": "object", "$defs": {"id": {"type": "string", "x-mcp-header": "Id"}}}).kind
        == "invalid"
    )
    assert tool_header_bindings({"type": "object", "x-mcp-header": "Root"}).kind == "invalid"


# tool_param_headers

_BINDINGS = (
    ToolHeaderBinding(("region",), "Region"),
    ToolHeaderBinding(("priority",), "Priority"),
    ToolHeaderBinding(("verbose",), "Verbose"),
    ToolHeaderBinding(("options", "mode"), "Mode"),
)


def test_mirrors_strings_integers_and_booleans_encoding_unsafe_strings():
    assert tool_param_headers(
        _BINDINGS, {"region": " us-west1", "priority": 42, "verbose": False, "options": {"mode": "fast"}}
    ) == {
        "Mcp-Param-Region": "=?base64?IHVzLXdlc3Qx?=",
        "Mcp-Param-Priority": "42",
        "Mcp-Param-Verbose": "false",
        "Mcp-Param-Mode": "fast",
    }
    # pidrei-only: a JSON `42.0` is JavaScript's integer 42.
    assert tool_param_headers(_BINDINGS, {"priority": 42.0}) == {"Mcp-Param-Priority": "42"}


def test_omits_absent_null_and_non_primitive_values():
    assert tool_param_headers(_BINDINGS, {"region": None, "priority": 1.5, "options": "flat"}) == {}
    assert tool_param_headers(_BINDINGS, None) == {}
