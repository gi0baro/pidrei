"""Mirror of pi mcp test/input-schema.test.ts."""

from pidrei_mcp import is_mcp_input_schema_declarable, normalize_mcp_input_schema


def test_adds_type_object_and_empty_properties_when_missing():
    assert normalize_mcp_input_schema({}) == {"type": "object", "properties": {}}
    assert normalize_mcp_input_schema({"type": "object"}) == {"type": "object", "properties": {}}


def test_keeps_the_schemas_own_keywords():
    schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
        "additionalProperties": False,
    }
    assert normalize_mcp_input_schema(schema) == schema
    assert normalize_mcp_input_schema({"properties": {"a": {}}, "$defs": {"x": {}}}) == {
        "type": "object",
        "properties": {"a": {}},
        "$defs": {"x": {}},
    }


def test_is_declarable_accepts_property_names_every_provider_takes_at_any_depth():
    assert is_mcp_input_schema_declarable({"type": "object", "properties": {"a.b-c_1": {"type": "string"}}})
    # Names in data (enum values, defaults) are not property names.
    assert is_mcp_input_schema_declarable({"properties": {"op": {"enum": ["$gt"], "default": {"$gt": 1}}}})


def test_is_declarable_rejects_other_property_names_also_nested_and_in_definitions():
    assert not is_mcp_input_schema_declarable({"properties": {"$vectorSearch": {}}})
    assert not is_mcp_input_schema_declarable({"properties": {"filter": {"properties": {"StartTime<": {}}}}})
    assert not is_mcp_input_schema_declarable({"properties": {}, "$defs": {"x": {"properties": {"a b": {}}}}})
    assert not is_mcp_input_schema_declarable({"properties": {"x" * 65: {}}})
    # Python's `$` would also match before a final newline.
    assert not is_mcp_input_schema_declarable({"properties": {"a\n": {}}})
