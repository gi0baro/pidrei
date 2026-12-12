"""Mirror of pi codemode src/index.ts: sandboxed Python execution where the only
capability is calling injected tools.

Importing the package primes Monty's runtime (see `runtime/pool.py`): import it
at program start. Tool discovery (`api()`, the `codemode` prompt section, the
catalog search) is the `pidrei_codemode.discovery` module, pi's
`pi-codemode/discovery` subpath export.
"""

from .declarations import (
    BUILTIN_STUBS,
    DEFAULT_INPUT_SCHEMA_MAX_CHARS,
    CodemodeParameter,
    RenderedTool,
    RenderedType,
    describe_tool_output,
    input_parameters,
    render_stubs,
    render_tools,
    reserved_type_names,
    resolve_schema_ref,
    schema_to_type,
)
from .names import comparable_name, find_tool_named, pending_namespace_of, to_codemode_identifier
from .runtime.host import CodemodeSandbox, drop_none_optionals
from .runtime.pool import CodemodePool
from .runtime.prelude import MAX_OUTPUT_CHARS, MAX_OUTPUT_ITEMS, MAX_STORE_TOTAL_CHARS, MAX_STORE_VALUE_CHARS
from .source import (
    CODEMODE_OPTIONS_PREFIX,
    CODEMODE_SOURCE_GRAMMAR,
    CodemodeSourceError,
    CodemodeSourceOptions,
    ParsedCodemodeSource,
    parse_codemode_source,
)
from .types import (
    CodemodeCall,
    CodemodeCallStatus,
    CodemodeError,
    CodemodeErrorKind,
    CodemodeExecutePending,
    CodemodeGlobal,
    CodemodeImageItem,
    CodemodeJsonSchema,
    CodemodeOutputItem,
    CodemodeResult,
    CodemodeStoreWrites,
    CodemodeTextItem,
    CodemodeTool,
)


__all__ = [
    "BUILTIN_STUBS",
    "CODEMODE_OPTIONS_PREFIX",
    "CODEMODE_SOURCE_GRAMMAR",
    "DEFAULT_INPUT_SCHEMA_MAX_CHARS",
    "MAX_OUTPUT_CHARS",
    "MAX_OUTPUT_ITEMS",
    "MAX_STORE_TOTAL_CHARS",
    "MAX_STORE_VALUE_CHARS",
    "CodemodeCall",
    "CodemodeCallStatus",
    "CodemodeError",
    "CodemodeErrorKind",
    "CodemodeExecutePending",
    "CodemodeGlobal",
    "CodemodeImageItem",
    "CodemodeJsonSchema",
    "CodemodeOutputItem",
    "CodemodeParameter",
    "CodemodePool",
    "CodemodeResult",
    "CodemodeSandbox",
    "CodemodeSourceError",
    "CodemodeSourceOptions",
    "CodemodeStoreWrites",
    "CodemodeTextItem",
    "CodemodeTool",
    "ParsedCodemodeSource",
    "RenderedTool",
    "RenderedType",
    "comparable_name",
    "describe_tool_output",
    "drop_none_optionals",
    "find_tool_named",
    "input_parameters",
    "parse_codemode_source",
    "pending_namespace_of",
    "render_stubs",
    "render_tools",
    "reserved_type_names",
    "resolve_schema_ref",
    "schema_to_type",
    "to_codemode_identifier",
]
