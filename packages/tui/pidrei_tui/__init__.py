"""Mirror of pi tui src/index.ts (re-exports grow as modules are ported)."""

from .autocomplete import CombinedAutocompleteProvider
from .colors import (
    Color,
    IndexedColor,
    OklchColorValue,
    RgbColorValue,
    background_ansi,
    color_to_hex,
    color_to_okhsl,
    color_to_oklch,
    color_to_rgb,
    foreground_ansi,
    indexed_color,
    mix_colors,
    okhsl_color,
    oklch_color,
    parse_color,
    rgb_color,
    style_text,
    style_text_with_ansi,
)
from .components.box import Box
from .components.cancellable_loader import CancellableLoader
from .components.editor import Editor, word_wrap_line
from .components.h_stack import HStack
from .components.image import Image
from .components.input import Input
from .components.loader import Loader
from .components.markdown import Markdown
from .components.markdown_lexer import lex_markdown
from .components.mouse_region import MouseRegion
from .components.scroll_view import ScrollView
from .components.select_list import SelectList
from .components.settings_list import SettingsList
from .components.spacer import Spacer
from .components.text import Text
from .components.truncated_text import TruncatedText
from .components.v_stack import VStack
from .editor_component import EditorComponent
from .fuzzy import fuzzy_filter, fuzzy_match
from .keybindings import (
    TUI_KEYBINDINGS,
    KeybindingsManager,
    get_keybindings,
    get_select_page_index,
    set_keybindings,
)
from .keys import (
    Key,
    decode_kitty_printable,
    decode_printable_key,
    is_key_release,
    is_key_repeat,
    is_kitty_protocol_active,
    matches_key,
    parse_key,
    set_kitty_protocol_active,
)
from .latex import render_latex
from .oklab import oklab_to_okhsl_lightness

# Program resume reporting (OSC 7577)
from .program_resume import (
    ProgramResumeCommand,
    ProgramResumeSender,
    format_program_resume,
    format_program_resume_clear,
    take_program_resume_token,
)

# Program status reporting (OSC 7501)
from .program_status import ProgramStatus, format_program_status
from .stdin_buffer import StdinBuffer
from .terminal import (
    ProcessTerminal,
    Terminal,
    is_apple_terminal_session,
    normalize_apple_terminal_input,
    parse_keyboard_protocol_negotiation_sequence,
)
from .terminal_colors import parse_terminal_color_scheme_report
from .terminal_image import (
    allocate_image_id,
    calculate_image_rows,
    delete_all_kitty_images,
    delete_kitty_image,
    detect_capabilities,
    encode_iterm2,
    encode_kitty,
    get_capabilities,
    get_cell_dimensions,
    get_gif_dimensions,
    get_image_dimensions,
    get_jpeg_dimensions,
    get_png_dimensions,
    get_terminal_color_mode,
    get_webp_dimensions,
    hyperlink,
    image_fallback,
    prime_capabilities,
    render_image,
    reset_capabilities_cache,
    set_capabilities,
    set_capability_overrides,
    set_cell_dimensions,
)
from .tui import (
    CURSOR_MARKER,
    TUI,
    Component,
    Container,
    Focusable,
    ImageConversions,
    OverlayHandle,
    TuiMouseDispatchResult,
    TuiMouseEvent,
    TuiMouseEventResult,
    composite_tui_line,
    dispatch_mouse_event,
    is_focusable,
    is_viewport_tui,
    render_fake_cursor,
    retarget_mouse_event,
)
from .tui_alt_screen import TuiAltScreen
from .tui_main_screen import TuiMainScreen
from .utils import (
    get_osc8_link_at_column,
    replace_control_characters,
    slice_by_column,
    strip_terminal_sequences,
    truncate_to_width,
    visible_width,
    wrap_text_with_ansi,
)
from .wheel_scroll import WheelScrollLines


__all__ = [
    "CURSOR_MARKER",
    "TUI",
    "TUI_KEYBINDINGS",
    "Box",
    "CancellableLoader",
    "Color",
    "CombinedAutocompleteProvider",
    "Component",
    "Container",
    "Editor",
    "EditorComponent",
    "Focusable",
    "HStack",
    "Image",
    "ImageConversions",
    "IndexedColor",
    "Input",
    "Key",
    "KeybindingsManager",
    "Loader",
    "Markdown",
    "MouseRegion",
    "OklchColorValue",
    "OverlayHandle",
    "ProcessTerminal",
    "ProgramResumeCommand",
    "ProgramResumeSender",
    "ProgramStatus",
    "RgbColorValue",
    "ScrollView",
    "SelectList",
    "SettingsList",
    "Spacer",
    "StdinBuffer",
    "Terminal",
    "Text",
    "TruncatedText",
    "TuiAltScreen",
    "TuiMainScreen",
    "TuiMouseDispatchResult",
    "TuiMouseEvent",
    "TuiMouseEventResult",
    "VStack",
    "WheelScrollLines",
    "allocate_image_id",
    "background_ansi",
    "calculate_image_rows",
    "color_to_hex",
    "color_to_okhsl",
    "color_to_oklch",
    "color_to_rgb",
    "composite_tui_line",
    "decode_kitty_printable",
    "decode_printable_key",
    "delete_all_kitty_images",
    "delete_kitty_image",
    "detect_capabilities",
    "dispatch_mouse_event",
    "encode_iterm2",
    "encode_kitty",
    "foreground_ansi",
    "format_program_resume",
    "format_program_resume_clear",
    "format_program_status",
    "fuzzy_filter",
    "fuzzy_match",
    "get_capabilities",
    "get_cell_dimensions",
    "get_gif_dimensions",
    "get_image_dimensions",
    "get_jpeg_dimensions",
    "get_keybindings",
    "get_osc8_link_at_column",
    "get_png_dimensions",
    "get_select_page_index",
    "get_terminal_color_mode",
    "get_webp_dimensions",
    "hyperlink",
    "image_fallback",
    "indexed_color",
    "is_apple_terminal_session",
    "is_focusable",
    "is_key_release",
    "is_key_repeat",
    "is_kitty_protocol_active",
    "is_viewport_tui",
    "lex_markdown",
    "matches_key",
    "mix_colors",
    "normalize_apple_terminal_input",
    "okhsl_color",
    "oklab_to_okhsl_lightness",
    "oklch_color",
    "parse_color",
    "parse_key",
    "parse_keyboard_protocol_negotiation_sequence",
    "parse_terminal_color_scheme_report",
    "prime_capabilities",
    "render_fake_cursor",
    "render_image",
    "render_latex",
    "replace_control_characters",
    "reset_capabilities_cache",
    "retarget_mouse_event",
    "rgb_color",
    "set_capabilities",
    "set_capability_overrides",
    "set_cell_dimensions",
    "set_keybindings",
    "set_kitty_protocol_active",
    "slice_by_column",
    "strip_terminal_sequences",
    "style_text",
    "style_text_with_ansi",
    "take_program_resume_token",
    "truncate_to_width",
    "visible_width",
    "word_wrap_line",
    "wrap_text_with_ansi",
]
