"""Mirror of pi tui test/input.test.ts."""

import pytest

from pidrei_tui.components.input import Input
from pidrei_tui.utils import strip_terminal_sequences, visible_width


@pytest.mark.tonio
async def test_supports_a_custom_prompt_and_styled_placeholder():
    input_component = Input(
        {"prompt": "", "placeholder": "Find transcript", "placeholderStyle": lambda text: f"\x1b[2m{text}\x1b[22m"}
    )
    input_component.focused = True

    empty = input_component.render(20)[0]
    assert "\x1b[2m" in empty
    assert strip_terminal_sequences(empty).rstrip() == "Find transcript"

    input_component.handle_input("n")
    populated = input_component.render(20)[0]
    assert strip_terminal_sequences(populated).rstrip() == "n"


@pytest.mark.tonio
async def test_submits_value_including_backslash_on_enter():
    input_component = Input()
    submitted = None

    def on_submit(value):
        nonlocal submitted
        submitted = value

    input_component.on_submit = on_submit

    # Type hello, then backslash, then Enter
    input_component.handle_input("h")
    input_component.handle_input("e")
    input_component.handle_input("l")
    input_component.handle_input("l")
    input_component.handle_input("o")
    input_component.handle_input("\\")
    input_component.handle_input("\r")

    # Input is single-line, no backslash+Enter workaround
    assert submitted == "hello\\"


@pytest.mark.tonio
async def test_inserts_backslash_as_regular_character():
    input_component = Input()

    input_component.handle_input("\\")
    input_component.handle_input("x")

    assert input_component.get_value() == "\\x"


# setValue (pi #12676)


@pytest.mark.tonio
async def test_puts_the_cursor_after_the_value_so_typing_and_backspace_continue_it():
    input_component = Input()
    input_component.set_value("son")

    input_component.handle_input("n")
    input_component.handle_input("e")
    input_component.handle_input("t")
    assert input_component.get_value() == "sonnet"

    input_component.handle_input("\x7f")  # Backspace
    assert input_component.get_value() == "sonne"


@pytest.mark.tonio
async def test_is_one_undo_step_and_typing_after_it_starts_a_new_one():
    input_component = Input()
    for char in "foo bar":
        input_component.handle_input(char)

    input_component.set_value("")
    input_component.handle_input("x")

    input_component.handle_input("\x1b[45;5u")  # Ctrl+- (undo) removes "x"
    assert input_component.get_value() == ""
    input_component.handle_input("\x1b[45;5u")  # Ctrl+- (undo) restores the value before set_value
    assert input_component.get_value() == "foo bar"


@pytest.mark.tonio
async def test_ends_a_kill_so_the_next_kill_is_a_new_kill_ring_entry():
    input_component = Input()
    input_component.set_value("one two")
    input_component.handle_input("\x17")  # Ctrl+W kills "two"

    input_component.set_value("first")
    input_component.handle_input("\x17")  # Ctrl+W kills "first"
    input_component.handle_input("\x19")  # Ctrl+Y
    assert input_component.get_value() == "first"


@pytest.mark.tonio
async def test_ends_a_yank_so_yank_pop_after_it_does_nothing():
    input_component = Input()
    input_component.set_value("one two")
    input_component.handle_input("\x17")  # Ctrl+W kills "two"
    input_component.handle_input("\x01")  # Ctrl+A
    input_component.handle_input("\x0b")  # Ctrl+K kills "one " as a second entry
    input_component.handle_input("\x19")  # Ctrl+Y yanks "one "

    input_component.set_value("abcdef")
    input_component.handle_input("\x1by")  # Alt+Y
    assert input_component.get_value() == "abcdef"


@pytest.mark.tonio
async def test_puts_the_cursor_after_a_shorter_value_that_replaces_a_longer_one():
    input_component = Input()
    input_component.set_value("hello world")
    input_component.handle_input("\x01")  # Ctrl+A
    input_component.handle_input("\x1b[C")  # Right arrow

    input_component.set_value("abc")
    input_component.handle_input("d")
    assert input_component.get_value() == "abcd"


# render


@pytest.mark.tonio
async def test_does_not_overflow_with_wide_cjk_and_fullwidth_text():
    width = 93
    cases = [
        "가나다라마바사아자차카타파하 한글 텍스트가 터미널 너비를 초과하면 크래시가 발생합니다 이것은 재현용 테스트입니다",
        "これはテスト文章です。日本語のテキストが正しく表示されるかどうかを確認するためのサンプルテキストです。あいうえお",
        "这是一段测试文本，用于验证中文字符在终端中的显示宽度是否被正确计算，如果不正确就会导致用户界面崩溃的问题",
        "ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ０１２３４５６７８９ａｂｃｄｅｆｇｈｉｊｋｌｍ",
    ]

    def move_start(input_component):
        input_component.handle_input("\x01")

    def move_middle(input_component):
        for _ in range(10):
            input_component.handle_input("\x1b[C")

    def move_end(input_component):
        input_component.handle_input("\x05")

    cursor_positions = [("start", move_start), ("middle", move_middle), ("end", move_end)]

    for text in cases:
        for label, move in cursor_positions:
            input_component = Input()
            input_component.set_value(text)
            input_component.focused = True
            move(input_component)

            line = input_component.render(width)[0]
            assert line
            assert visible_width(line) <= width, f"rendered line overflowed for {text} at {label}"


@pytest.mark.tonio
async def test_keeps_the_cursor_visible_when_horizontally_scrolling_wide_text():
    input_component = Input()
    width = 20
    text = "가나다라마바사아자차카타파하"
    input_component.set_value(text)
    input_component.focused = True
    input_component.handle_input("\x01")
    for _ in range(5):
        input_component.handle_input("\x1b[C")

    line = input_component.render(width)[0]
    assert line
    assert visible_width(line) <= width


# Kill ring


@pytest.mark.tonio
async def test_ctrl_w_saves_deleted_text_to_kill_ring_and_ctrl_y_yanks_it():
    input_component = Input()

    input_component.set_value("foo bar baz")
    # Move cursor to end
    input_component.handle_input("\x05")  # Ctrl+E

    input_component.handle_input("\x17")  # Ctrl+W - deletes "baz"
    assert input_component.get_value() == "foo bar "

    # Move to beginning and yank
    input_component.handle_input("\x01")  # Ctrl+A
    input_component.handle_input("\x19")  # Ctrl+Y
    assert input_component.get_value() == "bazfoo bar "


@pytest.mark.tonio
async def test_ctrl_w_preserves_ascii_punctuation_boundaries():
    input_component = Input()

    input_component.set_value("foo.bar")
    input_component.handle_input("\x05")  # Ctrl+E
    input_component.handle_input("\x17")  # Ctrl+W - deletes "bar"
    assert input_component.get_value() == "foo."

    input_component.set_value("foo:bar")
    input_component.handle_input("\x05")  # Ctrl+E
    input_component.handle_input("\x17")  # Ctrl+W - deletes "bar"
    assert input_component.get_value() == "foo:"


@pytest.mark.tonio
async def test_ctrl_w_handles_unicode_word_boundaries():
    input_component = Input()

    # "你好世界。你好，世界" segments as: 你好|世界|。|你好|，|世界
    input_component.set_value("你好世界。你好，世界")
    input_component.handle_input("\x05")  # Ctrl+E
    input_component.handle_input("\x17")  # Ctrl+W - deletes "世界"
    assert input_component.get_value() == "你好世界。你好，"
    input_component.handle_input("\x17")  # Ctrl+W - deletes "，"
    assert input_component.get_value() == "你好世界。你好"
    input_component.handle_input("\x17")  # Ctrl+W - deletes "你好"
    assert input_component.get_value() == "你好世界。"
    input_component.handle_input("\x17")  # Ctrl+W - deletes "。"
    assert input_component.get_value() == "你好世界"
    input_component.handle_input("\x17")  # Ctrl+W - deletes "世界"
    assert input_component.get_value() == "你好"
    input_component.handle_input("\x17")  # Ctrl+W - deletes "你好"
    assert input_component.get_value() == ""


@pytest.mark.tonio
async def test_ctrl_u_saves_deleted_text_to_kill_ring():
    input_component = Input()

    input_component.set_value("hello world")
    # Move cursor to after "hello "
    input_component.handle_input("\x01")  # Ctrl+A
    for _ in range(6):
        input_component.handle_input("\x1b[C")

    input_component.handle_input("\x15")  # Ctrl+U - deletes "hello "
    assert input_component.get_value() == "world"

    input_component.handle_input("\x19")  # Ctrl+Y
    assert input_component.get_value() == "hello world"


@pytest.mark.tonio
async def test_ctrl_k_saves_deleted_text_to_kill_ring():
    input_component = Input()

    input_component.set_value("hello world")
    input_component.handle_input("\x01")  # Ctrl+A
    input_component.handle_input("\x0b")  # Ctrl+K - deletes "hello world"

    assert input_component.get_value() == ""

    input_component.handle_input("\x19")  # Ctrl+Y
    assert input_component.get_value() == "hello world"


@pytest.mark.tonio
async def test_ctrl_y_does_nothing_when_kill_ring_is_empty():
    input_component = Input()

    input_component.set_value("test")
    input_component.handle_input("\x05")  # Ctrl+E
    input_component.handle_input("\x19")  # Ctrl+Y
    assert input_component.get_value() == "test"


@pytest.mark.tonio
async def test_alt_y_cycles_through_kill_ring_after_ctrl_y():
    input_component = Input()

    # Create kill ring with multiple entries
    input_component.set_value("first")
    input_component.handle_input("\x05")  # Ctrl+E
    input_component.handle_input("\x17")  # Ctrl+W - deletes "first"
    input_component.set_value("second")
    input_component.handle_input("\x05")  # Ctrl+E
    input_component.handle_input("\x17")  # Ctrl+W - deletes "second"
    input_component.set_value("third")
    input_component.handle_input("\x05")  # Ctrl+E
    input_component.handle_input("\x17")  # Ctrl+W - deletes "third"

    assert input_component.get_value() == ""

    input_component.handle_input("\x19")  # Ctrl+Y - yanks "third"
    assert input_component.get_value() == "third"

    input_component.handle_input("\x1by")  # Alt+Y - cycles to "second"
    assert input_component.get_value() == "second"

    input_component.handle_input("\x1by")  # Alt+Y - cycles to "first"
    assert input_component.get_value() == "first"

    input_component.handle_input("\x1by")  # Alt+Y - cycles back to "third"
    assert input_component.get_value() == "third"


@pytest.mark.tonio
async def test_alt_y_does_nothing_if_not_preceded_by_yank():
    input_component = Input()

    input_component.set_value("test")
    input_component.handle_input("\x05")  # Ctrl+E
    input_component.handle_input("\x17")  # Ctrl+W - deletes "test"
    input_component.set_value("other")
    input_component.handle_input("\x05")  # Ctrl+E

    # Type something to break the yank chain
    input_component.handle_input("x")
    assert input_component.get_value() == "otherx"

    input_component.handle_input("\x1by")  # Alt+Y - should do nothing
    assert input_component.get_value() == "otherx"


@pytest.mark.tonio
async def test_alt_y_does_nothing_if_kill_ring_has_one_entry():
    input_component = Input()

    input_component.set_value("only")
    input_component.handle_input("\x05")  # Ctrl+E
    input_component.handle_input("\x17")  # Ctrl+W - deletes "only"

    input_component.handle_input("\x19")  # Ctrl+Y - yanks "only"
    assert input_component.get_value() == "only"

    input_component.handle_input("\x1by")  # Alt+Y - should do nothing
    assert input_component.get_value() == "only"


@pytest.mark.tonio
async def test_consecutive_ctrl_w_accumulates_into_one_kill_ring_entry():
    input_component = Input()

    input_component.set_value("one two three")
    input_component.handle_input("\x05")  # Ctrl+E
    input_component.handle_input("\x17")  # Ctrl+W - deletes "three"
    input_component.handle_input("\x17")  # Ctrl+W - deletes "two "
    input_component.handle_input("\x17")  # Ctrl+W - deletes "one "

    assert input_component.get_value() == ""

    input_component.handle_input("\x19")  # Ctrl+Y
    assert input_component.get_value() == "one two three"


@pytest.mark.tonio
async def test_non_delete_actions_break_kill_accumulation():
    input_component = Input()

    input_component.set_value("foo bar baz")
    input_component.handle_input("\x05")  # Ctrl+E
    input_component.handle_input("\x17")  # Ctrl+W - deletes "baz"
    assert input_component.get_value() == "foo bar "

    input_component.handle_input("x")  # Typing breaks accumulation
    assert input_component.get_value() == "foo bar x"

    input_component.handle_input("\x17")  # Ctrl+W - deletes "x" (separate entry)
    assert input_component.get_value() == "foo bar "

    input_component.handle_input("\x19")  # Ctrl+Y - most recent is "x"
    assert input_component.get_value() == "foo bar x"

    input_component.handle_input("\x1by")  # Alt+Y - cycle to "baz"
    assert input_component.get_value() == "foo bar baz"


@pytest.mark.tonio
async def test_non_yank_actions_break_alt_y_chain():
    input_component = Input()

    input_component.set_value("first")
    input_component.handle_input("\x05")  # Ctrl+E
    input_component.handle_input("\x17")  # Ctrl+W
    input_component.set_value("second")
    input_component.handle_input("\x05")  # Ctrl+E
    input_component.handle_input("\x17")  # Ctrl+W
    input_component.set_value("")

    input_component.handle_input("\x19")  # Ctrl+Y - yanks "second"
    assert input_component.get_value() == "second"

    input_component.handle_input("x")  # Breaks yank chain
    assert input_component.get_value() == "secondx"

    input_component.handle_input("\x1by")  # Alt+Y - should do nothing
    assert input_component.get_value() == "secondx"


@pytest.mark.tonio
async def test_kill_ring_rotation_persists_after_cycling():
    input_component = Input()

    input_component.set_value("first")
    input_component.handle_input("\x05")  # Ctrl+E
    input_component.handle_input("\x17")  # deletes "first"
    input_component.set_value("second")
    input_component.handle_input("\x05")  # Ctrl+E
    input_component.handle_input("\x17")  # deletes "second"
    input_component.set_value("third")
    input_component.handle_input("\x05")  # Ctrl+E
    input_component.handle_input("\x17")  # deletes "third"
    input_component.set_value("")

    input_component.handle_input("\x19")  # Ctrl+Y - yanks "third"
    input_component.handle_input("\x1by")  # Alt+Y - cycles to "second"
    assert input_component.get_value() == "second"

    # Break chain and start fresh
    input_component.handle_input("x")
    input_component.set_value("")

    # New yank should get "second" (now at end after rotation)
    input_component.handle_input("\x19")  # Ctrl+Y
    assert input_component.get_value() == "second"


@pytest.mark.tonio
async def test_backward_deletions_prepend_forward_deletions_append_during_accumulation():
    input_component = Input()

    input_component.set_value("prefix|suffix")
    # Position cursor at "|"
    input_component.handle_input("\x01")  # Ctrl+A
    for _ in range(6):
        input_component.handle_input("\x1b[C")  # Move right 6

    input_component.handle_input("\x0b")  # Ctrl+K - deletes "|suffix" (forward)
    assert input_component.get_value() == "prefix"

    input_component.handle_input("\x19")  # Ctrl+Y
    assert input_component.get_value() == "prefix|suffix"


@pytest.mark.tonio
async def test_alt_d_deletes_word_forward_and_saves_to_kill_ring():
    input_component = Input()

    input_component.set_value("hello world test")
    input_component.handle_input("\x01")  # Ctrl+A

    input_component.handle_input("\x1bd")  # Alt+D - deletes "hello"
    assert input_component.get_value() == " world test"

    input_component.handle_input("\x1bd")  # Alt+D - deletes " world"
    assert input_component.get_value() == " test"

    # Yank should get accumulated text
    input_component.handle_input("\x19")  # Ctrl+Y
    assert input_component.get_value() == "hello world test"


@pytest.mark.tonio
async def test_alt_d_preserves_ascii_punctuation_boundaries():
    input_component = Input()

    input_component.set_value("foo.bar baz")
    input_component.handle_input("\x01")  # Ctrl+A
    input_component.handle_input("\x1bd")  # Alt+D - deletes "foo"
    assert input_component.get_value() == ".bar baz"
    input_component.handle_input("\x1bd")  # Alt+D - deletes "."
    assert input_component.get_value() == "bar baz"
    input_component.handle_input("\x1bd")  # Alt+D - deletes "bar"
    assert input_component.get_value() == " baz"


@pytest.mark.tonio
async def test_alt_d_handles_unicode_word_boundaries():
    input_component = Input()

    # "你好世界。你好，世界" segments as: 你好|世界|。|你好|，|世界
    input_component.set_value("你好世界。你好，世界")
    input_component.handle_input("\x01")  # Ctrl+A
    input_component.handle_input("\x1bd")  # Alt+D - deletes "你好"
    assert input_component.get_value() == "世界。你好，世界"
    input_component.handle_input("\x1bd")  # Alt+D - deletes "世界"
    assert input_component.get_value() == "。你好，世界"
    input_component.handle_input("\x1bd")  # Alt+D - deletes "。"
    assert input_component.get_value() == "你好，世界"
    input_component.handle_input("\x1bd")  # Alt+D - deletes "你好"
    assert input_component.get_value() == "，世界"
    input_component.handle_input("\x1bd")  # Alt+D - deletes "，"
    assert input_component.get_value() == "世界"
    input_component.handle_input("\x1bd")  # Alt+D - deletes "世界"
    assert input_component.get_value() == ""


@pytest.mark.tonio
async def test_handles_yank_in_middle_of_text():
    input_component = Input()

    input_component.set_value("word")
    input_component.handle_input("\x05")  # Ctrl+E
    input_component.handle_input("\x17")  # Ctrl+W - deletes "word"
    input_component.set_value("hello world")
    # Move to middle (after "hello ")
    input_component.handle_input("\x01")  # Ctrl+A
    for _ in range(6):
        input_component.handle_input("\x1b[C")

    input_component.handle_input("\x19")  # Ctrl+Y
    assert input_component.get_value() == "hello wordworld"


@pytest.mark.tonio
async def test_handles_yank_pop_in_middle_of_text():
    input_component = Input()

    # Create two kill ring entries
    input_component.set_value("FIRST")
    input_component.handle_input("\x05")  # Ctrl+E
    input_component.handle_input("\x17")  # Ctrl+W - deletes "FIRST"
    input_component.set_value("SECOND")
    input_component.handle_input("\x05")  # Ctrl+E
    input_component.handle_input("\x17")  # Ctrl+W - deletes "SECOND"

    # Set up "hello world" and position cursor after "hello "
    input_component.set_value("hello world")
    input_component.handle_input("\x01")  # Ctrl+A
    for _ in range(6):
        input_component.handle_input("\x1b[C")

    input_component.handle_input("\x19")  # Ctrl+Y - yanks "SECOND"
    assert input_component.get_value() == "hello SECONDworld"

    input_component.handle_input("\x1by")  # Alt+Y - replaces with "FIRST"
    assert input_component.get_value() == "hello FIRSTworld"


# Undo


@pytest.mark.tonio
async def test_does_nothing_when_undo_stack_is_empty():
    input_component = Input()

    input_component.handle_input("\x1b[45;5u")  # Ctrl+- (undo)
    assert input_component.get_value() == ""


@pytest.mark.tonio
async def test_coalesces_consecutive_word_characters_into_one_undo_unit():
    input_component = Input()

    for char in "hello world":
        input_component.handle_input(char)
    assert input_component.get_value() == "hello world"

    # Undo removes " world"
    input_component.handle_input("\x1b[45;5u")  # Ctrl+- (undo)
    assert input_component.get_value() == "hello"

    # Undo removes "hello"
    input_component.handle_input("\x1b[45;5u")  # Ctrl+- (undo)
    assert input_component.get_value() == ""


@pytest.mark.tonio
async def test_undoes_spaces_one_at_a_time():
    input_component = Input()

    for char in "hello  ":
        input_component.handle_input(char)
    assert input_component.get_value() == "hello  "

    input_component.handle_input("\x1b[45;5u")  # Ctrl+- (undo) - removes second " "
    assert input_component.get_value() == "hello "

    input_component.handle_input("\x1b[45;5u")  # Ctrl+- (undo) - removes first " "
    assert input_component.get_value() == "hello"

    input_component.handle_input("\x1b[45;5u")  # Ctrl+- (undo) - removes "hello"
    assert input_component.get_value() == ""


@pytest.mark.tonio
async def test_undoes_backspace():
    input_component = Input()

    for char in "hello":
        input_component.handle_input(char)
    input_component.handle_input("\x7f")  # Backspace
    assert input_component.get_value() == "hell"

    input_component.handle_input("\x1b[45;5u")  # Ctrl+- (undo)
    assert input_component.get_value() == "hello"


@pytest.mark.tonio
async def test_undoes_forward_delete():
    input_component = Input()

    for char in "hello":
        input_component.handle_input(char)
    input_component.handle_input("\x01")  # Ctrl+A - go to start
    input_component.handle_input("\x1b[C")  # Right arrow
    input_component.handle_input("\x1b[3~")  # Delete key
    assert input_component.get_value() == "hllo"

    input_component.handle_input("\x1b[45;5u")  # Ctrl+- (undo)
    assert input_component.get_value() == "hello"


@pytest.mark.tonio
async def test_undoes_ctrl_w_delete_word_backward():
    input_component = Input()

    for char in "hello world":
        input_component.handle_input(char)
    assert input_component.get_value() == "hello world"

    input_component.handle_input("\x17")  # Ctrl+W
    assert input_component.get_value() == "hello "

    input_component.handle_input("\x1b[45;5u")  # Ctrl+- (undo)
    assert input_component.get_value() == "hello world"


@pytest.mark.tonio
async def test_undoes_ctrl_k_delete_to_line_end():
    input_component = Input()

    for char in "hello world":
        input_component.handle_input(char)
    input_component.handle_input("\x01")  # Ctrl+A
    for _ in range(6):
        input_component.handle_input("\x1b[C")

    input_component.handle_input("\x0b")  # Ctrl+K
    assert input_component.get_value() == "hello "

    input_component.handle_input("\x1b[45;5u")  # Ctrl+- (undo)
    assert input_component.get_value() == "hello world"


@pytest.mark.tonio
async def test_undoes_ctrl_u_delete_to_line_start():
    input_component = Input()

    for char in "hello world":
        input_component.handle_input(char)
    input_component.handle_input("\x01")  # Ctrl+A
    for _ in range(6):
        input_component.handle_input("\x1b[C")

    input_component.handle_input("\x15")  # Ctrl+U
    assert input_component.get_value() == "world"

    input_component.handle_input("\x1b[45;5u")  # Ctrl+- (undo)
    assert input_component.get_value() == "hello world"


@pytest.mark.tonio
async def test_undoes_yank():
    input_component = Input()

    for char in "hello ":
        input_component.handle_input(char)
    input_component.handle_input("\x17")  # Ctrl+W - delete "hello "
    input_component.handle_input("\x19")  # Ctrl+Y - yank
    assert input_component.get_value() == "hello "

    input_component.handle_input("\x1b[45;5u")  # Ctrl+- (undo)
    assert input_component.get_value() == ""


@pytest.mark.tonio
async def test_undoes_paste_atomically():
    input_component = Input()

    input_component.set_value("hello world")
    input_component.handle_input("\x01")  # Ctrl+A
    for _ in range(5):
        input_component.handle_input("\x1b[C")

    # Simulate bracketed paste
    input_component.handle_input("\x1b[200~beep boop\x1b[201~")
    assert input_component.get_value() == "hellobeep boop world"

    # Single undo should restore entire pre-paste state
    input_component.handle_input("\x1b[45;5u")  # Ctrl+- (undo)
    assert input_component.get_value() == "hello world"


@pytest.mark.tonio
async def test_undoes_alt_d_delete_word_forward():
    input_component = Input()

    input_component.set_value("hello world")
    input_component.handle_input("\x01")  # Ctrl+A

    input_component.handle_input("\x1bd")  # Alt+D - deletes "hello"
    assert input_component.get_value() == " world"

    input_component.handle_input("\x1b[45;5u")  # Ctrl+- (undo)
    assert input_component.get_value() == "hello world"


@pytest.mark.tonio
async def test_cursor_movement_starts_new_undo_unit():
    input_component = Input()

    input_component.handle_input("a")
    input_component.handle_input("b")
    input_component.handle_input("c")
    input_component.handle_input("\x01")  # Ctrl+A - movement breaks coalescing
    input_component.handle_input("\x05")  # Ctrl+E
    input_component.handle_input("d")
    input_component.handle_input("e")
    assert input_component.get_value() == "abcde"

    # Undo removes "de" (typed after movement)
    input_component.handle_input("\x1b[45;5u")  # Ctrl+- (undo)
    assert input_component.get_value() == "abc"

    # Undo removes "abc"
    input_component.handle_input("\x1b[45;5u")  # Ctrl+- (undo)
    assert input_component.get_value() == ""


# pi #12727
@pytest.mark.tonio
async def test_accepts_shifted_xterm_modify_other_keys_and_kitty_csi_u_printable_input():
    input_component = Input()

    input_component.handle_input("\x1b[27;2;69~")  # modifyOtherKeys Shift+E
    input_component.handle_input("\x1b[27;2;34~")  # modifyOtherKeys "
    input_component.handle_input("\x1b[27;2;58~")  # modifyOtherKeys :
    input_component.handle_input("\x1b[97:65;2u")  # Kitty CSI-u Shift+A
    input_component.handle_input("\x1b[98u")  # Kitty CSI-u b
    input_component.handle_input("\x1b[27;5;69~")  # Ctrl+E (cursorLineEnd, must not insert)

    assert input_component.get_value() == 'E":Ab'


@pytest.mark.tonio
async def test_deletes_with_shift_backspace_and_shift_delete_like_the_editor():
    input_component = Input()
    input_component.set_value("abcdef")

    input_component.handle_input("\x1b[27;2;127~")  # modifyOtherKeys Shift+Backspace
    input_component.handle_input("\x1b[127;2u")  # Kitty CSI-u Shift+Backspace
    assert input_component.get_value() == "abcd"

    input_component.handle_input("\x1b[H")  # Home
    input_component.handle_input("\x1b[3;2~")  # Shift+Delete
    assert input_component.get_value() == "bcd"
