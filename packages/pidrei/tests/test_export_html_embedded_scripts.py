"""Mirror of pi coding-agent test/export-html-embedded-scripts.test.ts (#12608).

pi exports once in `beforeAll`; here each case exports its own session.
pi's `vendor/marked-cjk-friendly.min.js` is `vendor/marked_cjk_friendly.min.js`
here.
"""

import json
from datetime import UTC, datetime

import pytest
from tonio.colored import fs

from pidrei.config import get_export_template_dir
from pidrei.core.export_html import export_from_file
from pidrei.core.session_manager import CURRENT_SESSION_VERSION
from pidrei.modes.interactive.theme import init_theme


async def _export(tmp_path) -> str:
    await init_theme("dark")
    header = {
        "type": "session",
        "version": CURRENT_SESSION_VERSION,
        "id": "embedded-scripts-test",
        "timestamp": datetime.fromtimestamp(0, UTC).isoformat().replace("+00:00", "Z"),
        "cwd": str(tmp_path),
    }
    session_path = str(tmp_path / "session.jsonl")
    await fs.Path(session_path).write_text(f"{json.dumps(header)}\n", encoding="utf-8")
    output_path = await export_from_file(session_path, {"outputPath": str(tmp_path / "out.html")})
    return await fs.Path(output_path).read_text(encoding="utf-8")


@pytest.mark.tonio
async def test_keeps_the_dollar_sign_in_the_header_cost(tmp_path):
    html = await _export(tmp_path)

    assert "$${totalCost.toFixed(3)}" in html


@pytest.mark.tonio
@pytest.mark.parametrize(
    "path",
    ["template.js", "vendor/marked.min.js", "vendor/marked_cjk_friendly.min.js", "vendor/highlight.min.js"],
)
async def test_embeds_unchanged(tmp_path, path):
    html = await _export(tmp_path)

    assert await (fs.Path(get_export_template_dir()) / path).read_text(encoding="utf-8") in html
