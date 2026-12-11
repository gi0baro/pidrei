"""Mirror of pi mcp test/fixtures/escaping-launcher-server.mjs: a launcher that
hands its stdout and stderr to a helper outside its process group, then exits
when stdin closes."""

import os
import subprocess
import sys


helper = subprocess.Popen(
    [sys.executable, "-c", "import time\nwhile True:\n    time.sleep(1000)"],
    stdin=subprocess.DEVNULL,
    start_new_session=True,
)
sys.stderr.write(f"helper {helper.pid}\n")
sys.stderr.flush()
# Until stdin ends.
sys.stdin.buffer.read()
# `process.exit(0)`, without the interpreter teardown that warns about the still-running helper.
os._exit(0)
