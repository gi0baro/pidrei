"""Mirror of pi mcp test/fixtures/exiting-wrapper-server.mjs: starts a helper
with pipes of its own (none of the server's), then exits while the helper
keeps running.

pidrei-only: the helper inherits a connection to the loopback port given as
the first argument, the test's own watch on it (the fixture's copy closes at
its exit). The connection is made before the helper starts, so it exists
however soon the helper is killed.
"""

import os
import socket
import subprocess
import sys
import time


watch = socket.create_connection(("127.0.0.1", int(sys.argv[1])))
helper = subprocess.Popen(
    [sys.executable, "-c", "import time\nwhile True:\n    time.sleep(1000)"],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    pass_fds=(watch.fileno(),),
)
sys.stderr.write(f"helper {helper.pid}\n")
sys.stderr.flush()
time.sleep(0.05)
# `process.exit(0)`, without the interpreter teardown that warns about the still-running helper.
os._exit(0)
