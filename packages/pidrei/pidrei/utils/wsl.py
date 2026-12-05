"""Mirror of pi coding-agent src/utils/wsl.ts."""

import os
import re
import sys


def is_wsl_blocking(platform: str = sys.platform, env=None) -> bool:
    """Whether this process runs inside Windows Subsystem for Linux.

    The WSL variables are only set in shells started through `wsl.exe`. Processes started by a systemd service
    (for example a terminal running as a user service) lack them, so the kernel release is the fallback.

    Blocking (reads `/proc/version`): async callers offload it.
    """
    if platform != "linux":
        return False

    env = env if env is not None else os.environ
    if env.get("WSL_DISTRO_NAME") or env.get("WSL_INTEROP") or env.get("WSLENV"):
        return True

    try:
        # `errors="replace"`: pi's UTF-8 read replaces invalid bytes instead of failing.
        with open("/proc/version", encoding="utf-8", errors="replace") as f:
            release = f.read()
        return re.search(r"microsoft|wsl", release, re.IGNORECASE) is not None
    except OSError:
        return False
