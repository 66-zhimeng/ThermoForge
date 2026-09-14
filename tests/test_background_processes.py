"""Exercise actual Windows process creation without starting research or Codex."""
import json
import os
import subprocess
import sys

import pytest

from thermoforge_core.processes import background_process_options


@pytest.mark.skipif(os.name != "nt", reason="Windows console behavior")
@pytest.mark.parametrize("independent", [False, True])
def test_background_child_has_no_console_and_preserves_output(independent):
    probe = (
        "import ctypes,json,sys; "
        "print(json.dumps({'console':bool(ctypes.windll.kernel32.GetConsoleWindow()),"
        "'stdin':sys.stdin.read()})); print('diagnostic',file=sys.stderr)"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], stdin=subprocess.DEVNULL,
        capture_output=True, text=True, timeout=10, check=True,
        **background_process_options(independent=independent),
    )
    assert json.loads(result.stdout) == {"console": False, "stdin": ""}
    assert result.stderr.strip() == "diagnostic"
