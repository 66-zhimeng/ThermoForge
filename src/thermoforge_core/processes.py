"""Options for non-interactive background children on each platform."""

import os
import subprocess


def background_process_options(*, independent: bool = False) -> dict:
    if os.name != "nt":
        return {"start_new_session": True} if independent else {}
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = subprocess.SW_HIDE
    # CREATE_NO_WINDOW is ignored when combined with DETACHED_PROCESS.
    return {"creationflags": subprocess.CREATE_NO_WINDOW, "startupinfo": startup}
