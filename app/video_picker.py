"""The system's own "open file" dialog for the Load video button (no new dependency).

Mac: osascript (AppleScript `choose file`). Windows: PowerShell + WinForms OpenFileDialog.
Linux: zenity, when installed. tkinter is not used: it fights OpenCV's window for the Mac
main thread.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

PROMPT = "Pick a video to screen"
VIDEO_EXTENSIONS = ("mp4", "mov", "avi", "mkv", "m4v")

_MAC = [
    "osascript",
    "-e",
    "activate",  # bring the dialog in front of the OpenCV window
    "-e",
    f'POSIX path of (choose file with prompt "{PROMPT}" of type {{"public.movie"}})',
]
_WIN_PS = (
    "Add-Type -AssemblyName System.Windows.Forms; "
    "$owner = New-Object System.Windows.Forms.Form -Property @{TopMost = $true}; "
    "$d = New-Object System.Windows.Forms.OpenFileDialog; "
    f"$d.Title = '{PROMPT}'; "
    "$d.Filter = 'Videos|" + ";".join(f"*.{e}" for e in VIDEO_EXTENSIONS) + "|All files|*.*'; "
    "if ($d.ShowDialog($owner) -eq 'OK') { $d.FileName }"
)


def _command() -> list[str] | None:
    if sys.platform == "darwin":
        return _MAC
    if sys.platform == "win32":
        return ["powershell", "-NoProfile", "-STA", "-Command", _WIN_PS]
    if shutil.which("zenity"):
        pattern = " ".join(f"*.{e}" for e in VIDEO_EXTENSIONS)
        return [
            "zenity",
            "--file-selection",
            f"--title={PROMPT}",
            f"--file-filter=Videos | {pattern}",
        ]
    return None


def available() -> bool:
    """True if this computer has a dialog to pick a file with."""
    return _command() is not None


def pick_video() -> Path | None:
    """Show the dialog and wait; the chosen file, or None (cancelled or no dialog)."""
    cmd = _command()
    if cmd is None:
        return None
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError:
        return None
    path = done.stdout.strip()
    return Path(path) if done.returncode == 0 and path else None
