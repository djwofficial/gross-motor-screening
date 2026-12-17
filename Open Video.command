#!/bin/bash
# Mac: double-click, pick a recorded video, and it plays in the score window like a live session:
# stick figure, every attempt detected and scored as it happens, all saved when the video ends.
# Same as: python -m app.ui --video clip.mp4 --device cpu --pose-mode lightweight --show-score
# Or from Terminal: ./"Open Video.command" path/to/clip.mp4
cd "$(dirname "$0")" || exit 1
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
VIDEO="$1"
if [ -n "$VIDEO" ]; then shift; fi
if [ -z "$VIDEO" ]; then
  VIDEO=$(osascript -e 'POSIX path of (choose file with prompt "Pick a video to screen" of type {"public.movie"})' 2>/dev/null)
fi
if [ -z "$VIDEO" ]; then
  echo "No video picked."
  exit 0
fi
echo "Video: $VIDEO"
"$PY" -m app.ui --video "$VIDEO" --device cpu --pose-mode lightweight --show-score "$@"
code=$?
if [ $code -ne 0 ]; then
  echo
  echo "The window stopped with an error (code $code). The lines above say why."
  read -r -n 1 -s -p "Press any key to close."
fi
exit $code
