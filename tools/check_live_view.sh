#!/usr/bin/env bash
# Architect: Hans Bihs
#
# The live tests: LAGOON's real 3D view driven as a person drives it (the wheel,
# drags, a pinch, keys; tests/live). Run after any change to the GUI:
#
#     tools/check_live_view.sh            # all of them
#     tools/check_live_view.sh -k zoom    # some (pytest's -k)
#
# On a Mac: in the real window system (windows open and close for a moment).
# On Linux without a screen: under a virtual screen (Xvfb) with Mesa's software
# GPU (apt install xvfb mesa-vulkan-drivers libxcb-cursor0).
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
cd "$here"
export PYTHONPATH="src:lagoon-format/src:tests${PYTHONPATH:+:$PYTHONPATH}"
unset LAGOON_NO_GPU
python="${PYTHON:-python3}"
[ -x .venv/bin/python ] && python="${PYTHON:-.venv/bin/python}"
if [ "$(uname)" = "Darwin" ]; then
    export QT_QPA_PLATFORM=cocoa
    exec "$python" -m pytest -q -p no:cacheprovider tests/live "$@"
fi
export QT_QPA_PLATFORM=xcb
if [ -n "${DISPLAY:-}" ]; then
    exec "$python" -m pytest -q -p no:cacheprovider tests/live "$@"
fi
exec xvfb-run -a -s "-screen 0 1600x1000x24" \
    "$python" -m pytest -q -p no:cacheprovider tests/live "$@"
