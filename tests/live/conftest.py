# Architect: Hans Bihs
"""Live tests: LAGOON's real 3D view, driven as a person drives it (live.py).

They need a real 3D view (a GPU, or Mesa's software Vulkan driver under a virtual
screen, Xvfb): where LAGOON shows its placeholder (Qt's offscreen platform,
LAGOON_NO_GPU) they are skipped. ``tools/check_live_view.sh`` runs them.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


def pytest_collection_modifyitems(config, items):
    from lagoonviz.gui.panels.viewport import gpu_unavailable_reason

    reason = gpu_unavailable_reason()
    if reason is None:
        return
    skip = pytest.mark.skip(reason=f"live 3D view tests: {reason} (tools/check_live_view.sh)")
    here = Path(__file__).parent
    for item in items:
        if here in Path(str(item.fspath)).parents:
            item.add_marker(skip)


@pytest.fixture
def live(qtbot, tmp_path, reef3d_run):
    """A main window with the test run open, its 3D view framed: a LiveView."""
    from live import LiveView
    from PySide6.QtCore import QSettings

    from lagoonviz.core import Session
    from lagoonviz.gui.main_window import MainWindow
    from lagoonviz.gui.panels.viewport import Viewport3D

    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    window = MainWindow(Session(), settings=settings)
    window.ask_before_discard = False
    qtbot.addWidget(window)
    window.resize(1200, 800)
    window.show()
    if not isinstance(window.viewport, Viewport3D):
        pytest.skip("no real 3D view here")
    window.open_case(reef3d_run)
    view = LiveView(window)
    view.wait_for_data()
    view.viewport.frame("perspective")
    view.settle()
    return view
