# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""File › New coupled case (gui.coupling_dialog)."""

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialogButtonBox  # noqa: E402

from lagoonviz.core.coupling import read_coupled  # noqa: E402
from lagoonviz.core.scenarios import SCENARIOS  # noqa: E402
from lagoonviz.gui.coupling_dialog import CouplingDialog  # noqa: E402


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def _flume(**values):
    return SCENARIOS["wave_flume"](solver="FNPF", depth=1.0, height=0.1, period=1.6, **values)


def test_a_box_is_dragged_and_the_case_made(app, tmp_path):
    flume = _flume().write(tmp_path / "flume")
    cfd = SCENARIOS["wave_flume"](solver="CFD").write(tmp_path / "other")
    dialog = CouplingDialog([cfd, flume], tmp_path)
    assert [dialog.source.itemText(n) for n in range(dialog.source.count())] == ["flume"]
    dialog.show()
    app.processEvents()
    ok = dialog.buttons.button(QDialogButtonBox.Ok)
    assert ok.isEnabled() and "CFD box" in dialog.view.toPlainText()
    sketch, start = dialog.sketch, dialog.widgets["x_start"].value()
    middle = QPoint(int(sketch._x(sum(dialog.spec.grid()[0][:2]) / 2)), sketch.height() // 2)
    by = QPoint(int(sketch._x(1.0) - sketch._x(0.0)), 0)  # 1 m
    QTest.mousePress(sketch, Qt.LeftButton, pos=middle)
    QTest.mouseMove(sketch, middle + by)
    QTest.mouseRelease(sketch, Qt.LeftButton, pos=middle + by)
    assert dialog.widgets["x_start"].value() == pytest.approx(start + 1.0, abs=0.1)
    # out of FNPF: said, and not to be made
    dialog.widgets["x_end"].setValue(500.0)
    assert dialog.errors and not ok.isEnabled()
    dialog.widgets["x_end"].setValue(17.0)
    dialog.folder.setText(str(tmp_path / "made"))
    dialog._create()
    assert dialog.result() == dialog.DialogCode.Accepted
    assert read_coupled(tmp_path / "made").main.name == "cfd"


def test_a_new_flume_is_kept_only_in_the_coupled_case(app, tmp_path):
    dialog = CouplingDialog([], tmp_path)
    assert not dialog.buttons.button(QDialogButtonBox.Ok).isEnabled()
    assert dialog.source_from(_flume())
    made = dialog.spec.fnpf
    dialog.folder.setText(str(tmp_path / "made"))
    dialog._create()
    assert not made.exists() and (tmp_path / "made" / "fnpf" / "ctrl.txt").is_file()
