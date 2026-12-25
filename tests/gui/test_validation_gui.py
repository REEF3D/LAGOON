# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Run mode › Validation… (gui.validation): cases ticked, run, and held against their
references."""

import math

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog
from test_run_page import window  # noqa: F401 - the window with stand-in programs

from lagoonviz.core import validation
from lagoonviz.gui.validation import ValidationDialog


def _write_waves(run, factor):
    """The gauges of the regular wave case, ``factor`` times the theory."""
    folder = run / "REEF3D_FNPF_WSF"
    folder.mkdir()
    t = np.arange(0.0, 24.0, 0.02)
    eta = 0.03 * np.cos(2 * math.pi * t / 1.5)
    head = "number of gauges:  3\n\nx_coord     y_coord\n1\t 4\t 0\n2\t 7\t 0\n3\t 10\t 0\n\n\n"
    for name, size in (("HG", factor), ("HG-THEORY", 1.0)):
        np.savetxt(
            folder / f"REEF3D-FNPF-WSF-{name}.dat",
            np.column_stack([t, *[size * eta] * 3]),
            fmt="%.8g",
            delimiter="\t",
            header=head + "time\tP1\tP2\tP3\n",
            comments="",
        )


def test_from_the_library_to_the_outcome(window, qtbot, tmp_path, monkeypatch):  # noqa: F811
    window.set_mode("run")
    page = window.run_page
    page.settings.setValue("run/validations", str(tmp_path / "checks"))
    page.queue.paused = True

    def choose(dialog):
        assert "agree" not in dialog.said.text() and dialog.ok.isEnabled()
        for item in dialog._items():
            wanted = item.data(0, Qt.UserRole) == ("regular_wave", "FNPF")
            item.setCheckState(0, Qt.Checked if wanted else Qt.Unchecked)
        assert dialog.said.text().startswith("1 run,")
        dialog.name.setText("first")
        return QDialog.Accepted

    monkeypatch.setattr(ValidationDialog, "exec", choose)
    page.validation_button.click()
    page.wait()
    suite = tmp_path / "checks" / "first"
    assert validation.is_suite(suite) and page.campaign == str(suite.resolve())
    (job,) = page.queue.campaigns()[page.campaign]
    actions = {a.text(): a for a in page.campaign_menu(page.campaign).actions()}
    assert not actions["Add runs…"].isEnabled()
    _write_waves(job.folder, 1.02)
    page.results_button.click()
    view = page.validation_view
    assert page.results_shown and page.middle.currentWidget() is view
    view.wait()
    assert view.table.item(0, 2).text() == "✓ agrees" and "1 of 1" in view.said.text()
    assert len(view.plot.curves) == 2
    view.plot.repaint()
    # once more, with another REEF3D: what has moved
    _folder, (run,) = validation.make_suite(
        tmp_path / "checks", "second", [(validation.CASES["regular_wave"], "FNPF")]
    )
    _write_waves(run, 1.09)
    page.open_campaign(run.parent)
    page.wait()
    page.show_results()
    view.with_box.setCurrentIndex(view.with_box.findText("first"))
    view.wait()
    assert view.table.item(0, 2).text() == "✗ differs"
    assert view.table.item(0, 8).text() == "+2 %" and view.table.item(0, 9).text() == "+7"
