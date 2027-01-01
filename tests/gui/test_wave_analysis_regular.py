# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The reflection of regular waves in the wave analysis."""

from campaign_fixtures import write_run
from test_run_page import window  # noqa: F401 - the window with stand-in programs

from lagoonviz.core.scenarios import WaveFlume


def test_reflection_of_regular_waves_in_the_wave_analysis(window, qtbot, tmp_path):  # noqa: F811
    """View → Wave analysis: spectra of a few regular waves say why there is no Kr; at
    their period there is one."""
    from lagoonviz.gui.wave_analysis import WaveAnalysisDialog

    run = WaveFlume(height=0.05, period=1.6).write(tmp_path / "flume")
    write_run(run, 0.05, 1.6)
    window.open_case(run)
    dialog = WaveAnalysisDialog(window.session)
    qtbot.addWidget(dialog)
    dialog.tabs.setCurrentIndex(1)
    for k, name in enumerate(("P1", "P2", "P3")):
        box = dialog.gauge_boxes[k]
        box.setCurrentIndex(next(i for i in range(box.count()) if name in box.itemText(i)))
    for box, x in zip(dialog.position_boxes, (7.3, 15.6, 24.0), strict=True):
        box.setValue(x)
    dialog.depth.setValue(1.0)
    dialog.start.setValue(24.0)
    dialog.compute()
    assert "too short" in dialog.message.text() and not dialog.reflection_result.text()
    dialog.regular.setValue(1.6)
    dialog.compute()
    assert "= 0.25" in dialog.reflection_result.text() and not dialog.message.text()
