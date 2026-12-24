# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""File › Case report (gui.report_dialog)."""

from PySide6.QtWidgets import QDialog
from test_run_page import window  # noqa: F401 - the window with stand-in programs

from lagoonviz.core.scenarios import WaveFlume
from lagoonviz.gui.report_dialog import ReportDialog


def test_a_report_of_an_open_case(window, tmp_path, monkeypatch):  # noqa: F811
    window.create_scenario_case(WaveFlume(), tmp_path / "flume_0.1")

    def choose(dialog):
        assert dialog.case.currentText() == "flume_0.1"
        assert dialog.target().name == "flume_0.1-report.docx"
        dialog.kind.setCurrentIndex(1)
        assert dialog.target().name == "flume_0.1-report.pdf"
        dialog.path.setText(str(tmp_path / "wave_1.5"))  # its point is no ending
        assert dialog.target().name == "wave_1.5.pdf"
        dialog.boxes["check"].setChecked(False)
        assert not dialog.parts().check and dialog.parts().sketch
        return QDialog.Accepted

    monkeypatch.setattr(ReportDialog, "exec", choose)
    window.act_report.trigger()
    assert (tmp_path / "wave_1.5.pdf").read_bytes().startswith(b"%PDF")
    # from the Run mode: the case of the run chosen
    job = window.run_page.queue.add(tmp_path / "flume_0.1")
    seen = []
    monkeypatch.setattr(ReportDialog, "exec", lambda d: seen.append(d.case.currentData()) or 0)
    window.run_page.reportRequested.emit(str(job.results))
    assert seen == [str((tmp_path / "flume_0.1").resolve())]
