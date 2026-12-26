# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""File › Case report: which case, what the report has in it, Word or PDF
(``lagoonviz.gui.report_writer``)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from lagoonviz.core.report import Parts


class ReportDialog(QDialog):
    """What goes into a case's report (module doc). ``cases``: [(name, folder)]."""

    def __init__(self, cases, view: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("reportDialog")
        self.setWindowTitle("Case report")
        self.setMinimumWidth(560)
        self.case = QComboBox()
        self.case.setObjectName("reportCase")
        for name, folder in cases:
            self.case.addItem(name, str(folder))
        self.title = QLineEdit()
        self.title.setPlaceholderText("the case's name")
        self.boxes: dict[str, QCheckBox] = {}
        parts = QVBoxLayout()
        for name, text, on, help_ in (
            ("sketch", "Sketch of the set-up", True, "Plan and side view with zones and gauges"),
            ("settings", "Settings in plain words", True, "What the input files say, by area"),
            ("check", "Check of the input", True, "What the input check finds, the grid"),
            ("results", "Results", True, "The run, the main numbers and time series"),
            (
                "water",
                "Discharge and flood",
                True,
                "The discharge through the lines placed in the case, the balance of its areas and "
                "the land that was flooded; the outputs are read for it unless the "
                "post-processing has done so",
            ),
            ("view", "The 3D view as it is now", view, "Turn it as you want it first"),
            ("files", "The input files", False, "control.txt and ctrl.txt at the end"),
        ):
            box = QCheckBox(text)
            box.setObjectName(f"report_{name}")
            box.setChecked(on)
            box.setToolTip(help_)
            self.boxes[name] = box
            parts.addWidget(box)
        self.boxes["view"].setEnabled(view)
        self.path = QLineEdit()
        self.path.setObjectName("reportPath")
        browse = QPushButton("Choose…")
        browse.clicked.connect(self._browse)
        self.kind = QComboBox()
        self.kind.setObjectName("reportKind")
        self.kind.addItem("Word (.docx)", ".docx")
        self.kind.addItem("PDF", ".pdf")
        self.kind.currentIndexChanged.connect(self._kind_chosen)
        where = QHBoxLayout()
        where.addWidget(self.path, 1)
        where.addWidget(browse)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        form.addRow("Case", self.case)
        form.addRow("Title", self.title)
        form.addRow("With", parts)
        form.addRow("As", self.kind)
        form.addRow("File", where)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.buttons)
        self.case.currentIndexChanged.connect(self._case_chosen)
        self._case_chosen()

    def _case_chosen(self, *_args) -> None:
        folder = Path(self.case.currentData() or ".")
        self.path.setText(str(folder / f"{folder.name}-report{self.kind.currentData()}"))

    def _kind_chosen(self, *_args) -> None:
        text = self.path.text().strip()
        for kind in (".docx", ".pdf"):
            text = text[: -len(kind)] if text.lower().endswith(kind) else text
        self.path.setText(text + str(self.kind.currentData()))

    def _browse(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save the report", self.path.text(), "Word (*.docx);;PDF (*.pdf)"
        )
        if path:
            chosen = Path(path)
            at = self.kind.findData(chosen.suffix.lower())
            if at >= 0:
                self.kind.setCurrentIndex(at)
            self.path.setText(path)
            self._kind_chosen()

    def target(self) -> Path:
        path = Path(self.path.text().strip()).expanduser()
        kind = str(self.kind.currentData())
        # (a name with a point in it, "flume_0.1", keeps it)
        return path if path.suffix.lower() == kind else path.with_name(path.name + kind)

    def parts(self) -> Parts:
        on = {name: box.isChecked() for name, box in self.boxes.items()}
        return Parts(
            on["sketch"], on["settings"], on["check"], on["results"], on["files"], water=on["water"]
        )

    @property
    def with_view(self) -> bool:
        return self.boxes["view"].isChecked() and self.boxes["view"].isEnabled()


__all__ = ["ReportDialog"]
