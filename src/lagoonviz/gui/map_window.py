# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""File → Export to map or GIS: one item as a file (:mod:`lagoonviz.gui.map_dialog`), or a set
of maps of the whole run (:mod:`lagoonviz.gui.gis_dialog`), a tab each."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QTabWidget, QVBoxLayout, QWidget


class MapExport(QDialog):
    """The two exports side by side; what either is closed with closes the window."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("mapExport")
        self.setWindowTitle("Export to map or GIS")
        self.tabs = QTabWidget()
        self.tabs.setObjectName("mapExportTabs")
        layout = QVBoxLayout(self)
        layout.addWidget(self.tabs)

    def add(self, page: QDialog, title: str, help_: str) -> None:
        page.setWindowFlags(Qt.Widget)
        page.finished.connect(self.done)
        self.tabs.setTabToolTip(self.tabs.addTab(page, title), help_)


__all__ = ["MapExport"]
