# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""What the window's parts share."""

from __future__ import annotations

import logging

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QScrollArea, QWidget

from lagoonviz.core import SESSION_EXTENSION

log = logging.getLogger("lagoonviz.gui.main_window")
SESSION_FILTER = f"LAGOON session (*{SESSION_EXTENSION});;All files (*)"
#: bump when the dock layout changes, so stale saved layouts are ignored
LAYOUT_VERSION = 6  # 5: the Run monitor; 6: the timeline alone at the bottom
#: the panels at the bottom that start hidden (View shows them; ticking time series or
#: free surface lines shows theirs): the timeline alone below the 3D view
HIDDEN_AT_START = ("plots", "profiles", "verticals", "run", "console")
#: the settings key of View → Wide set-up, and the share of the window it takes
WIDE_SETUP_KEY = "setup/wide"
WIDE_SETUP_SHARE = 0.56
#: the items the toolbar adds (the Add menu has them all)
#: items that cut a case's volume (made for the case of the selected item)
VOLUME_TOOLS = ("slice", "iso_surface", "iso_volume", "streamlines", "volume")
#: items added for an output chosen from a menu (Add menu, the toolbar button's
#: arrow): which free surface or bed, and what an iso-surface or iso-volume is of
CHOOSE_DATA = (
    "free_surface",
    "bathymetry",
    "iso_surface",
    "iso_volume",
    "slice",
    "streamlines",
    "statistics",
)
#: the window setting of the figure last shown in the 2D plots (its template, JSON)
PLOTS_KEY = "plots/template"
#: the window setting of the memory use mode (lagoonviz.core.memory)
MEMORY_KEY = "performance/memory"
TOOLBAR_KINDS = (
    "free_surface",
    "bathymetry",
    "volume",
    "slice",
    "iso_surface",
    "iso_volume",
    "series",
)
#: how often "Follow running simulation" looks for new output
FOLLOW_SECONDS = 5
QWIDGETSIZE_MAX = (1 << 24) - 1  # Qt's "no maximum size"


def _free_width(widget: QWidget) -> QScrollArea:
    """``widget`` in a frameless scroll area that scrolls only sideways, when the
    panel is narrower than the widget can be (its own scroll areas keep scrolling
    up and down)."""
    area = QScrollArea()
    area.setObjectName(f"{widget.objectName() or 'panel'}_width")
    area.setFrameShape(QScrollArea.Shape.NoFrame)
    area.setWidgetResizable(True)
    area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    area.setMinimumWidth(80)
    area.setWidget(widget)
    return area


def _truthy(value) -> bool:
    """A setting as a bool (QSettings hands back "true"/"false" from an ini file)."""
    if isinstance(value, str):
        return value.strip().lower() not in ("false", "0", "no", "")
    return bool(value)
