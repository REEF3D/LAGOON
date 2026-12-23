# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Headers in menus: a line in bold over the entries of a section, which cannot be
chosen (QMenu.addSection shows no text in a Mac's menu bar)."""

from __future__ import annotations

import sys

from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMenu

#: a menu's headers, as a property of its QMenu
_HEADERS = "lagoonHeaders"


def add_header(menu: QMenu, text: str) -> QAction:
    """A new section of ``menu``: a separator unless it is the first, then ``text`` in
    bold."""
    if menu.actions():
        menu.addSeparator()
    action = menu.addAction(text)
    font = menu.font()
    font.setBold(True)
    action.setFont(font)
    action.setEnabled(False)
    if sys.platform == "darwin":
        # Qt does not hand an action's font on to the Mac's own menus, and writes the
        # plain title again when it updates them: made bold each time the menu opens
        headers = [*(menu.property(_HEADERS) or []), text]
        menu.setProperty(_HEADERS, headers)
        if len(headers) == 1:
            menu.aboutToShow.connect(lambda: _embolden(menu))
    return action


def _embolden(menu: QMenu) -> None:
    from lagoonviz.gui.macos import bold_menu_items

    bold_menu_items(menu.title().replace("&", ""), list(menu.property(_HEADERS) or []))


__all__ = ["add_header"]
