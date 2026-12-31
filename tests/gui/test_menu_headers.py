# Architect: Hans Bihs
"""Headers in menus (gui.menus): the sections of View > Viewport look, in bold and not to
be chosen; on a Mac its own menu's items made bold (gui.macos)."""

import sys

import pytest
from PySide6.QtCore import QSettings

from lagoonviz.core import Session
from lagoonviz.gui.main_window import MainWindow


def test_the_looks_sections(qtbot, tmp_path):
    window = MainWindow(Session(), settings=QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat))
    qtbot.addWidget(window)
    menu = window.look_actions["studio"].parent()
    entries = [None if a.isSeparator() else a for a in menu.actions()]
    headers = [a.text() for a in entries if a is not None and not a.isEnabled()]
    assert headers == ["LAGOON, plain", "LAGOON, natural water", "Blender"]
    assert all(a.font().bold() for a in entries if a is not None and a.text() in headers)
    texts = ["-" if a is None else a.text() for a in entries]
    at = texts.index("Blender")
    # a separator and the header between Wave basin and Open ocean
    assert texts[at - 2 : at + 2] == [
        "Wave basin (cinematic)",
        "-",
        "Blender",
        "Open ocean (cinematic)",
    ]
    window.look_actions["ocean"].trigger()
    assert [n for n, a in window.look_actions.items() if a.isChecked()] == ["ocean"]


@pytest.mark.skipif(sys.platform != "darwin", reason="a Mac's own menus")
def test_bold_items_of_a_macs_menu():
    from lagoonviz.gui.macos import _bold_items, _find_menu, _Runtime

    rt = _Runtime()

    def new(name):
        return rt.send0(rt.send0(rt.cls(name), rt.sel("alloc")), rt.sel("init"))

    bar, look = new("NSMenu"), new("NSMenu")
    for menu, titles in ((bar, ["Viewport look"]), (look, ["Blender", "Harbour"])):
        for title in titles:
            item = new("NSMenuItem")
            rt.send1(item, rt.sel("setTitle:"), rt.ns(title))
            rt.send1(menu, rt.sel("addItem:"), item)
    rt.send1(rt.item_at(bar, rt.sel("itemAtIndex:"), 0), rt.sel("setSubmenu:"), look)
    assert _find_menu(rt, bar, "Viewport look") == look
    assert _find_menu(rt, bar, "Memory use") is None
    assert _bold_items(rt, look, {"Blender"}) == 1
    header, plain = (rt.item_at(look, rt.sel("itemAtIndex:"), k) for k in (0, 1))
    assert rt.send0(header, rt.sel("attributedTitle"))
    assert not rt.send0(plain, rt.sel("attributedTitle"))
