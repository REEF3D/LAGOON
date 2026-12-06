# Architect: Hans Bihs
"""Solid colours: Colour by "Solid colour" and a colour chosen from swatches (the
paper palette, materials, recent, any), drawn everywhere the item's plain colour
is; one colour for every item of a kind in one undo step."""

import pytest
from reef3d_fixtures import make_run

from lagoonviz.core import Session
from lagoonviz.core.kinds import validate


@pytest.fixture
def session(tmp_path):
    s = Session()
    s.open_case(make_run(tmp_path / "moored", frames=3, volume=False, objects=True))
    return s


def test_a_solid_colour_is_drawn(session):
    bed = next(i for i in session.scene if i.kind == "bathymetry")
    data = session.data
    automatic = data.automatic_color(bed.id)
    assert data.display(bed.id, data.load(bed.id)).color == automatic
    session.set_property(bed.id, "variable", "elevation")
    session.set_solid_color(bed.id, "#6e6250")
    item = session.scene.get(bed.id)
    assert item.properties["variable"] == "none"  # a colour chosen: drawn in it
    shown = data.display(bed.id, data.load(bed.id))
    assert shown.values is None and shown.color == "#6e6250"
    assert data.automatic_color(bed.id) == automatic
    session.undo()
    assert session.scene.get(bed.id).properties["variable"] == "elevation"
    assert session.scene.get(bed.id).properties["solid_color"] == ""
    # written as #rrggbb, lower case; "" automatic; anything else refused
    assert validate("bathymetry", "solid_color", "ABC") == "#aabbcc"
    assert validate("bathymetry", "solid_color", " ") == ""
    with pytest.raises(ValueError):
        validate("bathymetry", "solid_color", "sandy")


def test_a_solid_colour_over_the_material(session):
    """A body's material gives its automatic colour; a solid colour wins."""
    body = next(i for i in session.scene if i.kind == "body")
    session.set_property(body.id, "material", "steel")
    assert session.data.automatic_color(body.id) == "#8f9aa6"
    session.set_solid_color(body.id, "#e07b39")
    shown = session.data.display(body.id, session.data.load(body.id))
    assert shown.color == "#e07b39" and shown.material == "steel"


def test_every_item_of_a_kind(session):
    case = next(i.id for i in session.scene if i.kind == "case")
    session.add_item("bathymetry", "Second bed", case=case)
    beds = [i.id for i in session.scene if i.kind == "bathymetry"]
    assert len(beds) == 2
    session.set_solid_color(beds[0], "#e7ddc7", same_kind=True)
    assert {session.scene.get(b).properties["solid_color"] for b in beds} == {"#e7ddc7"}
    session.undo()  # one step
    assert {session.scene.get(b).properties["solid_color"] for b in beds} == {""}


def test_the_properties_panel(qtbot, session):
    from lagoonviz.gui.bridge import SessionBridge
    from lagoonviz.gui.panels import colour_button
    from lagoonviz.gui.panels.colour_button import ColourButton
    from lagoonviz.gui.panels.properties import PropertiesPanel

    panel = PropertiesPanel(SessionBridge(session))
    qtbot.addWidget(panel)
    bed = next(i for i in session.scene if i.kind == "bathymetry")
    panel.show_item(bed.id)
    box = panel.editors["variable"]
    assert box.itemText(box.findData("none")) == "Solid colour"
    button = panel.editors["solid_color"]
    assert isinstance(button, ColourButton) and button.text().startswith("automatic")
    # coloured by a variable (a bed opens by its depth): no Colour row
    assert box.currentData() == "depth" and not panel._form.isRowVisible(button)
    box.setCurrentIndex(box.findData("none"))
    assert panel._form.isRowVisible(button)
    box.setCurrentIndex(box.findData("elevation"))
    assert not panel._form.isRowVisible(button)
    # a swatch chosen from the menu: Solid colour, the row back, the colour shown
    button.menu().aboutToShow.emit()
    assert any(a.text() == "More…" for a in button.menu().actions())
    paper = [a.defaultWidget() for a in button.menu().actions() if hasattr(a, "defaultWidget")]
    paper[0].buttons["#4f8fcf"].click()
    item = session.scene.get(bed.id)
    assert item.properties["solid_color"] == "#4f8fcf" and item.properties["variable"] == "none"
    assert panel._form.isRowVisible(button) and button.text() == "#4f8fcf"
    assert box.currentData() == "none"
    assert colour_button.RECENT[0] == "#4f8fcf"
    # the next menu offers it among the recent colours
    button.menu().aboutToShow.emit()
    titles = [
        a.defaultWidget().findChildren(type(panel.info))[0].text()
        for a in button.menu().actions()
        if hasattr(a, "defaultWidget") and a.defaultWidget() is not None
    ]
    assert titles == ["Paper", "Materials", "Recent"]
