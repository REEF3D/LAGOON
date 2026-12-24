# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The forces on floating bodies as arrows (lagoonviz.core.force_arrows)."""

import pytest
from harbour_case import make

from lagoonviz.core import Session
from lagoonviz.core.force_arrows import arrows, force_text, loads
from lagoonviz.core.legend import colour_bars
from lagoonviz.core.looks import drawn_natural, sea_options


@pytest.fixture
def forced(tmp_path):
    """The small harbour with the 6DOF files of its ship and a CORAL output of the buoy."""
    folder = make(tmp_path / "harbour")
    (folder / "coral.txt").write_text("rho 1000\nfluid_coupling origin 100 50 5 record w.jrn\n")
    out = folder / "REEF3D_SFLOW_6DOF"
    out.mkdir()
    (out / "REEF3D_6DOF_forces_0.dat").write_text(
        "time \t Fx \t Fy \t Fz\n0 \t 3e5 \t 4e5 \t 9e9\n1 \t -1e6 \t 0 \t 9e9\n"
    )
    (out / "REEF3D_6DOF_position_0.dat").write_text(
        "time \t XG \t YG \t ZG\n0 \t 0 \t 60 \t 5\n1 \t 10 \t 60 \t 5\n"
    )
    (folder / "REEF3D_CORAL").mkdir()
    (folder / "REEF3D_CORAL" / "berth.dat").write_text(
        "# t b_x b_y b_z flow_b_Fx flow_b_Fy\n0 -100 -90 0 0 -500\n1 -100 -90 0 0 250\n"
    )
    session = Session()
    session.open_case(folder)
    return session


def test_the_bodies_whose_force_is_known(forced):
    found = {load.name: load for load in loads(forced)}
    assert set(found) == {"Body 0", "b"}
    assert found["Body 0"].most == pytest.approx(1e6) and found["b"].most == pytest.approx(500)
    first = {a.name: a for a in arrows(list(found.values()), 0.0)}
    ship, buoy = first["Body 0"], first["b"]
    assert ship.at == (0.0, 60.0, 5.0) and ship.direction == pytest.approx((0.6, 0.8))
    assert ship.share == pytest.approx(0.5) and ship.text == "500 kN"
    assert buoy.at == (0.0, -40.0, 5.0) and buoy.direction == (0.0, -1.0)  # CORAL's origin
    assert arrows(list(found.values()), 9.0) == []  # after the record


def test_forces_as_people_say_them():
    assert [force_text(v) for v in (1.234e6, 850e3, 47310.0, 12.0)] == [
        "1.23 MN",
        "850 kN",
        "47.3 kN",
        "12 N",
    ]


def test_results_on_the_water_have_their_colour_bar(forced):
    def bars():
        return [b.item_id for b in colour_bars(forced, look="harbour")]

    assert bars() == []
    forced.set_sea_look(results=0.4)
    assert bars() == ["free_surface-1"]
    forced.set_sea_look(results=0, lines=True)
    assert bars() == ["free_surface-1"]
    assert drawn_natural("harbour", "mooring", True, sea_options())
    assert not drawn_natural("harbour", "mooring", True, sea_options({"loads": True}))
    assert drawn_natural("harbour", "bathymetry", True, sea_options({"results": 1}))
