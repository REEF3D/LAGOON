# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The set-up's plain words: what the Guided view shows below Expert has them, they fit
the command catalogue, and they say when a setting counts with the others."""

import importlib.util
import json
from pathlib import Path

import pytest

from lagoonviz.core.data.controlfile import ControlFile
from lagoonviz.core.data.gui_schema import GuiSchema
from lagoonviz.core.data.plain import counts, find, parse_when, plain, value_counts, why_not

ROOT = Path(__file__).resolve().parents[2]


def tool():
    path = ROOT / "tools" / "plain_words.py"
    spec = importlib.util.spec_from_file_location("plain_words_tool", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def files(ctrl="", control=""):
    return {
        "ctrl.txt": ControlFile("ctrl.txt", ctrl),
        "control.txt": ControlFile("control.txt", control),
    }


@pytest.mark.sources
def test_the_words_fit_the_catalogue_and_are_made():
    made = tool()
    words = made.read()
    assert made.problems(words) == []
    data = json.loads((made.CATALOG / "plain.json").read_text(encoding="utf-8"))
    assert {k: data[k] for k in words} == words  # python tools/plain_words.py was run
    assert sum(len(v) for v in words.values()) > 450


def test_every_setting_below_expert_has_words():
    schema = GuiSchema.load()
    left = [e.key for e in schema.entries.values()
            if e.level in ("Basic", "Standard") and plain(*e.key) is None]  # fmt: skip
    assert left == []
    for node in schema.walk():  # and what switches a page on
        key = node.switch_key()
        assert key is None or plain(*key) is not None, node.id


def test_conditions():
    assert parse_when("") == ()
    groups = parse_when("B 90 >0 and B 92 31-59 or solver SEASTATE")
    assert [len(g) for g in groups] == [2, 1]
    assert parse_when("C: B 101 5,6")[0][0].file == "control.txt"
    for wrong in ("B90 1", "B 90 = 1", "B 90 1 2", "B 90 x"):
        with pytest.raises(ValueError, match="not a condition"):
            parse_when(wrong)


def test_what_counts():
    sea = files("A 10 3\nB 90 1\nB 92 31\nB 85 2\n")
    assert counts("ctrl.txt", "B 88", sea, "FNPF")
    assert not counts("ctrl.txt", "B 131", sea, "FNPF")  # no spreading (B 130)
    assert counts("ctrl.txt", "B 88", files("B 90 1\nB 92 31\nB 85 22\n"))
    pierson = files("B 90 1\nB 92 31\n")  # B 85 not given: its default 1
    assert not counts("ctrl.txt", "B 88", pierson)
    assert why_not("ctrl.txt", "B 88", pierson) == "Spectrum (B 85) 2, 21 or 22"
    assert why_not("ctrl.txt", "B 88", sea) == ""
    assert "Waves (B 90) on" in why_not("ctrl.txt", "B 92", files())
    # defaults that are on, control.txt, the solver, given at all
    assert counts("ctrl.txt", "A 341", files(), "FNPF")  # A 343 is 1
    assert not counts("ctrl.txt", "N 47", files("N 48 0\n"))
    assert counts("ctrl.txt", "N 47", files("N 48 2\n"))  # FNPF: a share of the grid's limit
    assert not counts("control.txt", "B 116", files("", "B 103 1\n"))
    assert counts("control.txt", "B 116", files("", "B 103 5\n"))
    assert counts("ctrl.txt", "P 182", files(), "SFLOW")
    assert not counts("ctrl.txt", "P 182", files(), "CFD")
    assert not counts("ctrl.txt", "X 205", files()) and counts(
        "ctrl.txt", "X 205", files("X 206 0 5\n")
    )
    # a single value: a solitary wave has no period
    wave = files("B 90 1\nB 92 9\n")
    assert value_counts("ctrl.txt", "B 93", 0, wave) and not value_counts(
        "ctrl.txt", "B 93", 1, wave
    )
    assert counts("ctrl.txt", "Z 999", files())  # no words: always


def test_finding_by_words():
    assert find("wave height")[0][1] in ("B 93", "B 91")
    assert ("ctrl.txt", "P 51") in find("wave gauges")[:2]
    assert ("ctrl.txt", "B 88") in find("jonswap")
    assert ("control.txt", "S 33") in find("piles")
    assert find("") == [] and find("no such setting anywhere") == []
