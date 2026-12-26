# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Which REEF3D is taken when several were built, and whether it is behind its source."""

import os
import sys
import time

import pytest

from lagoonviz.core.builds import age_of, builds, source_of
from lagoonviz.core.runs import find_reef3d

pytestmark = pytest.mark.skipif(sys.platform.startswith("win"), reason="executable bits")
NOW = time.time()


def built(path, hours_ago):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)
    os.utime(path, (NOW - 3600 * hours_ago,) * 2)
    return path


def source(root, hours_ago):
    (root / "src").mkdir(parents=True, exist_ok=True)
    for name in ("driver.cpp", "solver.h"):
        (root / "src" / name).write_text("//\n")
        os.utime(root / "src" / name, (NOW - 3600 * hours_ago,) * 2)


def test_the_newest_build_is_taken(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path / "nothing"))
    monkeypatch.delenv("LAGOON_REEF3D", raising=False)
    assert find_reef3d() is None
    root = tmp_path / "Codelite" / "REEF3D"
    source(root, 100)
    made = built(root / "bin" / "REEF3D", 50)  # make's, weeks old
    assert find_reef3d() == made and not age_of(made).behind and age_of(made).text() == ""
    lately = built(root / "src" / "All" / "REEF3D", 2)  # CodeLite's, last night
    assert builds() == [lately, made] and find_reef3d() == lately
    assert find_reef3d(made) == made  # (chosen: that one)
    age = age_of(made)
    assert age.newer == lately and "newer one" in age.text()
    assert "~/Codelite/REEF3D/src/All/REEF3D" in age.text()


def test_source_changed_since(tmp_path):
    root = tmp_path / "REEF3D"
    source(root, 1)
    made = built(root / "bin" / "REEF3D", 5)
    assert source_of(made) == root / "src"
    age = age_of(made, tmp_path)
    assert age.behind and age.newer is None and "build it again" in age.text()
    alone = built(tmp_path / "opt" / "REEF3D", 500)  # installed, without its source
    assert not age_of(alone, tmp_path).behind and age_of(alone, tmp_path).text() == ""
    assert age_of(None) is None and age_of(tmp_path / "none") is None
