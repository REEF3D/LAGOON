# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""A package that is missing: found out, and how it would be installed."""

import sys

import pytest

from lagoonviz.core import packages


def test_what_installs_a_package(monkeypatch, tmp_path):
    assert packages.there("numpy") and not packages.there("no_such_module_here")
    monkeypatch.setattr(packages, "there", lambda module: module == "pip")
    assert packages.install_command("x>=1") == [sys.executable, "-m", "pip", "install", "x>=1"]
    monkeypatch.setattr(packages, "there", lambda module: False)
    monkeypatch.setattr(packages, "_uv", lambda: "/bin/uv")
    assert packages.install_command("x")[:4] == ["/bin/uv", "pip", "install", "--python"]
    monkeypatch.setattr(packages, "_uv", lambda: None)
    assert packages.install_command("x") is None
    with pytest.raises(RuntimeError, match="neither pip nor uv"):
        packages.install("x", "x")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert packages.install_command("x") is None


def test_what_went_wrong_is_said(monkeypatch):
    fails = [sys.executable, "-c", "import sys; print('no network'); sys.exit(1)"]
    monkeypatch.setattr(packages, "install_command", lambda _r: fails)
    with pytest.raises(RuntimeError, match="no network"):
        packages.install("x", "x")
