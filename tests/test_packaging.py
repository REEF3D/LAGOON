"""The release fits together: versions, changelog, package metadata, recipes.

Run with the rest; the release workflow runs them against the built wheels too
(there the sources are moved away, so only the installed packages are read).
"""

import importlib.util
import re
import tomllib
from pathlib import Path

import lagoon_format
import pytest

import lagoonviz

ROOT = Path(__file__).resolve().parents[1]
PEP440 = re.compile(r"^\d+\.\d+\.\d+((a|b|rc)\d+)?(\.post\d+)?(\.dev\d+)?$")


def _tool(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _toml(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def test_versions_are_valid_and_single_sourced():
    assert PEP440.match(lagoonviz.__version__), lagoonviz.__version__
    assert PEP440.match(lagoon_format.__version__), lagoon_format.__version__
    for path, init in (
        (ROOT / "pyproject.toml", "src/lagoonviz/__init__.py"),
        (ROOT / "lagoon-format" / "pyproject.toml", "src/lagoon_format/__init__.py"),
    ):
        project = _toml(path)
        assert "version" not in project["project"]  # only in __init__.py
        assert project["project"]["dynamic"] == ["version"]
        assert project["tool"]["hatch"]["version"]["path"] == init


def test_the_application_takes_this_format_package():
    dependencies = _toml(ROOT / "pyproject.toml")["project"]["dependencies"]
    pin = next(d for d in dependencies if d.startswith("lagoon-format"))
    low, high = re.match(r"lagoon-format>=([\d.]+),<([\d.]+)", pin).groups()

    def key(v):
        return tuple(int(p) for p in re.match(r"[\d.]+", v).group(0).split("."))

    assert key(low) <= key(lagoon_format.__version__) < key(high)


def test_the_changelog_has_this_release():
    notes = _tool("release_notes")
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert notes.notes(text, lagoonviz.__version__)  # the GitHub release's notes
    assert text.index(f"## {lagoonviz.__version__}") < text.index("## 0.")  # newest first
    assert notes.notes("## 1.0 (a)\nx\n## 0.9\ny", "1.0") == "x"
    assert notes.notes("## 1.0\nx", "2.0") == ""


@pytest.mark.sources
def test_the_release_notes_are_a_page():
    notes = _tool("release_notes")
    assert not notes.check(f"v{lagoonviz.__version__}")
    text = notes.page(lagoonviz.__version__)
    assert 500 < len(text) < 6000 and "!!!" not in text and ".md)" not in text


def test_readmes_work_on_pypi():
    # PyPI shows the README without the repository: no relative images or links
    for path in (ROOT / "README.md", ROOT / "lagoon-format" / "README.md"):
        text = path.read_text(encoding="utf-8")
        for target in re.findall(r'(?:src="|\]\()([^")]+)', text):
            assert target.startswith(("http", "#", "mailto:")), (path.name, target)


def test_package_files():
    package = Path(lagoonviz.__file__).parent
    assert (package / "render" / "blender_cycles.py").exists()  # run by Blender
    assert (package / "render" / "assets" / "sea_clear_sky.hdr").exists()  # Cycles' sky
    assert (package / "gui" / "resources" / "icon.png").exists()
    for name in ("reef3d", "divemesh", "plain"):  # the commands of ctrl.txt and control.txt
        assert (package / "core" / "data" / "catalog" / f"{name}.json").exists()
    scripts = _toml(ROOT / "pyproject.toml")["project"]["scripts"]
    assert set(scripts) == {
        "lagoon",
        "lagoon-render",
        "lagoon-convert",
        "lagoon-setup",
        "lagoon-post",
        "lagoon-report",
    }


def test_conda_recipes_follow_the_versions():
    for name, version in (
        ("lagoon-viz", lagoonviz.__version__),
        ("lagoon-format", lagoon_format.__version__),
    ):
        recipe = (ROOT / "packaging" / "conda-forge" / name / "recipe.yaml").read_text()
        found = re.search(r'^\s+version: "([^"]+)"', recipe, re.M).group(1)
        assert found == version, (name, found, version)


def test_the_mac_app_recipe(tmp_path, monkeypatch):
    """packaging/macos: the app takes LAGOON's data files, runs the command line
    programs too, and gets an icon of every size macOS asks for."""
    import runpy
    import subprocess
    import sys

    import pytest

    here = ROOT / "packaging" / "macos"
    spec = (here / "LAGOON.spec").read_text()
    assert "blender_cycles.py" in spec and 'collect_data_files("lagoonviz")' in spec
    assert (ROOT / "logo" / "icon_dark.png").exists()
    assert "plist" in (here / "entitlements.plist").read_text()
    script = (here / "build_app.sh").read_text()
    assert subprocess.run(["bash", "-n", str(here / "build_app.sh")]).returncode == 0
    assert "LAGOON_SIGN_IDENTITY" in script and "notarytool" in script
    # the app's own entry point: "convert" runs lagoon-convert
    app = runpy.run_path(str(here / "lagoon_app.py"))
    monkeypatch.setattr(sys, "argv", ["LAGOON", "convert", "--help"])
    with pytest.raises(SystemExit) as stop:
        app["main"]()
    assert stop.value.code == 0
    pytest.importorskip("PIL")
    icon = runpy.run_path(str(here / "make_icon.py"))
    icon["main"](str(ROOT / "logo" / "icon_dark.png"), str(tmp_path / "LAGOON.iconset"))
    made = sorted(p.name for p in (tmp_path / "LAGOON.iconset").iterdir())
    assert len(made) == 10 and "icon_512x512@2x.png" in made
    # running on macOS: the same rounded shape in the Dock (Qt's window icon), not
    # the square one; made from the same source, as the package has it
    import numpy as np
    from PIL import Image

    from lagoonviz.gui.resources import app_icon_path

    assert app_icon_path("linux").name == "icon.png"
    shipped = app_icon_path("darwin")
    icon["running"](ROOT / "logo" / "icon_dark.png", tmp_path / "running.png")
    with Image.open(shipped) as a, Image.open(tmp_path / "running.png") as b:
        ours, again = np.asarray(a.convert("RGBA")), np.asarray(b.convert("RGBA"))
    assert ours.shape == (512, 512, 4) and np.abs(ours.astype(int) - again).max() <= 1
    assert ours[0, 0, 3] == 0 and ours[60, 60, 3] == 0  # the corners clear
    assert ours[256, 256, 3] == 255


def test_the_log_goes_to_a_file_the_run_before_kept(tmp_path, monkeypatch):
    """Started from the Dock, LAGOON's stderr goes nowhere: its log (and the trace of
    a crash) goes to the user's log folder, the run before kept beside it."""
    import logging

    from lagoonviz.gui import app

    target = tmp_path / "logs" / "lagoon.log"
    monkeypatch.delenv("LAGOON_LOG", raising=False)
    monkeypatch.setattr(app, "log_file", lambda: target)
    monkeypatch.setattr(app, "trace_crashes", lambda target: None)
    app.setup_logging()
    logging.getLogger("lagoon").info("first run")
    app.setup_logging()
    logging.getLogger("lagoon").info("second run")
    for handler in logging.getLogger().handlers:
        handler.flush()
    assert "first run" in (target.parent / "lagoon-previous.log").read_text()
    assert "second run" in target.read_text() and "first run" not in target.read_text()
    logging.basicConfig(handlers=[logging.StreamHandler()], force=True)
