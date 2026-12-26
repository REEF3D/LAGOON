import os
import tempfile

# GUI tests run without a display (CI, clusters).
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# tests never fetch map tiles from the servers (they give their own fetch)
os.environ.setdefault("LAGOON_OFFLINE", "1")
# the same frame cache and read-ahead whatever the window was last set to
os.environ.setdefault("LAGOON_MEMORY", "balanced")
# the Run mode's queue of the tests, never the user's (its timer would start their runs)
if "LAGOON_RUNS" not in os.environ:
    os.environ["LAGOON_RUNS"] = os.path.join(tempfile.mkdtemp(prefix="lagoon-runs-"), "runs.json")
# cases started on the map go to a folder of the test run, not the user's drafts
if "LAGOON_DRAFTS" not in os.environ:
    os.environ["LAGOON_DRAFTS"] = tempfile.mkdtemp(prefix="lagoon-drafts-")

import pytest  # noqa: E402
from reef3d_fixtures import make_run  # noqa: E402
from snapshot_tools import Snapshots  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "sources: reads the sources; left out where only the wheels are (release.yml)"
    )


def pytest_runtest_setup(item):
    if item.get_closest_marker("sources") and not os.path.isdir(os.path.join(ROOT, "src")):
        pytest.skip("the sources are not here")


def pytest_addoption(parser):
    parser.addoption(
        "--update-snapshots",
        action="store_true",
        default=False,
        help="accept the current window structure and renders as the agreed snapshots",
    )


@pytest.fixture
def reef3d_run(tmp_path):
    """A small NHFLOW case: free surface, bed and volume, 3 frames, 2 MPI ranks."""
    return make_run(tmp_path / "run")


@pytest.fixture
def snapshots(request, tmp_path_factory):
    """Compare with the agreed snapshots in tests/snapshots (see snapshot_tools)."""
    folder = os.environ.get("LAGOON_TEST_OUTPUT")
    output = os.path.join(folder, "snapshots") if folder else tmp_path_factory.mktemp("snapshots")
    from pathlib import Path

    return Snapshots(request.config.getoption("--update-snapshots"), Path(output))
