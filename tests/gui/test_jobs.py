# Architect: Hans Bihs
"""The window's long jobs (gui.jobs): the result or what went wrong comes back to the
window's thread, and a job that ends never stops the window."""

import subprocess
import sys

import pytest
from PySide6.QtWidgets import QWidget

from lagoonviz.gui import jobs

MANY = """
import time
from PySide6.QtWidgets import QApplication, QWidget
from lagoonviz.gui import jobs

app = QApplication([])
window = QWidget()
window.show()
for n in range(400):
    done = []
    jobs.run_job(window, "job", lambda progress: progress(0.5, "half") or n, done.append)
    while not done:
        app.processEvents()
end = time.monotonic() + 5
while jobs._RUNNING and time.monotonic() < end:
    app.processEvents()
print("ended", len(jobs._RUNNING))
"""


def test_many_jobs_and_the_window_goes_on():
    """The thread of a job that had just ended took the dialog's connection apart while
    the window closed the dialog: both waited for each other, now and then."""
    done = subprocess.run([sys.executable, "-c", MANY], capture_output=True, text=True, timeout=120)
    assert done.stdout.strip() == "ended 0", done.stderr


def test_a_job_that_fails(qtbot):
    window = QWidget()
    qtbot.addWidget(window)
    said = []

    def work(progress):
        raise ValueError("no such file")

    jobs.run_job(window, "job", work, pytest.fail, said.append)
    qtbot.waitUntil(lambda: bool(said), timeout=5000)
    assert said == ["no such file"]
    qtbot.waitUntil(lambda: not jobs._RUNNING, timeout=5000)
