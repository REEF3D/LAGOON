# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The GUI tests' common ground."""

import pytest


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item):
    """The windows of a finished test go at once. pytest-qt marks them for deletion, which
    Qt does in an event loop only; left to pile up (70000 widgets), a change of the theme,
    which styles every widget there is, took minutes."""
    result = yield
    from PySide6.QtCore import QCoreApplication, QEvent

    if QCoreApplication.instance() is not None:
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    return result
