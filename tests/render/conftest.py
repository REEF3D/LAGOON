# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""The software renderer compiles a pipeline into some 25 MB, and pygfx keeps the last 128: with
the looks that is more memory than a small test machine has. Let go of them after each test."""

import gc

import pytest


@pytest.fixture(autouse=True)
def _forget_pipelines():
    yield
    from pygfx.renderers.wgpu.engine.utils import gpu_caches

    gc.collect()  # (the views of the test first)
    for cache in vars(gpu_caches).values():
        if hasattr(cache, "clear"):
            cache.clear()
    gc.collect()
