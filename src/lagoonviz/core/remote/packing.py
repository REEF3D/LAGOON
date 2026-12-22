# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""Fewer bytes for a frame on its way, without losing one.

A free surface of a million points is some 70 MB: its points, triangles and normals
and the variables shown. Two things make that small enough to play over a network:

* **What did not change is not sent again** (:class:`Memory`). From one output to the
  next the triangles, x and y and the wet cells usually stay. The sender remembers the
  last of each that it sent and names it by its number; the receiver keeps those.
* **What changed is packed** (:func:`pack`). Neighbouring points have nearly the same
  height: the differences of the numbers' bits from point to point, their first bytes
  together, then the second ones, ... make long runs that zlib's fastest level packs.
  All of it is undone exactly (:func:`unpack`).
"""

from __future__ import annotations

import math
import threading
import zlib
from collections import OrderedDict
from collections.abc import Hashable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

#: arrays of fewer bytes go as they are
SMALL = 16 << 10
#: packed in parts of so many bytes, side by side
PART = 1 << 20
THREADS = 4
#: packed only if that saves at least a tenth
WORTH = 0.9
#: what the receiver is asked to keep, in all
KEEP_BYTES = 512 << 20
#: an array that changed so many times in a row is not kept any more
CHANGES = 3

_POOL: ThreadPoolExecutor | None = None
_LOCK = threading.Lock()


def _pool() -> ThreadPoolExecutor:
    global _POOL
    with _LOCK:
        if _POOL is None:
            _POOL = ThreadPoolExecutor(THREADS, thread_name_prefix="lagoon-pack")
        return _POOL


# ------------------------------------------------------------------ packing
def pack(array: np.ndarray) -> list[bytes] | None:
    """A C-ordered, little-endian array of 4 or 8 byte numbers as packed parts; None:
    it is sent as it is (small, of other numbers, or not worth it)."""
    if array.itemsize not in (4, 8) or array.nbytes < SMALL or array.ndim == 0:
        return None
    unsigned = np.dtype(f"<u{array.itemsize}")
    columns = array.view(unsigned).reshape(array.shape[0], -1).T  # x, then y, then z
    steps = np.empty(columns.shape, unsigned)
    steps[:, 0] = columns[:, 0]
    np.subtract(columns[:, 1:], columns[:, :-1], out=steps[:, 1:])  # (wraps round: exact)
    flat = steps.reshape(-1).view(np.uint8).reshape(-1, array.itemsize).T
    raw = memoryview(np.ascontiguousarray(flat).reshape(-1))
    parts = list(
        _pool().map(lambda at: zlib.compress(raw[at : at + PART], 1), range(0, array.nbytes, PART))
    )
    return parts if sum(map(len, parts)) < WORTH * array.nbytes else None


def unpack(
    body: memoryview, sizes: list[int], dtype: np.dtype, shape: tuple[int, ...]
) -> np.ndarray:
    """The array :func:`pack` made these parts of."""
    count = math.prod(shape)
    expected = count * dtype.itemsize
    if len(sizes) != -(-expected // PART) or min(sizes, default=0) < 0:
        raise ValueError("a packed array that does not fit its shape")
    starts = np.cumsum([0, *sizes]).tolist()
    raw = np.empty(expected, np.uint8)

    def part(n: int) -> None:
        to = raw[n * PART : (n + 1) * PART]
        # (never more than there is room for, whatever the part says)
        engine = zlib.decompressobj()
        found = engine.decompress(body[starts[n] : starts[n + 1]], to.size)
        more = engine.decompress(engine.unconsumed_tail, 1)
        if len(found) != to.size or more or not engine.eof:
            raise ValueError("a packed array that does not fit its shape")
        to[:] = np.frombuffer(found, np.uint8)

    list(_pool().map(part, range(len(sizes))))
    unsigned = np.dtype(f"<u{dtype.itemsize}")
    planes = raw.reshape(dtype.itemsize, count)
    steps = np.ascontiguousarray(planes.T).reshape(-1).view(unsigned).reshape(-1, shape[0])
    columns = np.cumsum(steps, axis=1, dtype=unsigned)
    return np.ascontiguousarray(columns.T).view(dtype.newbyteorder("<")).reshape(shape)


# ------------------------------------------------------------------ what was sent before
@dataclass
class _Kept:
    number: int
    array: np.ndarray
    #: messages being made that name it
    pins: int = 0
    #: replaced by another meanwhile: forgotten once they are sent
    replaced: bool = False


@dataclass
class Draft:
    """What a message being made names and what it asks to keep."""

    named: list[_Kept]
    keep: list[tuple[Hashable, int, np.ndarray]]


class Memory:
    """The sender's record of what the receiver keeps. A place (``slot``) is one array
    of one thing shown: the triangles of the free surface. The receiver has an array
    once the message with it was written (:meth:`sent`), so only then is it named; it
    is told to forget one only when no message on its way names it."""

    def __init__(self, keep_bytes: int = KEEP_BYTES):
        self._keep_bytes = keep_bytes
        self._slots: OrderedDict[Hashable, _Kept] = OrderedDict()
        self._changes: dict[Hashable, int] = {}
        self._number = 0
        self._bytes = 0
        self._forget: list[int] = []
        self._lock = threading.Lock()

    def look(self, draft: Draft, slot: Hashable, array: np.ndarray) -> int | None:
        """The number of the array last sent for this place if it is the same, to the
        bit; None: it must be sent (and may be kept: see ``draft.keep``)."""
        if array.nbytes < SMALL or array.nbytes > self._keep_bytes // 4:
            return None
        with self._lock:
            kept = self._slots.get(slot)
            if kept is not None:
                kept.pins += 1
        if kept is not None:
            if _identical(kept.array, array):
                draft.named.append(kept)
                with self._lock:
                    self._changes.pop(slot, None)
                    if slot in self._slots:
                        self._slots.move_to_end(slot)
                return kept.number
            self._unpin([kept])
        with self._lock:
            changes = self._changes.get(slot, 0) + (kept is not None)
            self._changes[slot] = changes
            if changes >= CHANGES:
                self._drop(slot)  # it changes every time: not worth keeping
                return None
            self._number += 1
            number = self._number
        draft.keep.append((slot, number, array))
        return None

    def sent(self, draft: Draft) -> None:
        """The message was written: the receiver has what it was to keep."""
        with self._lock:
            for slot, number, array in draft.keep:
                self._drop(slot)
                self._slots[slot] = _Kept(number, array)
                self._bytes += array.nbytes
            while self._bytes > self._keep_bytes and len(self._slots) > 1:
                self._drop(next(iter(self._slots)))
        self._unpin(draft.named)

    def abandon(self, draft: Draft) -> None:
        """The message is not sent after all."""
        self._unpin(draft.named)

    def to_forget(self) -> list[int]:
        """The numbers the receiver can forget now (told before the next message)."""
        with self._lock:
            found, self._forget = self._forget, []
            return found

    def _drop(self, slot: Hashable) -> None:
        kept = self._slots.pop(slot, None)
        if kept is None:
            return
        self._bytes -= kept.array.nbytes
        kept.replaced = True
        if not kept.pins:
            self._forget.append(kept.number)

    def _unpin(self, found: list[_Kept]) -> None:
        with self._lock:
            for kept in found:
                kept.pins -= 1
                if kept.replaced and not kept.pins:
                    self._forget.append(kept.number)


def _identical(a: np.ndarray, b: np.ndarray) -> bool:
    if a is b:
        return True
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype.kind == "f":  # by their bits: NaN is NaN, and 0 is not -0
        unsigned = np.dtype(f"u{a.itemsize}")
        a, b = a.view(unsigned), b.view(unsigned)
    return bool(np.array_equal(a, b))
