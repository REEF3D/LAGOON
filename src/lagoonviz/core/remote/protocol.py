# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""What LAGOON and its server on another computer say to each other.

A message is a header and a body: the lengths of both (``<4sIQ``: a mark, the header's
bytes, the body's), the header as JSON, the body the raw bytes of the message's
arrays (little-endian, each starting at a multiple of 64 bytes). In the header an
array is ``{"$array": n}``, its type, shape and place listed under ``arrays``; tuples,
surfaces and the few other things sent are marked the same way (``$tuple``, ``$mesh``,
``$field``, ``$bytes``). An array may be packed, and one the receiver was asked to keep
is only named (``$same``): :mod:`~lagoonviz.core.remote.packing`. Only these are read:
nothing in a message is ever run, so neither side has to trust the other with more
than data.

The server writes :data:`GREETING` first. Whatever a login script printed before it
is skipped.
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from collections.abc import Hashable
from pathlib import PurePath
from typing import Any, BinaryIO

import numpy as np

from lagoonviz.core.calculator import Field
from lagoonviz.core.data.mesh import SurfaceMesh
from lagoonviz.core.remote import packing

#: raised when a message changes its meaning (both sides must have the same)
PROTOCOL = 3
GREETING = b"\nLAGOON-SERVE\n"
#: how much a login script may print before the greeting
CHATTER = 1 << 20

_HEAD = struct.Struct("<4sIQ")
_MARK = b"LGN1"
_ALIGN = 64
MAX_HEADER = 256 << 20
MAX_BODY = 16 << 30
#: bytes of a file packed from this size on
SMALL_TEXT = 1024
#: numbers and truth values: no Python objects
_KINDS = "biuf"
_MESH_ARRAYS = ("points", "triangles", "normals", "segments", "outlines")


class ProtocolError(OSError):
    """What came is no message of LAGOON's."""


# ------------------------------------------------------------------ packing
class _Packer:
    """A message's content as JSON, its arrays aside. With a ``memory`` the arrays of
    its surfaces are compared with those sent before for the same ``scope``."""

    def __init__(self, memory: packing.Memory | None = None, scope: Hashable = None):
        self.arrays: list[tuple[np.ndarray, int | None]] = []  # (array, kept as)
        self.memory, self.scope = memory, scope
        self.draft = packing.Draft([], [])

    def array(self, array: np.ndarray) -> dict:
        if array.dtype.kind not in _KINDS:
            raise TypeError(f"an array of {array.dtype} cannot be sent")
        self.arrays.append((array, None))
        return {"$array": len(self.arrays) - 1}

    def frame_array(self, slot: tuple, array: np.ndarray) -> dict:
        """An array of a surface: only named when it is the one sent last."""
        if self.memory is None:
            return self.array(array)
        kept = len(self.draft.keep)
        number = self.memory.look(self.draft, (self.scope, *slot), array)
        if number is not None:
            return {"$same": number}
        made = self.array(array)
        if len(self.draft.keep) > kept:
            self.arrays[-1] = (array, self.draft.keep[-1][1])
        return made

    def mesh(self, mesh: SurfaceMesh) -> dict:
        parts = {}
        for name in _MESH_ARRAYS:
            array = getattr(mesh, name)
            if array is None:
                continue
            if name == "points" and array.ndim == 2 and self.memory is not None:
                # x and y mostly stay where they are, z moves
                columns = [np.ascontiguousarray(c) for c in array.T]
                parts[name] = {
                    "$columns": [self.frame_array((name, i), c) for i, c in enumerate(columns)]
                }
            else:
                parts[name] = self.frame_array((name,), array)
        data = [
            [name, self.frame_array(("data", name), np.asarray(array))]
            for name, array in mesh.point_data.items()
        ]
        return {"$mesh": parts, "data": data}

    def pack(self, value: Any) -> Any:
        if value is None or isinstance(value, (bool, int, str)):
            return value
        if isinstance(value, float):
            return float(value)
        if isinstance(value, np.generic):
            return self.pack(value.item())
        if isinstance(value, np.ndarray):
            return self.array(value)
        if isinstance(value, (bytes, bytearray, memoryview)):
            raw = bytes(value)
            packed = zlib.compress(raw, 1) if len(raw) > SMALL_TEXT else raw
            if len(packed) < len(raw):  # (a file's text: a fifth)
                made = self.array(np.frombuffer(packed, np.uint8))
                return {"$packed": [made["$array"], len(raw)]}
            made = self.array(np.frombuffer(raw, np.uint8))
            return {"$bytes": made["$array"]}
        if isinstance(value, SurfaceMesh):
            return self.mesh(value)
        if isinstance(value, Field):
            return {"$field": [value.name, value.expression, list(value.inputs)]}
        if isinstance(value, tuple):
            return {"$tuple": [self.pack(v) for v in value]}
        if isinstance(value, list):
            return [self.pack(v) for v in value]
        if isinstance(value, dict):
            if all(isinstance(k, str) and not k.startswith("$") for k in value):
                return {k: self.pack(v) for k, v in value.items()}
            return {"$dict": [[self.pack(k), self.pack(v)] for k, v in value.items()]}
        if isinstance(value, PurePath):
            return value.as_posix()
        raise TypeError(f"{type(value).__name__} cannot be sent")


def _unpack(value: Any, arrays: list[np.ndarray], known: dict[int, np.ndarray]) -> Any:
    if isinstance(value, list):
        return [_unpack(v, arrays, known) for v in value]
    if not isinstance(value, dict):
        return value
    if "$array" in value:
        return arrays[value["$array"]]
    if "$same" in value:  # as sent before
        return known[value["$same"]]
    if "$columns" in value:
        return np.stack([_unpack(v, arrays, known) for v in value["$columns"]], axis=1)
    if "$bytes" in value:
        return arrays[value["$bytes"]].tobytes()
    if "$packed" in value:
        number, size = value["$packed"]
        engine = zlib.decompressobj()
        found = engine.decompress(arrays[number].tobytes(), max(1, int(size)))
        if len(found) != size or engine.unconsumed_tail or not engine.eof:
            raise ValueError("packed bytes that do not fit their size")
        return found
    if "$tuple" in value:
        return tuple(_unpack(v, arrays, known) for v in value["$tuple"])
    if "$dict" in value:
        return {_unpack(k, arrays, known): _unpack(v, arrays, known) for k, v in value["$dict"]}
    if "$field" in value:
        name, expression, inputs = value["$field"]
        return Field(str(name), str(expression), tuple(str(i) for i in inputs))
    if "$mesh" in value:
        parts = {n: _unpack(value["$mesh"].get(n), arrays, known) for n in _MESH_ARRAYS}
        data = {str(name): _unpack(array, arrays, known) for name, array in value["data"]}
        return SurfaceMesh(point_data=data, **parts)
    return {k: _unpack(v, arrays, known) for k, v in value.items()}


# ------------------------------------------------------------------ messages
def encode(message: dict) -> list[bytes | memoryview]:
    """A message as the chunks to write, one after another."""
    return _chunks(_Packer(), message)


def encode_frame(
    message: dict, memory: packing.Memory, scope: Hashable
) -> tuple[list[bytes | memoryview], packing.Draft]:
    """A message with a frame, without what the receiver has (``memory``) of the frame
    sent before for the same thing (``scope``). Written, the draft goes to
    ``memory.sent``; not written, to ``memory.abandon``."""
    packer = _Packer(memory, scope)
    try:
        return _chunks(packer, message), packer.draft
    except BaseException:
        memory.abandon(packer.draft)
        raise


def _chunks(packer: _Packer, message: dict) -> list[bytes | memoryview]:
    content = packer.pack(message)
    table: list[list] = []  # type, shape, place, bytes, packed parts, kept as
    chunks: list[bytes | memoryview] = []
    at = 0
    for array, number in packer.arrays:
        shape = array.shape  # (ascontiguousarray makes a single value a row)
        array = np.ascontiguousarray(array)
        if array.dtype.byteorder == ">" or (array.dtype.byteorder == "=" and not _LITTLE):
            array = array.astype(array.dtype.newbyteorder("<"))
        gap = -at % _ALIGN
        if gap:
            chunks.append(bytes(gap))
            at += gap
        parts = packing.pack(array.reshape(shape))
        if parts is not None:
            count, sizes = sum(map(len, parts)), [len(p) for p in parts]
            chunks += parts
        else:
            count, sizes = array.nbytes, None
            if count:
                chunks.append(memoryview(array.reshape(-1).view(np.uint8)))
        table.append([array.dtype.str, list(shape), at, count, sizes, number])
        at += count
    header = json.dumps({"content": content, "arrays": table}, separators=(",", ":")).encode()
    if len(header) > MAX_HEADER or at > MAX_BODY:
        raise ProtocolError(f"too large to send ({at / 1e9:.1f} GB)")
    return [_HEAD.pack(_MARK, len(header), at) + header, *chunks]


def size(chunks: list[bytes | memoryview]) -> int:
    return sum(len(c) for c in chunks)


def write(stream: BinaryIO, chunks: list[bytes | memoryview]) -> None:
    for chunk in chunks:
        stream.write(chunk)
    stream.flush()


def _exactly(stream: BinaryIO, count: int) -> bytearray | None:
    """``count`` bytes; None when the stream ended before the first of them."""
    data = bytearray(count)
    view, got = memoryview(data), 0
    while got < count:
        n = stream.readinto(view[got:])  # type: ignore[attr-defined]
        if not n:
            if got == 0:
                return None
            raise ProtocolError("the connection ended in the middle of a message")
        got += n
    return data


def read(stream: BinaryIO, known: dict[int, np.ndarray] | None = None) -> tuple[dict, int] | None:
    """The next message and its bytes; None at the end of the stream. ``known``: the
    arrays kept of earlier messages, by number; this one's are added."""
    known = {} if known is None else known
    head = _exactly(stream, _HEAD.size)
    if head is None:
        return None
    mark, header_bytes, body_bytes = _HEAD.unpack(head)
    if mark != _MARK or header_bytes > MAX_HEADER or body_bytes > MAX_BODY:
        raise ProtocolError("what came is no message of LAGOON's")
    header = _exactly(stream, header_bytes)
    # (a bytearray: the arrays made of it can be written to, like those read here)
    body = _exactly(stream, body_bytes) if body_bytes else bytearray()
    if header is None or body is None:
        raise ProtocolError("the connection ended in the middle of a message")
    try:
        parsed = json.loads(bytes(header))
        arrays = []
        for *entry, number in parsed["arrays"]:
            array = _array(body, *entry)
            if number is not None:
                # (its own bytes: not the whole message kept for one array of it)
                array = known[int(number)] = array if array.base is None else array.copy()
            arrays.append(array)
        content = _unpack(parsed["content"], arrays, known)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, zlib.error) as error:
        raise ProtocolError(f"a message that does not read: {error}") from error
    if not isinstance(content, dict):
        raise ProtocolError("a message that does not read: no header")
    return content, _HEAD.size + header_bytes + body_bytes


def _array(
    body: bytearray, dtype: str, shape: list[int], at: int, count: int, sizes: list[int] | None
) -> np.ndarray:
    kind = np.dtype(dtype)
    if kind.kind not in _KINDS:
        raise ValueError(f"an array of {dtype}")
    size = tuple(int(n) for n in shape)
    values = math.prod(size)
    if any(n < 0 for n in size) or at < 0 or count < 0 or at + count > len(body):
        raise ValueError("an array outside its message")
    if values * kind.itemsize > MAX_BODY:
        raise ValueError("an array too large")
    if sizes is not None:
        if sum(sizes) != count:
            raise ValueError("a packed array that does not fit its message")
        found = packing.unpack(memoryview(body)[at : at + count], sizes, kind, size)
    elif values * kind.itemsize != count:
        raise ValueError("an array that does not fit its shape")
    elif not values:
        return np.zeros(size, kind.newbyteorder("="))
    else:
        found = np.frombuffer(body, kind, values, at).reshape(size)
    return found if _LITTLE else found.astype(kind.newbyteorder("="))


_LITTLE = np.little_endian


def skip_to_greeting(stream: BinaryIO) -> bytes:
    """Read up to and with the server's greeting; returns what came before it (a login
    script's words). Raises :class:`ProtocolError` with them when it does not come."""
    seen = bytearray()
    while not seen.endswith(GREETING):
        byte = stream.read(1)
        if not byte or len(seen) > CHATTER:
            raise ProtocolError(bytes(seen).decode(errors="replace").strip())
        seen += byte
    return bytes(seen[: -len(GREETING)])
