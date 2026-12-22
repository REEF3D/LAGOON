# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""What LAGOON and its server on another computer say to each other.

A message is a header and a body: the lengths of both (``<4sIQ``: a mark, the header's
bytes, the body's), the header as JSON, the body the raw bytes of the message's
arrays (little-endian, each starting at a multiple of 64 bytes). In the header an
array is ``{"$array": n}``, its type, shape and place listed under ``arrays``; tuples,
surfaces and the few other things sent are marked the same way (``$tuple``, ``$mesh``,
``$field``, ``$bytes``). Only these are read: nothing in a message is ever run, so
neither side has to trust the other with more than data.

The server writes :data:`GREETING` first. Whatever a login script printed before it
is skipped.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import PurePath
from typing import Any, BinaryIO

import numpy as np

from lagoonviz.core.calculator import Field
from lagoonviz.core.data.mesh import SurfaceMesh

#: raised when a message changes its meaning (both sides must have the same)
PROTOCOL = 1
GREETING = b"\nLAGOON-SERVE\n"
#: how much a login script may print before the greeting
CHATTER = 1 << 20

_HEAD = struct.Struct("<4sIQ")
_MARK = b"LGN1"
_ALIGN = 64
MAX_HEADER = 256 << 20
MAX_BODY = 16 << 30
#: numbers and truth values: no Python objects
_KINDS = "biuf"
_MESH_ARRAYS = ("points", "triangles", "normals", "segments", "outlines")


class ProtocolError(OSError):
    """What came is no message of LAGOON's."""


# ------------------------------------------------------------------ packing
def _pack(value: Any, arrays: list[np.ndarray]) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return float(value)
    if isinstance(value, np.generic):
        return _pack(value.item(), arrays)
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in _KINDS:
            raise TypeError(f"an array of {value.dtype} cannot be sent")
        arrays.append(value)
        return {"$array": len(arrays) - 1}
    if isinstance(value, (bytes, bytearray, memoryview)):
        arrays.append(np.frombuffer(bytes(value), np.uint8))
        return {"$bytes": len(arrays) - 1}
    if isinstance(value, SurfaceMesh):
        parts = {n: _pack(getattr(value, n), arrays) for n in _MESH_ARRAYS}
        data = [[name, _pack(array, arrays)] for name, array in value.point_data.items()]
        return {"$mesh": parts, "data": data}
    if isinstance(value, Field):
        return {"$field": [value.name, value.expression, list(value.inputs)]}
    if isinstance(value, tuple):
        return {"$tuple": [_pack(v, arrays) for v in value]}
    if isinstance(value, list):
        return [_pack(v, arrays) for v in value]
    if isinstance(value, dict):
        if all(isinstance(k, str) and not k.startswith("$") for k in value):
            return {k: _pack(v, arrays) for k, v in value.items()}
        return {"$dict": [[_pack(k, arrays), _pack(v, arrays)] for k, v in value.items()]}
    if isinstance(value, PurePath):
        return value.as_posix()
    raise TypeError(f"{type(value).__name__} cannot be sent")


def _unpack(value: Any, arrays: list[np.ndarray]) -> Any:
    if isinstance(value, list):
        return [_unpack(v, arrays) for v in value]
    if not isinstance(value, dict):
        return value
    if "$array" in value:
        return arrays[value["$array"]]
    if "$bytes" in value:
        return arrays[value["$bytes"]].tobytes()
    if "$tuple" in value:
        return tuple(_unpack(v, arrays) for v in value["$tuple"])
    if "$dict" in value:
        return {_unpack(k, arrays): _unpack(v, arrays) for k, v in value["$dict"]}
    if "$field" in value:
        name, expression, inputs = value["$field"]
        return Field(str(name), str(expression), tuple(str(i) for i in inputs))
    if "$mesh" in value:
        parts = {n: _unpack(value["$mesh"].get(n), arrays) for n in _MESH_ARRAYS}
        data = {str(name): _unpack(array, arrays) for name, array in value["data"]}
        return SurfaceMesh(point_data=data, **parts)
    return {k: _unpack(v, arrays) for k, v in value.items()}


# ------------------------------------------------------------------ messages
def encode(message: dict) -> list[bytes | memoryview]:
    """A message as the chunks to write, one after another."""
    arrays: list[np.ndarray] = []
    content = _pack(message, arrays)
    table, chunks, at = [], [], 0
    for array in arrays:
        shape = array.shape  # (ascontiguousarray makes a single value a row)
        array = np.ascontiguousarray(array)
        if array.dtype.byteorder == ">" or (array.dtype.byteorder == "=" and not _LITTLE):
            array = array.astype(array.dtype.newbyteorder("<"))
        gap = -at % _ALIGN
        if gap:
            chunks.append(bytes(gap))
            at += gap
        table.append([array.dtype.str, list(shape), at])
        if array.nbytes:
            chunks.append(memoryview(array.reshape(-1).view(np.uint8)))
        at += array.nbytes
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


def read(stream: BinaryIO) -> tuple[dict, int] | None:
    """The next message and its bytes; None at the end of the stream."""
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
        arrays = [_array(body, *entry) for entry in parsed["arrays"]]
        content = _unpack(parsed["content"], arrays)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
        raise ProtocolError(f"a message that does not read: {error}") from error
    if not isinstance(content, dict):
        raise ProtocolError("a message that does not read: no header")
    return content, _HEAD.size + header_bytes + body_bytes


def _array(body: bytearray, dtype: str, shape: list[int], at: int) -> np.ndarray:
    kind = np.dtype(dtype)
    if kind.kind not in _KINDS:
        raise ValueError(f"an array of {dtype}")
    shape = [int(n) for n in shape]
    count = math.prod(shape)
    if any(n < 0 for n in shape) or at < 0 or at + count * kind.itemsize > len(body):
        raise ValueError("an array outside its message")
    if not count:
        return np.zeros(shape, kind.newbyteorder("="))
    found = np.frombuffer(body, kind, count, at).reshape(shape)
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
