"""A minimal, self-contained BinaryCIF encoder and decoder.

BinaryCIF (https://github.com/molstar/BinaryCIF) is the compact binary form of CIF
that Mol* reads: a MessagePack document wrapping a set of CIF categories, each column
a typed array put through a chain of reversible *encodings*. The full format defines
seven encodings, but six of them (Delta, RunLength, IntegerPacking, FixedPoint, …)
only compress — a decoder reconstructs the same values whether or not they are used.
So this module implements just the two *terminal* encodings, which is all you need to
write a valid file:

  - **ByteArray** — a numeric column as raw little-endian bytes plus a type code.
  - **StringArray** — a string column as the unique strings concatenated, an
    ``offsets`` array delimiting them, and a per-row ``indices`` array. It matches the
    Mol* decoder exactly: strings are rebuilt as ``['', u0, u1, …]`` and each row is
    read as ``strings[index + 1]``, so indices are 0-based into the unique list and
    ``offsets`` has one more entry than there are unique strings.

The document layout is::

    {version, encoder, dataBlocks: [{header, categories: [
        {name, rowCount, columns: [{name, data: {data, encoding}, mask}]}]}]}

Depends only on numpy and msgpack — copy this file into any project as-is.
"""

from __future__ import annotations

import operator
from collections.abc import Mapping
from typing import Any, Dict, Iterable, List, Sequence

import msgpack
import numpy as np

__all__ = [
    "INT8", "INT16", "INT32", "UINT8", "UINT16", "UINT32", "FLOAT32", "FLOAT64",
    "number_column", "string_column", "category", "encode", "decode",
]

# BinaryCIF data-type codes (Mol* Encoding.DataType).
INT8, INT16, INT32 = 1, 2, 3
UINT8, UINT16, UINT32 = 4, 5, 6
FLOAT32, FLOAT64 = 32, 33

#: type code -> explicit little-endian numpy dtype. BinaryCIF is little-endian.
_DTYPE: Dict[int, str] = {
    INT8: "<i1", INT16: "<i2", INT32: "<i4",
    UINT8: "<u1", UINT16: "<u2", UINT32: "<u4",
    FLOAT32: "<f4", FLOAT64: "<f8",
}

_INT_RANGE = {
    INT8: (-(1 << 7), (1 << 7) - 1),
    INT16: (-(1 << 15), (1 << 15) - 1),
    INT32: (-(1 << 31), (1 << 31) - 1),
    UINT8: (0, (1 << 8) - 1),
    UINT16: (0, (1 << 16) - 1),
    UINT32: (0, (1 << 32) - 1),
}


def _normalized_name(name: Any, label: str) -> str:
    if (not isinstance(name, str) or not name or name != name.strip()
            or "\0" in name):
        raise ValueError(f"{label} must be a non-empty string, got {name!r}")
    return name


def _normalized_type_code(type_code: Any) -> int:
    if isinstance(type_code, bool):
        raise ValueError("BinaryCIF type code must be an integer, got a bool")
    try:
        code = operator.index(type_code)
    except TypeError as exc:
        raise ValueError(
            f"BinaryCIF type code must be an integer, got {type_code!r}") from exc
    if code not in _DTYPE:
        raise ValueError(f"unknown BinaryCIF type code {code!r}")
    return code


def _sequence(value: Any, label: str) -> List[Any]:
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{label} must be a sequence, got {value!r}")
    try:
        return list(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a sequence, got {value!r}") from exc


def _numeric_array(array: Any, type_code: int) -> np.ndarray:
    if isinstance(array, (str, bytes, bytearray, Mapping)):
        raise ValueError("a numeric BinaryCIF column must be a sequence")
    try:
        items = list(array)
        raw = np.asarray(items)
    except (TypeError, ValueError) as exc:
        raise ValueError("a numeric BinaryCIF column must be a one-dimensional array") from exc
    if raw.ndim != 1:
        raise ValueError("a numeric BinaryCIF column must be one-dimensional")
    if any(isinstance(item, (bool, np.bool_)) for item in items):
        raise ValueError("a numeric BinaryCIF column must not contain booleans")
    if raw.dtype.kind == "b" or raw.dtype.kind not in "iuf":
        raise ValueError("a numeric BinaryCIF column must contain real numbers")
    if not np.isfinite(raw).all():
        raise ValueError("a numeric BinaryCIF column must contain only finite values")
    if type_code in _INT_RANGE:
        lo, hi = _INT_RANGE[type_code]
        if raw.size:
            if not (np.equal(raw, np.floor(raw)).all()
                    and raw.min() >= lo and raw.max() <= hi):
                raise ValueError(
                    f"values do not fit the requested BinaryCIF type {type_code}")
    arr = np.ascontiguousarray(raw, dtype=_DTYPE[type_code])
    if not np.isfinite(arr).all():
        raise ValueError("values do not fit the requested BinaryCIF type")
    return arr


def _validated_column(column: Any) -> Dict[str, Any]:
    if not isinstance(column, Mapping):
        raise ValueError(f"BinaryCIF column must be a mapping, got {column!r}")
    _normalized_name(column.get("name"), "BinaryCIF column name")
    data = column.get("data")
    if not isinstance(data, Mapping):
        raise ValueError("BinaryCIF column data must be a mapping")
    if not isinstance(data.get("data"), (bytes, bytearray, memoryview)):
        raise ValueError("BinaryCIF column data must be bytes")
    encoding = data.get("encoding")
    if isinstance(encoding, (str, bytes, bytearray, Mapping)):
        raise ValueError("BinaryCIF column encoding must be a sequence")
    try:
        steps = list(encoding)
    except TypeError as exc:
        raise ValueError("BinaryCIF column encoding must be a sequence") from exc
    if not steps or not all(isinstance(step, Mapping) for step in steps):
        raise ValueError("BinaryCIF column encoding must contain encoding mappings")
    mask = column.get("mask")
    if mask is not None and not isinstance(mask, Mapping):
        raise ValueError("BinaryCIF column mask must be a mapping or None")
    return dict(column)


def _validated_category(category: Any) -> Dict[str, Any]:
    if not isinstance(category, Mapping):
        raise ValueError(f"BinaryCIF category must be a mapping, got {category!r}")
    _normalized_name(category.get("name"), "BinaryCIF category name")
    row_count = category.get("rowCount")
    if isinstance(row_count, bool):
        raise ValueError("BinaryCIF row count must be an integer, got a bool")
    try:
        row_count = operator.index(row_count)
    except TypeError as exc:
        raise ValueError(
            f"BinaryCIF row count must be an integer, got {row_count!r}") from exc
    if row_count < 0:
        raise ValueError("BinaryCIF row count must be nonnegative")
    columns = _sequence(category.get("columns"), "BinaryCIF columns")
    if not all(isinstance(col, Mapping) for col in columns):
        raise ValueError("BinaryCIF columns must be mappings")
    names = []
    validated = []
    for original in columns:
        col = _validated_column(original)
        name = col["name"]
        if name in names:
            raise ValueError(f"duplicate BinaryCIF column name {name!r}")
        names.append(name)
        try:
            rows = len(_decode(col["data"]["data"], col["data"]["encoding"]))
        except Exception as exc:
            raise ValueError(
                f"BinaryCIF column {name!r} cannot be decoded") from exc
        if rows != row_count:
            raise ValueError(
                f"BinaryCIF category row count {row_count} does not match "
                f"column {name!r} length {rows}")
        validated.append(col)
    out = dict(category)
    out["columns"] = validated
    return out


# -- encoding ----------------------------------------------------------------

def _byte_array(array: Any, type_code: int) -> Dict[str, Any]:
    """A typed array as a ByteArray-encoded ``{data, encoding}`` block."""
    code = _normalized_type_code(type_code)
    arr = _numeric_array(array, code)
    return {"data": arr.tobytes(), "encoding": [{"kind": "ByteArray", "type": code}]}


def number_column(name: str, array: Any, type_code: int = FLOAT32) -> Dict[str, Any]:
    """A numeric column. ``array`` is anything array-like; ``type_code`` picks the wire
    type (default float32). No mask — the column is treated as fully present."""
    return {"name": _normalized_name(name, "BinaryCIF column name"),
            "data": _byte_array(array, type_code), "mask": None}


def string_column(name: str, values: Iterable[Any]) -> Dict[str, Any]:
    """A string column, StringArray-encoded.

    Builds the unique-string table in first-appearance order, the per-row 0-based
    indices into it, and the character offsets delimiting the uniques within the
    concatenated ``stringData``. ``None`` becomes the empty string.
    """
    name = _normalized_name(name, "BinaryCIF column name")
    raw_values = _sequence(values, "BinaryCIF string values")
    items: List[str] = []
    for value in raw_values:
        if value is None:
            items.append("")
        elif isinstance(value, str) and "\0" not in value:
            items.append(value)
        else:
            raise ValueError(
                f"BinaryCIF string values must be strings or None, got {value!r}")
    uniques: List[str] = []
    index_of: Dict[str, int] = {}
    indices = np.empty(len(items), dtype="<i4")
    for i, s in enumerate(items):
        j = index_of.get(s)
        if j is None:
            j = len(uniques)
            index_of[s] = j
            uniques.append(s)
        indices[i] = j

    offsets = np.zeros(len(uniques) + 1, dtype="<i4")
    acc = 0
    for k, s in enumerate(uniques):
        acc += len(s)
        offsets[k + 1] = acc

    encoding = {
        "kind": "StringArray",
        "dataEncoding": [{"kind": "ByteArray", "type": INT32}],
        "stringData": "".join(uniques),
        "offsetEncoding": [{"kind": "ByteArray", "type": INT32}],
        "offsets": offsets.tobytes(),
    }
    return {"name": name,
            "data": {"data": indices.tobytes(), "encoding": [encoding]},
            "mask": None}


def category(name: str, row_count: int, columns: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """One CIF category. ``name`` gets a leading underscore if it lacks one."""
    name = _normalized_name(name, "BinaryCIF category name")
    if isinstance(row_count, bool):
        raise ValueError("BinaryCIF row count must be an integer, got a bool")
    try:
        row_count = operator.index(row_count)
    except TypeError as exc:
        raise ValueError(
            f"BinaryCIF row count must be an integer, got {row_count!r}") from exc
    if row_count < 0:
        raise ValueError("BinaryCIF row count must be nonnegative")
    cols = [_validated_column(col) for col in _sequence(columns, "BinaryCIF columns")]
    cat = _validated_category(
        {"name": name, "rowCount": row_count, "columns": cols})
    if not cat["name"].startswith("_"):
        cat["name"] = "_" + cat["name"]
    return cat


def encode(header: str, categories: Sequence[Dict[str, Any]], *,
           encoder: str = "pxviewer-bcif") -> bytes:
    """Serialize one data block of ``categories`` to BinaryCIF bytes."""
    header = _normalized_name(header, "BinaryCIF block header")
    encoder = _normalized_name(encoder, "BinaryCIF encoder")
    cats = [_validated_category(cat)
            for cat in _sequence(categories, "BinaryCIF categories")]
    for cat in cats:
        cat["columns"] = [_validated_column(col) for col in cat["columns"]]
    doc = {
        "version": "0.3.0",
        "encoder": encoder,
        "dataBlocks": [{"header": header, "categories": cats}],
    }
    return msgpack.packb(doc, use_bin_type=True)


# -- decoding (for round-trip tests; handles only what this module writes) ----

def _apply(step: Dict[str, Any], data: bytes) -> List[Any]:
    kind = step["kind"]
    if kind == "ByteArray":
        return np.frombuffer(data, dtype=_DTYPE[step["type"]]).tolist()
    if kind == "StringArray":
        offsets = _decode(step["offsets"], step["offsetEncoding"])
        indices = _decode(data, step["dataEncoding"])
        s = step["stringData"]
        strings = [""]
        for i in range(1, len(offsets)):
            strings.append(s[offsets[i - 1]:offsets[i]])
        return [strings[idx + 1] for idx in indices]
    raise ValueError(f"unsupported encoding {kind!r}")


def _decode(data: bytes, encoding: Sequence[Dict[str, Any]]) -> List[Any]:
    """Apply an encoding chain (outermost first) to raw bytes."""
    result: Any = data
    for step in reversed(list(encoding)):
        result = _apply(step, result)
    return result


def decode(data: bytes) -> Dict[str, Dict[str, Dict[str, List[Any]]]]:
    """Decode BinaryCIF bytes to ``{block_header: {category: {column: [values]}}}``.

    Understands only the ByteArray and StringArray encodings this module emits, which
    is enough to round-trip anything :func:`encode` produced.
    """
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError(f"BinaryCIF data must be bytes, got {data!r}")
    try:
        doc = msgpack.unpackb(bytes(data), raw=False)
        if not isinstance(doc, Mapping):
            raise ValueError("document is not a mapping")
        blocks = doc["dataBlocks"]
        if isinstance(blocks, (str, bytes, bytearray, Mapping)):
            raise ValueError("dataBlocks is not a sequence")
        out: Dict[str, Any] = {}
        for block in blocks:
            if not isinstance(block, Mapping):
                raise ValueError("data block is not a mapping")
            categories = block["categories"]
            if isinstance(categories, (str, bytes, bytearray, Mapping)):
                raise ValueError("categories is not a sequence")
            cats: Dict[str, Any] = {}
            for cat in categories:
                if not isinstance(cat, Mapping):
                    raise ValueError("category is not a mapping")
                columns = cat["columns"]
                if isinstance(columns, (str, bytes, bytearray, Mapping)):
                    raise ValueError("columns is not a sequence")
                cats[cat["name"]] = {
                    col["name"]: _decode(col["data"]["data"], col["data"]["encoding"])
                    for col in columns
                }
            out[block["header"]] = cats
        return out
    except Exception as exc:
        raise ValueError("malformed BinaryCIF document") from exc
