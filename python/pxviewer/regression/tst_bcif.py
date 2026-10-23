"""The self-contained BinaryCIF encoder/decoder (pxviewer.bcif).

That module is meant to be copyable on its own, so these exercises lean only on numpy --
they encode, decode, and check the values survive, including the fiddly bits of the
StringArray encoding (unique-string dedup, repeats, empty strings).
"""

from __future__ import absolute_import, division, print_function

import sys

from libtbx.test_utils import approx_equal, raises

from pxviewer.regression.tst_utils import _exercise_selected, have, skip

if not have("numpy"):
    skip("numpy not available")

from pxviewer import bcif                           # noqa: E402


def roundtrip(categories, header="BLOCK"):
    return bcif.decode(bcif.encode(header, categories))[header]


def exercise_number_column_types_roundtrip():
    cat = bcif.category("_pt", 3, [
        bcif.number_column("i", [1, 2, 3], bcif.INT32),
        bcif.number_column("f", [1.5, 2.5, 3.5], bcif.FLOAT32),
    ])
    out = roundtrip([cat])["_pt"]
    assert out["i"] == [1, 2, 3]
    assert approx_equal(list(out["f"]), [1.5, 2.5, 3.5])


def exercise_string_column_dedups_and_indexes():
    """Repeats must map back to the same string; order of first appearance preserved."""
    cat = bcif.category("_s", 5, [bcif.string_column("v", ["O", "C", "C", "N", "O"])])
    assert roundtrip([cat])["_s"]["v"] == ["O", "C", "C", "N", "O"]


def exercise_string_column_handles_empty_and_none():
    cat = bcif.category("_s", 4, [bcif.string_column("v", ["", "A", None, "A"])])
    assert roundtrip([cat])["_s"]["v"] == ["", "A", "", "A"]


def exercise_leading_underscore_is_added():
    out = roundtrip([bcif.category("thing", 1,
                                   [bcif.number_column("n", [1], bcif.INT32)])])
    assert "_thing" in out


def exercise_multi_char_strings_offsets():
    """Offsets delimit variable-length uniques; a classic place to get an off-by-one."""
    vals = ["ALA", "G", "TRP", "G", "ALA"]
    cat = bcif.category("_r", len(vals), [bcif.string_column("comp", vals)])
    assert roundtrip([cat])["_r"]["comp"] == vals


def exercise_malformed_columns_and_documents_are_rejected():
    """The wire format is strict: no bool type codes, multidimensional byte
    payloads, coerced strings, truncated row counts, or malformed documents."""
    for call in (
        lambda: bcif.number_column(3, [1]),
        lambda: bcif.number_column("x", [1], True),
        lambda: bcif.number_column("x", [1], 999),
        lambda: bcif.number_column("x", [[1, 2], [3, 4]]),
        lambda: bcif.number_column("x", [1, True]),
        lambda: bcif.number_column("x", [float("nan")]),
        lambda: bcif.number_column("x", [1.5], bcif.INT32),
        lambda: bcif.number_column("x", [-1], bcif.UINT8),
        lambda: bcif.string_column(3, ["A"]),
        lambda: bcif.string_column("s", "ABC"),
        lambda: bcif.string_column("s", {"A": 1}),
        lambda: bcif.string_column("s", [1]),
        lambda: bcif.category(3, 1, []),
        lambda: bcif.category("", 1, []),
        lambda: bcif.category("c", True, []),
        lambda: bcif.category("c", 1.5, []),
        lambda: bcif.category("c", -1, []),
        lambda: bcif.category("c", 1, "abc"),
        lambda: bcif.encode(3, []),
        lambda: bcif.encode("h", "abc"),
        lambda: bcif.encode("h", [], encoder=3),
        lambda: bcif.decode("not-bytes"),
        lambda: bcif.decode(b"not-msgpack"),
    ):
        with raises(ValueError):
            call()

    column = bcif.number_column("x", [1, 2])
    for call in (
        lambda: bcif.category("c", 1, [column]),
        lambda: bcif.category("c", 2, [column, column]),
        lambda: bcif.encode("h", [{"name": "_c", "rowCount": 1,
                                   "columns": [column]}]),
    ):
        with raises(ValueError):
            call()


def run():
    for name, fn in sorted(globals().items()):
        if name.startswith("exercise") and _exercise_selected(name):
            print("  %s" % name)
            sys.stdout.flush()
            fn()
    print("OK")


if __name__ == "__main__":
    run()
