"""Consistency constraint: our severity>=1.0 level set must reproduce the
analyzers' own outlier flags exactly. If it diverges, the severity mapping is
miscalibrated. This is the evidence the calibration is inherited, not invented.

Run under phenix python: libtbx.python hotspots/check_consistency.py [model]
"""
import sys

from events import (_load_shared, _rama_event, _rota_event, load_hierarchy)

ve = _load_shared()


def _hierarchy_interface(hierarchy):
    if not callable(getattr(hierarchy, "models", None)) or \
            not callable(getattr(hierarchy, "atoms", None)):
        raise ValueError(f"hierarchy must be a PDB hierarchy, got {hierarchy!r}")
    try:
        list(hierarchy.models())
        hierarchy.atoms()
    except Exception as exc:
        raise ValueError("hierarchy could not provide models and atoms") from exc
    return hierarchy


def check(hierarchy):
    hierarchy = _hierarchy_interface(hierarchy)
    ok = True
    channels = (
        ("rama", ve.extract_ramachandran, _rama_event),
        ("rota", ve.extract_rotamer, _rota_event),
    )
    for name, extract, adapt in channels:
        shared = extract(hierarchy)
        events = [adapt(e) for e in shared]
        ours = {e.meta["id"] for e in events if e.is_outlier}
        theirs = {e.detail["id"] for e in shared if e.outlier}
        missing = theirs - ours    # analyzer flagged, we didn't  (false negatives)
        extra = ours - theirs      # we flagged, analyzer didn't  (false positives)
        status = "OK" if not missing and not extra else "MISMATCH"
        if missing or extra:
            ok = False
        print(f"[{status}] {name}: analyzer={len(theirs)} ours={len(ours)} "
              f"missing={len(missing)} extra={len(extra)}")
        for i in sorted(missing):
            print(f"    MISSING (analyzer outlier, we didn't flag): {i}")
        for i in sorted(extra):
            print(f"    EXTRA   (we flagged, analyzer didn't):      {i}")
    return ok


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "/root/data/pdb_mmcif/te/1tec.cif.gz"
    print(f"model: {path}")
    ok = check(load_hierarchy(path))
    print("\nCONSISTENCY:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
