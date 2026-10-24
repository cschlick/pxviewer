"""Add explicit hydrogens to a model with reduce2 (MolProbity).

Contact and clash analysis is far more reliable with real hydrogens: probe2 can
then use actual H positions and directionality instead of guessing from heavy
atoms, so no vdW/H-bond heuristics are needed. reduce2 places and optimizes the
hydrogens (including Asn/Gln/His flips) exactly as MolProbity expects.
"""

from __future__ import annotations

import os
import tempfile
from typing import Any


def hydrogens_available() -> bool:
    """True when the monomer library reduce2 needs is present."""
    from .geometry import monomer_library_available

    return monomer_library_available()


def _data_manager(data_manager: Any) -> Any:
    if data_manager is None or not all(
            callable(getattr(data_manager, name, None))
            for name in ("process_model_file", "get_model")):
        raise ValueError("data_manager must provide process_model_file() and get_model()")
    return data_manager


def add_hydrogens(model: Any, *, flip: bool = True, data_manager: Any = None) -> Any:
    """Return a new model with explicit H placed and optimized by reduce2.

    Runs reduce2 ``approach=add`` with ``n_terminal_charge=no_charge`` — the mode
    that avoids the N-terminal propeller placement which otherwise crashes on these
    inputs — and, when ``flip`` is set, ``add_flip_movers=True`` for the MolProbity
    Asn/Gln/His flip and H-bond-network optimization. cctbx exposes no in-memory
    entry point, so the result is written to a temp file and reloaded.
    """
    if not isinstance(flip, bool):
        raise ValueError(f"flip must be a bool, got {flip!r}")
    serialize = getattr(model, "model_as_pdb", None)
    if not callable(serialize):
        raise ValueError("model must provide model_as_pdb()")
    if data_manager is not None:
        _data_manager(data_manager)
    pdb_text = serialize()
    if not isinstance(pdb_text, str):
        raise ValueError("model_as_pdb() must return text")
    if not pdb_text.strip() or "\0" in pdb_text:
        raise ValueError("model_as_pdb() must return non-empty PDB text")

    from iotbx.cli_parser import run_program
    from mmtbx.programs import reduce2

    from .cctbx_io import data_manager as _dm

    with tempfile.TemporaryDirectory(prefix="pxviewer-reduce2-") as workdir:
        in_path = os.path.join(workdir, "in.pdb")
        out_path = os.path.join(workdir, "in_H.pdb")
        with open(in_path, "w") as fh:
            fh.write(pdb_text)

        args = [in_path, "approach=add", "n_terminal_charge=no_charge",
                # Ions and other het residues have no hydrogens (so no H restraints);
                # without this reduce2 stops with "Restraints were not found for: NA CA".
                "ignore_missing_restraints=True",
                f"output.filename={out_path}", "output.overwrite=True"]
        if flip:
            args.append("add_flip_movers=True")
        with open(os.devnull, "w") as devnull:
            run_program(program_class=reduce2.Program, args=args, logger=devnull)

        if not os.path.isfile(out_path) or os.path.getsize(out_path) == 0:
            raise ValueError("reduce2 did not produce a hydrogenated model")
        dm = _data_manager(_dm(data_manager))
        dm.process_model_file(out_path)
        result = dm.get_model(out_path)
        if result is None or not callable(getattr(result, "get_hierarchy", None)):
            raise ValueError("reduce2 did not produce a cctbx model")
        return result
