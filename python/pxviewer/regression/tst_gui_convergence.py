"""GUI/MCP convergence lint: widgets reach the core only through public verbs.

The kernel's ``app`` IS the AppCore, so every public verb is already reachable
over MCP — the divergence risk is entirely on the widget side, where
``self._desktop._<name>`` reaches private state the wire can never see (figfuzz
audit). This test freezes the private-access surface to a curated allowlist;
any NEW ``self._desktop._`` access outside it fails.
"""

from __future__ import absolute_import, division, print_function

import re
import sys
from pathlib import Path

from pxviewer.regression.tst_utils import _exercise_selected


#: Reads of UI-domain state and pure-widget plumbing — legitimately private
#: (persisted prefs, the viewport widget, tree-population reads, pane state).
_PLUMBING = {
    "_active_model_id", "_can_hide", "_clip_padding",
    "_default_model_interactions", "_default_model_reps", "_default_shown_types",
    "_hotspot_hydrogens", "_loaded_summary", "_markers", "_minimize_idle",
    "_model_entry", "_models", "_reflections", "_settings",
    "_tug_diagnostics", "_tug_scope", "_tug_settle_seconds", "_tug_strength",
    "_viewport", "_volumes", "_warn",
}

#: Mutating helpers the widgets currently own outright. Tolerated so the lint
#: can land, but flagged for migration: each is an effect MCP code cannot
#: reproduce and should eventually become a public verb. Shrinking this set is
#: welcome; growing it fails.
_MUTATION_TODO = {
    "_clear_all", "_emit_loaded_changed", "_select_fragment", "_step_view",
}


def exercise_widgets_reach_only_allowlisted_private_paths():
    desktop = Path(__file__).resolve().parent.parent / "desktop.py"
    source = desktop.read_text()
    accessed = set(re.findall(r"self\._desktop\._[a-zA-Z_]+", source))
    accessed = {a.removeprefix("self._desktop.") for a in accessed}
    unknown = accessed - _PLUMBING - _MUTATION_TODO
    assert not unknown, (
        "new private core accesses from widgets: %s — route through a public "
        "AppCore verb instead, or argue the access is UI plumbing and add it "
        "to _PLUMBING in tst_gui_convergence.py" % sorted(unknown))


def exercise_allowlist_matches_current_accesses():
    """The allowlist tracks reality: an entry that no longer appears is stale."""
    desktop = Path(__file__).resolve().parent.parent / "desktop.py"
    accessed = set(re.findall(
        r"self\._desktop\.(_[a-zA-Z_]+)", desktop.read_text()))
    stale = (_PLUMBING | _MUTATION_TODO) - accessed
    # Stale entries are noted, not failed — a renamed access just leaves an
    # unused slot. Failing would couple the lint to unrelated refactors.
    if stale:
        print("    (stale allowlist entries: %s)" % sorted(stale))


def run():
    for name, fn in sorted(globals().items()):
        if name.startswith("exercise") and _exercise_selected(name):
            print("  %s" % name)
            sys.stdout.flush()
            fn()
    print("OK")


if __name__ == "__main__":
    run()
