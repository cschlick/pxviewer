# Symmetry mates: cross-symmetry atoms, bonds, and expansion

Design for rendering content that exists only through crystallographic
symmetry — atoms and contacts cctbx knows (`plain_pair_sym_table`) but no
ASU-only view can draw. Written before implementation; this is the roadmap.

## Motivating moment

Insulin T6 (4INS, R3:H): each axial Zn sits on the crystallographic threefold
(occupancy 0.33), coordinated by three His10 NE2 atoms from three different
asymmetric units. The ASU contains one of the three ligands; the other two
are symmetry mates reachable only through `rt_mx`. `paper/fig_xsym.py`
produces the figure by hand-expanding the PDB into extra chains — proof the
content is real, and proof the app cannot represent it natively.

## The verified substrate (what cctbx knows vs. what it doesn't)

Measured on 4INS (DataManager → `model.process(make_restraints=True)`, and
confirmed on the full `pdb_interpretation` path):

- **Restraints are intra-ASU, by design.** `get_all_bond_proxies()` returns
  854 simple + **0** sym. Even full phenix interpretation reports
  `disulfides: simple=6, symmetry=0`, `custom bonds: simple=0, symmetry=0`
  and lists only the intra-ASU His→Zn coordination. Angle proxies cannot
  span symmetry at all (three i_seqs on one structure).
- **Proximity crosses the boundary; bond assertions do not.**
  `plain_pair_sym_table.symmetry_edge_list()` carries `(i_seq, j_seq, rt_mx)`
  edges — the nonbonded neighbor list, not a bond graph: the insulin Zn's
  entry lists the His ligands at 2.08–2.11 Å *alongside* Zn→Zn self-pairs
  and five waters. pdb file LINK records do declare the cross-boundary
  bonds (with ops), but pdb_interpretation ignores LINK entirely — verified
  by stripping them: the proxy set is unchanged — and `bond_proxies.asu`
  stays empty.
- **The table faithfully shows the restraints.** `extract_bonds` /
  `extract_angles` iterate `.simple` proxies — intra-ASU only, correctly
  documented ("the asu half is excluded"). It is not a bug; sym bonds were
  never restraints on this path.

## Display policy: cctbx objects only

pxviewer draws only what cctbx objects contain. Mol\*'s computed-contact
inference (the `'interactions'` representation, the computed-interactions
custom prop and its hover labels) is disabled outright — no GUI or API
surface can turn it on. The only interaction lines on screen are pairs
Python supplies through `session.set_interactions`, and the contract for
those is that they are extracted from cctbx objects — e.g.
`plain_pair_sym_table` edges via `app.cross_symmetry_bonds`. Connectivity
edges drawn this way are bonds cctbx *knows*, not bonds pxviewer inferred,
and they carry no restraint delta.

Conclusion: cctbx restrains **nothing** across the ASU boundary unless a
`bond_proxies.asu` entry carries it — the only symmetry-aware term in the
energy is nonbonded, which is an interaction, not a restraint (no ideal
value to score). The viewer therefore draws **only restraint-backed bonds**:
separating "bond" from "contact" inside the pair table's proximity list by
a distance cutoff would be pxviewer inference, which the architecture
forbids. Where a restraint-backed sym bond exists (edits
`symmetry_operation`, sym disulfides) it is drawn via `asu_mappings` and
carries a real delta; pair-table contacts remain available to
`cross_symmetry_bonds`/`set_interactions` explicitly *as contacts*.

## The design: ghost atoms, one index space

Every semantic layer (display, interactions, selections, measurements,
tables) assumes atoms live in the ASU. Rather than patching each verb with a
cross-model special case, `LiveSession` gains **mate rows**: extra atoms
appended to the wire topology, each tagged `(source_i_seq, rt_mx, op_label)`.

- **Wire contract unchanged.** Positional identity holds; mates are just
  more rows at the end. Interactions, measurements, focus, selections,
  clip, highlights, attribute coloring all work on them for free — including
  bonds from an ASU atom to a mate, the thing currently unrepresentable.
- **Derived coordinates.** ghost_xyz = `orthogonalize(rt × fractionalize
  (source))`, recomputed on `session.push` so mates track drags and
  minimization. Mates are read-only: mutation routes to the source or
  refuses.
- **`_atom_site.id` stays sequential** — ghost rows continue the series, so
  the frontend index-map invariant holds.
- **Dedupe.** A mate landing within ~0.1 Å of an existing site is the same
  atom (special positions: `rt*Zn101 ≈ Zn101`) and produces no ghost row —
  this is what makes the insulin site show exactly the missing His rings.
- **Scope is view state, not data.** Toggling off drops the rows; the ghost
  set is re-derivable from `(ops, scope)` at any time. Ghost indices are
  per-session.

## Identity and presentation

Each ghost has two identities: chemistry (the source's chain/resseq/name —
it *is* that residue, rotated) and copy (which `rt_mx` produced it).

- **Atoms table:** mate rows appear, labeled with the copy
  (`HIS B 10 · 2_555`), grouped/flagged as symmetry mates. Counts show
  `N atoms (+M mates)`, never silently summed.
- **Selections:** `symmetry_mate` predicate reaches ghosts. Chemistry
  selectors (`chain B`, `resseq 10`) match the **ASU only** — keeps every
  compute verb honest by default instead of silently double-counting
  copies. `chain B and symmetry_mate` is the explicit combined form.
- **Picks:** a mate reports "sym mate of HIS B10" (ghost → source + rt) and
  can itself anchor "show mates around *this* copy" — recursion is natural.
- **Bonds table:** sym rows merge in, endpoints carrying the copy label;
  `—` in delta for connectivity rows, real deltas for restraint-backed ones.
- **Objects tree:** a "Symmetry mates (n)" group per model — the toggle
  affordance, expandable per-op.

## The API (as landed)

```python
session.add_symmetry_mates(ops=None, sources=None, tolerance=0.1) -> [ghost iseqs]
session.clear_symmetry_mates()
session.mate_info(i)               # {index, source, op, label} or None
session.mate_indices()             # ghost wire indices
session.model_atom_count           # ASU/wire boundary; session.n_atoms is wire
session.source_atom_index(i)       # i, or a ghost's source
session.select_by(selection="symmetry_mate")           # ghost rows
session.select_by(selection="X and symmetry_mate")     # ghosts of X-sources

app.show_symmetry_mates(mid=None, around=None, ops=None, distance_max=2.7)
app.hide_symmetry_mates(mid=None)
app.cross_symmetry_bonds(mid=None, distance_max=2.7)
#   -> [{i, j, op, label, distance, i_ghost, j_ghost, i_folded, j_folded}]
```

| intent | scope | extent |
| --- | --- | --- |
| "What completes this site?" | `around=selection`, bonded | the bonding residues |
| "What packs against this region?" | `around=selection`, contacts cutoff | shell around it (pending) |
| "What does the assembly look like?" | `ops=[...]` or all non-identity smx | whole partner ASU |

GUI: a "Symmetry mates" group in Tools — "Show mates…" opens a dialog
(bonded-to-selection / bonded-everywhere / full expansion, plus the bond
cutoff), "Hide" drops the ghost rows. Both go through the shared AppCore
verbs, so MCP/kernel callers get the same semantics.

## Slice order

1. **Ghost substrate** ✅ — `LiveSession` mate rows: `add_symmetry_mates` /
   `clear_symmetry_mates`, fractional-space derived coords, special-position
   folding, sequential `_atom_site.id`s, push-time re-derivation (`push` on an
   n_model frame recomputes ghosts; `changed` auto-expands to a source's
   ghosts and refuses ghost indices). Registry `(source, op) → ghost | -1`.
   `_retopologize` re-encodes and refreshes the replay frame — the frontend
   learns new rows on reconnect, so the app verbs reload the viewport.
2. **`cross_symmetry_bonds` + `show_symmetry_mates`** ✅ — the surgical path:
   `plain_pair_sym_table.symmetry_edge_list()` filtered to near-covalent
   distance (≤2.7 Å — the table also records nonbonded neighbors) → whole-
   residue sources → ghost materialization. `ops=` scope materializes a
   partner ASU. `measure_selection` and `generate_map_from_selection` read
   the wire frame, so ghost atoms measure and contribute density.
3. **Presentation** — atoms-table mate rows (copy labels, `+N mates` counts),
   objects-tree group, pick reporting ("sym mate of HIS B10"). The
   `symmetry_mate` predicate is in; the tree/tables are pending.
   **Bonds draw** ✅ — the topology carries a `_pxviewer_bond` category
   (`atom_1`, `atom_2`, `type_id` on wire indices, typed with the
   `_molstar_bond_site` vocabulary). It serializes `bond_proxies.simple`
   (origin-typed: covale/disulf/metalc/hydrog), the image of every ASU bond
   under each materialized op (ghost–ghost sticks for an expanded partner),
   and `bond_proxies.asu` restraints resolved to ghost or folded endpoints
   via `asu_mappings.get_rt_mx_ji` — every drawn bond is restraint-backed;
   `asu` stays empty until an edit `symmetry_operation` (or a sym
   disulfide) puts a restraint there. The
   frontend feeds it to Mol* `IndexPairBonds` (`maxDistance: Infinity`) on
   every trajectory frame model — where the category exists, Mol* distance
   inference is off entirely — and a custom `interBondsValidUnitPair` lets
   declared bonds into ion/water units through Mol*'s gate. Escape hatch for
   comparison figures: `session.set_bond_source("infer")` /
   `app.set_bond_source("infer", mid)` drops the category so Mol* renders its
   own heuristics — API-only, never offered in the GUI.
4. **Tables** — symmetry-bond section (connectivity rows; restraint-backed
   rows if any exist).
5. **Expansion scopes** — `extent="chain"`, contact-shell generator, per-op
   objects-tree checkboxes.
6. **Figure** — `fig_xsym.py` rebuilt on the real API.

## Guardrails

- No crystal symmetry → the verb refuses cleanly (boxed/P1-only models).
- Ghost coords are never client-writable; `push` recomputes them.
- Special-position dedupe is positional (~0.1 Å), not identity — mates that
  coincide with *any* existing site produce no row.
- Ghost rows never enter selections by chemistry (explicit predicate only),
  so compute verbs cannot silently double-count.
