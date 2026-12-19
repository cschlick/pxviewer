/**
 * Live coordinate streaming for pxviewer.
 *
 * The whole point is a Level-1, "as in-place as Mol* allows" update: parse the
 * topology (hierarchy + bonds) exactly once, then on every frame swap only the
 * conformation. We do that with a tiny custom state transform, `LiveTrajectory`,
 * that turns a topology `Model` plus a bare xyz frame into a one-frame
 * `Trajectory` via `Model.trajectoryFromModelAndCoordinates` (which reuses the
 * topology model and replaces just `atomicConformation`). Bumping the transform's
 * params re-runs only Model -> Structure -> Representation, and the representation
 * does a coordinate-only geometry update rather than a full rebuild.
 */

import { PluginStateObject as SO, PluginStateTransform } from 'molstar/lib/mol-plugin-state/objects';
import { StateObjectSelector, StateTransformer } from 'molstar/lib/mol-state';
import { PluginContext } from 'molstar/lib/mol-plugin/context';
import { Task } from 'molstar/lib/mol-task';
import { ParamDefinition as PD } from 'molstar/lib/mol-util/param-definition';
import { PostprocessingParams } from 'molstar/lib/mol-canvas3d/passes/postprocessing';
import { Bond, Model, Structure, StructureElement, StructureProperties, StructureSelection, Unit } from 'molstar/lib/mol-model/structure';
import { Color, ColorScale } from 'molstar/lib/mol-util/color';
import { Mat4, Vec2, Vec3, Vec4, Tensor } from 'molstar/lib/mol-math/linear-algebra';
import { Volume } from 'molstar/lib/mol-model/volume';
import { VolumeRepresentation3D } from 'molstar/lib/mol-plugin-state/transforms/representation';
import { createVolumeRepresentationParams } from 'molstar/lib/mol-plugin-state/helpers/volume-representation-params';
import { setSubtreeVisibility } from 'molstar/lib/mol-plugin/behavior/static/state';
import { ColorNames } from 'molstar/lib/mol-util/color/names';
import { CustomProperties } from 'molstar/lib/mol-model/custom-property';
import { arrayMin, arrayMax, arrayMean, arrayRms } from 'molstar/lib/mol-util/array';
import { ColorThemeCategory } from 'molstar/lib/mol-theme/color/categories';
import { Coordinates, Frame, Time } from 'molstar/lib/mol-model/structure/coordinates';
import { Script } from 'molstar/lib/mol-script/script';
import { MolScriptBuilder as MS } from 'molstar/lib/mol-script/language/builder';
import { CustomInteractions, InteractionsShape } from 'molstar/lib/extensions/interactions/transforms';
import { ShapeRepresentation3D } from 'molstar/lib/mol-plugin-state/transforms/representation';
import { StructureFocusRepresentation } from 'molstar/lib/mol-plugin/behavior/dynamic/selection/structure-focus-representation';
import { HighlightLoci } from 'molstar/lib/mol-plugin/behavior/dynamic/representation';
import { Binding } from 'molstar/lib/mol-util/binding';
import { MarkerAction } from 'molstar/lib/mol-util/marker-action';
import { StateTransforms } from 'molstar/lib/mol-plugin-state/transforms';
import { OrderedSet, SortedArray } from 'molstar/lib/mol-data/int';
import type { Canvas3DProps } from 'molstar/lib/mol-canvas3d/canvas3d';
import { decodeColor } from 'molstar/lib/mol-util/color/utils';
import { Shape } from 'molstar/lib/mol-model/shape';
import { Points } from 'molstar/lib/mol-geo/geometry/points/points';
import { PointsBuilder } from 'molstar/lib/mol-geo/geometry/points/points-builder';
import { Lines } from 'molstar/lib/mol-geo/geometry/lines/lines';
import { LinesBuilder } from 'molstar/lib/mol-geo/geometry/lines/lines-builder';
import { Mesh } from 'molstar/lib/mol-geo/geometry/mesh/mesh';
import { MeshBuilder } from 'molstar/lib/mol-geo/geometry/mesh/mesh-builder';
import { addSphere } from 'molstar/lib/mol-geo/geometry/mesh/builder/sphere';
import { addSimpleCylinder } from 'molstar/lib/mol-geo/geometry/mesh/builder/cylinder';
import { computeMarchingCubesMesh } from 'molstar/lib/mol-geo/util/marching-cubes/algorithm';
import { BoundaryHelper } from 'molstar/lib/mol-math/geometry/boundary-helper';
import { IndexPairBonds } from 'molstar/lib/mol-model-formats/structure/property/bonds/index-pair';
import { MoleculeType } from 'molstar/lib/mol-model/structure/model/types';
import { Column } from 'molstar/lib/mol-data/db';

// Calibrated against rendered pixels, not against the camera state. Measured with
// screenshots at known camera distances (2026-08-31, scripts/dev_snap.py): the
// render's effective half-angle tangent is ~1.0 -- as if the vertical fov were ~90
// deg -- while state.fov reads 45 deg and the projection code looks standard.
// Mechanism unidentified; the factor is what the screen does. If framing ever
// drifts (a Mol* upgrade), recalibrate the same way: aim at a known distance,
// screenshot, measure the fraction spanned. Used by orient() and focus(frame).
const FOV_CALIBRATION = 2.42;

// Representation types that draw polymer traces — they need whole-residue loci.
const POLYMER_REP_TYPES = new Set(['cartoon', 'backbone', 'ribbon', 'nucleotide-block']);

export interface AtomInfo {
    id: number;
    name: string;
    resname: string;
    resseq: number;
    chain: string;
    /**
     * The alternate conformation this atom belongs to, or '' when the atom is modeled
     * in only one. Without it a click is ambiguous on any structure with altlocs: both
     * conformers of THR 1 report the same name, residue and chain, so the two atoms are
     * indistinguishable to everything downstream.
     */
    altloc: string;
    /**
     * The structure-wide positional atom index — the same indexing every other channel
     * (selection, highlight, representations) speaks. Carried so Python can act on a
     * click (select the residue, run its own focus) without a fragile round-trip
     * through id/name/resseq matching.
     */
    index: number;
    /**
     * The Mol* type name of the representation the click landed on ('cartoon',
     * 'ball-and-stick', ...), or '' when the pick had none. A coarse visual like a
     * ribbon only resolves to a residue's anchor atom, so the Python side needs to
     * know whether an "atom" pick was really aimable.
     */
    repr: string;
}

// -- cctbx-declared connectivity ---------------------------------------------
// pxviewer serializes its bond graph as a `_pxviewer_bond` category in the
// topology BinaryCIF: (atom_1, atom_2, type_id) rows on wire indices, typed with
// the `_molstar_bond_site` vocabulary. Feeding it to `IndexPairBonds` on every
// frame model is what stops Mol* inferring bonds from coordinates — with the
// provider set, `computeIntraUnitBonds`/`findPairBonds` consume only these pairs
// (`trajectoryFromTopologyAndCoordinates` does exactly the same for its own
// topology format). `maxDistance: Infinity` keeps a declared bond drawn no
// matter where a drag puts the atoms — connectivity is topology, not geometry.
// BondType.Flag is a TypeScript const enum — no runtime object exists for the
// bundler to resolve, so the flag values below are the enum's numbers verbatim
// (Covalent=1, MetallicCoordination=2, HydrogenBond=4, Disulfide=8).
const PX_BOND_FLAG: Record<string, number> = {
    covale: 1,            // Covalent
    disulf: 1 | 8,        // Covalent | Disulfide
    metalc: 2,            // MetallicCoordination
    hydrog: 4,            // HydrogenBond
    custm: 4,             // user/misc restraint — borrows HydrogenBond's dashes
};
// Keyed on sourceData, not the model: every streamed frame produces a new
// frame model (a shallow copy sharing the same sourceData), and the graph only
// needs building once per topology.
const _pxBonds = new WeakMap<object, IndexPairBonds | undefined>();

export function pxviewerBonds(model: Model): IndexPairBonds | undefined {
    const source = (model.sourceData as any);
    if (_pxBonds.has(source)) return _pxBonds.get(source);
    let bonds: IndexPairBonds | undefined;
    // model.sourceData is the MmcifFormat produced by parseTrajectory: its frame
    // holds the raw categories the topology block was parsed from.
    const cat = source?.data?.frame?.categories?.['pxviewer_bond'];
    const atom1 = cat?.getField('atom_1');
    const atom2 = cat?.getField('atom_2');
    if (cat && atom1 && atom2) {
        const a = atom1.toIntArray();
        const b = atom2.toIntArray();
        const type = cat.getField('type_id');
        const flags = new Int32Array(a.length);
        const orders = new Int32Array(a.length).fill(1);
        for (let i = 0; i < a.length; i++) {
            flags[i] = type ? (PX_BOND_FLAG[type.str(i)] ?? 1) : 1;
        }
        bonds = IndexPairBonds.fromData({
            pairs: {
                indexA: Column.ofIntArray(a),
                indexB: Column.ofIntArray(b),
                flag: Column.ofIntArray(flags),
                order: Column.ofIntArray(orders),
            },
            count: model.atomicHierarchy.atoms._rowCount,
        }, { maxDistance: Infinity });
    }
    _pxBonds.set(source, bonds);
    return bonds;
}

/** Do units a and b share at least one declared _pxviewer_bond pair? Mirrors
 * Mol*'s `hasCommonStructConnRecord`, which is what it falls back to when the
 * water/ion gate closes — our index-pair graph gets the same courtesy so a
 * declared bond into an ion or water unit still draws. */
function pxBondBetween(unitA: Unit, unitB: Unit): boolean {
    if (unitA.model !== unitB.model || !Unit.isAtomic(unitA) || !Unit.isAtomic(unitB))
        return false;
    const indexPairs = IndexPairBonds.Provider.get(unitA.model);
    if (!indexPairs) return false;
    const [smaller, bigger] = unitA.elements.length < unitB.elements.length
        ? [unitA, unitB] : [unitB, unitA];
    const { offset, b: partners } = indexPairs.bonds;
    const { atomSourceIndex } = unitA.model.atomicHierarchy;
    const { invertedIndex } = Model.getInvertedAtomSourceIndex(unitA.model);
    const xs = smaller.elements, ys = bigger.elements;
    for (let e = 0, el = xs.length; e < el; ++e) {
        const srcA = atomSourceIndex.value(xs[e]);
        for (let i = offset[srcA], il = offset[srcA + 1]; i < il; ++i) {
            const eI = invertedIndex[partners[i]];
            if (SortedArray.indexOf(ys, eI) >= 0) return true;
        }
    }
    return false;
}

/** `interBondsValidUnitPair` for live structures carrying _pxviewer_bond.
 * A drop-in for the gate Mol* applies in `computeInterUnitBonds` (boundary
 * sphere check, then water/ion exclusion when dynamicBonds is off) — except
 * where its fallback only re-admits unit pairs sharing a struct_conn record,
 * ours re-admits pairs sharing a declared bond. Everything downstream of the
 * gate is already index-pair-aware, so a coordination bond into a Zn ion unit
 * or a covalent bond into a water unit is drawn exactly as declared. */
export function pxBondValidUnitPair(structure: Structure, unitA: Unit, unitB: Unit): boolean {
    if (!Structure.validUnitPair(structure, unitA, unitB)) return false;
    const mtA = unitA.model.atomicHierarchy.derived.residue.moleculeType;
    const mtB = unitB.model.atomicHierarchy.derived.residue.moleculeType;
    const notWater = (!Unit.isAtomic(unitA)
        || mtA[unitA.residueIndex[unitA.elements[0]]] !== MoleculeType.Water) &&
        (!Unit.isAtomic(unitB)
        || mtB[unitB.residueIndex[unitB.elements[0]]] !== MoleculeType.Water);
    const notIonA = !Unit.isAtomic(unitA)
        || mtA[unitA.residueIndex[unitA.elements[0]]] !== MoleculeType.Ion;
    const notIonB = !Unit.isAtomic(unitB)
        || mtB[unitB.residueIndex[unitB.elements[0]]] !== MoleculeType.Ion;
    if (notWater && notIonA && notIonB) return true;
    return pxBondBetween(unitA, unitB);
}

interface LiveTrajectoryParams {
    version: number;
    x: ArrayLike<number>;
    y: ArrayLike<number>;
    z: ArrayLike<number>;
}

/** Model (topology) + a single xyz frame -> one-frame Trajectory. */
export const LiveTrajectory = PluginStateTransform.BuiltIn({
    name: 'pxviewer-live-trajectory',
    display: { name: 'pxviewer Live Trajectory', description: 'One-frame trajectory driven by streamed coordinates.' },
    from: SO.Molecule.Model,
    to: SO.Molecule.Trajectory,
    params: {
        version: PD.Numeric(0),
        x: PD.Value<ArrayLike<number>>(new Float32Array(0), { isHidden: true }),
        y: PD.Value<ArrayLike<number>>(new Float32Array(0), { isHidden: true }),
        z: PD.Value<ArrayLike<number>>(new Float32Array(0), { isHidden: true }),
    },
})({
    apply({ a, params }) {
        return Task.create('pxviewer Live Trajectory', async () => {
            const model = a.data;
            const elementCount = model.atomicHierarchy.atoms._rowCount;
            const p = params as LiveTrajectoryParams;
            if (p.x.length !== elementCount) {
                throw new Error(
                    `frame has ${p.x.length} atoms but topology has ${elementCount}; ` +
                    `coordinates must be positionally aligned to the topology`
                );
            }
            const frame: Frame = {
                elementCount,
                time: Time(p.version, 'step'),
                x: p.x,
                y: p.y,
                z: p.z,
                xyzOrdering: { isIdentity: true },
            };
            const coordinates = Coordinates.create([frame], Time(1, 'step'), Time(0, 'step'));
            const trajectory = Model.trajectoryFromModelAndCoordinates(model, coordinates);
            // IndexPairBonds is a *dynamic* model property: every frame model
            // trajectoryFromModelAndCoordinates produces is a fresh object with
            // empty dynamic data, so the provider must be attached here, per
            // model — or the first streamed frame would silently revert to
            // Mol*'s distance inference.
            const pxBonds = pxviewerBonds(model);
            if (pxBonds) {
                IndexPairBonds.Provider.set(trajectory.representative, pxBonds);
            }
            return new SO.Molecule.Trajectory(trajectory, {
                label: 'Live Trajectory',
                description: `frame ${p.version}`,
            });
        });
    },
});
type LiveTrajectory = typeof LiveTrajectory;

/** Model -> Structure, like `builders.structure.createStructure` except the
 * inter-bond unit-pair gate is ours when the topology declares _pxviewer_bond —
 * the predicate is a Structure.create prop, so derived (scoped) structures
 * inherit it and no per-build patching can lose it on a frame update. */
const LiveStructure = PluginStateTransform.BuiltIn({
    name: 'pxviewer-live-structure',
    display: { name: 'pxviewer Live Structure', description: 'Structure for the live model.' },
    from: SO.Molecule.Model,
    to: SO.Molecule.Structure,
})({
    apply({ a }) {
        return Task.create('pxviewer Live Structure', async () => {
            const props: Structure.Props = { dynamicBonds: false };
            if (pxviewerBonds(a.data)) {
                props.interBondsValidUnitPair = pxBondValidUnitPair;
            }
            const s = Structure.ofModel(a.data, props);
            return new SO.Molecule.Structure(s, {
                label: 'Model', description: Structure.elementDescription(s),
            });
        });
    },
});
type LiveStructure = typeof LiveStructure;

// -- live difference-density box -----------------------------------------
// A small electron-density window streamed as a raw f32 grid + an explicit grid->Cartesian
// affine (see pxviewer.volume_io.encode_map_box). Built into a Mol* Volume exactly like the
// CUBE/DX parsers do (mol-model-formats/volume/cube.js) — no crystallographic cell, just the
// affine — and updated in place by bumping `version` and swapping `values` (same mechanism as
// LiveTrajectory), so the two isosurfaces (green +level, red -level) recompute per frame.

function buildDiffVolume(
    nx: number, ny: number, nz: number, values: Float32Array,
    origin: Vec3, stepX: Vec3, stepY: Vec3, stepZ: Vec3,
): Volume {
    // C-order grid (last index fastest) -> axisOrderSlowToFast [0,1,2], as cube.js uses.
    const space = Tensor.Space([nx, ny, nz], [0, 1, 2], Float32Array);
    const cells = Tensor.create(space, Tensor.Data1(values));
    const matrix = Mat4.fromTranslation(Mat4(), origin);       // grid (i,j,k) -> origin + i*stepX + j*stepY + k*stepZ
    Mat4.mul(matrix, matrix, Mat4.fromBasis(Mat4(), stepX, stepY, stepZ));
    return {
        label: 'diff-map',
        grid: {
            transform: { kind: 'matrix', matrix },
            cells,
            stats: { min: arrayMin(values), max: arrayMax(values), mean: arrayMean(values), sigma: arrayRms(values) },
        },
        instances: [{ transform: Mat4.identity() }],
        sourceData: { kind: 'custom', name: 'diff-map', data: {} } as any,
        customProperties: new CustomProperties(),
        _propertyData: Object.create(null),
        _localPropertyData: Object.create(null),
    } as Volume;
}

export const LiveDiffVolume = PluginStateTransform.BuiltIn({
    name: 'pxviewer-live-diff-volume',
    display: { name: 'pxviewer Live Difference Map', description: 'A streamed density window updated in place.' },
    from: SO.Root,
    to: SO.Volume.Data,
    params: {
        version: PD.Numeric(0),
        nx: PD.Numeric(0), ny: PD.Numeric(0), nz: PD.Numeric(0),
        values: PD.Value<Float32Array>(new Float32Array(0), { isHidden: true }),
        origin: PD.Value<Vec3>(Vec3(), { isHidden: true }),
        stepX: PD.Value<Vec3>(Vec3(), { isHidden: true }),
        stepY: PD.Value<Vec3>(Vec3(), { isHidden: true }),
        stepZ: PD.Value<Vec3>(Vec3(), { isHidden: true }),
    },
})({
    apply({ params }) {
        return Task.create('pxviewer Live Difference Map', async () => {
            const p = params as any;
            const vol = buildDiffVolume(p.nx, p.ny, p.nz, p.values, p.origin, p.stepX, p.stepY, p.stepZ);
            return new SO.Volume.Data(vol, { label: 'Difference Map', description: `v${p.version}` });
        });
    },
    // No custom update(): a param change re-runs apply(), rebuilding the Volume so both
    // isosurface children recompute against the fresh grid.
});
type LiveDiffVolume = typeof LiveDiffVolume;

// A validation-severity grid, built as a Mol* Volume the same way as the difference map —
// same affine-plus-grid machinery — but rendered as a value-colored cloud rather than a
// contour (see LiveViewer.setHotspotVolume). Its own transform so it can coexist with a
// live difference map on the same model.
export const HotspotVolume = PluginStateTransform.BuiltIn({
    name: 'pxviewer-hotspot-volume',
    display: { name: 'pxviewer Hotspot Volume', description: 'A validation-severity grid drawn as a cloud.' },
    from: SO.Root,
    to: SO.Volume.Data,
    params: {
        nx: PD.Numeric(0), ny: PD.Numeric(0), nz: PD.Numeric(0),
        values: PD.Value<Float32Array>(new Float32Array(0), { isHidden: true }),
        origin: PD.Value<Vec3>(Vec3(), { isHidden: true }),
        stepX: PD.Value<Vec3>(Vec3(), { isHidden: true }),
        stepY: PD.Value<Vec3>(Vec3(), { isHidden: true }),
        stepZ: PD.Value<Vec3>(Vec3(), { isHidden: true }),
    },
})({
    apply({ params }) {
        return Task.create('pxviewer Hotspot Volume', async () => {
            const p = params as any;
            const vol = buildDiffVolume(p.nx, p.ny, p.nz, p.values, p.origin, p.stepX, p.stepY, p.stepZ);
            return new SO.Volume.Data(vol, { label: 'Validation hotspots' });
        });
    },
});
type HotspotVolume = typeof HotspotVolume;

// -- local-resolution surface --------------------------------------------
// The primary map's isosurface, colored not by its own density but by a second,
// co-registered grid (a local-resolution map). The surface is extracted with Mol*'s
// marching cubes on grid A; each vertex is sampled in grid B and colored through a
// [lo, hi] ramp (see LiveViewer.setLocalresSurface / pxviewer.volume_io.encode_localres).
// The heavy work (marching cubes + per-vertex sampling) is done up front in the viewer and
// the finished Shape handed to this transform, which only surfaces it into the state tree.

// One decoded affine grid of the localres payload (see setLocalresSurface). Retained on
// the viewer after the first build so a level change re-runs marching cubes locally
// instead of round-tripping ~128 MB of unchanged grid data through the server.
export type LocalresGrid = {
    nx: number; ny: number; nz: number;
    origin: Vec3; stepX: Vec3; stepY: Vec3; stepZ: Vec3; values: Float32Array;
};

/** The [lo, hi] color ramp sampled into a 256-entry LUT (see buildLocalresShape). */
function localresLut(lo: number, hi: number, palette?: Color[]): Color[] {
    const scale = ColorScale.create({ domain: [lo, hi], listOrName: palette ?? LOCALRES_PALETTE });
    const lut: Color[] = [];
    for (let i = 0; i < 256; i++) lut.push(scale.color(lo + ((i + 0.5) / 256) * (hi - lo)));
    return lut;
}

/** A factor-per-axis decimated copy (nearest sample): 1/factor^3 of the voxels. */
export function decimateGrid(g: LocalresGrid, factor = 2): LocalresGrid {
    const f = Math.max(1, Math.round(factor));
    if (f === 1) return g;
    const nx = Math.max(2, Math.ceil(g.nx / f)), ny = Math.max(2, Math.ceil(g.ny / f)), nz = Math.max(2, Math.ceil(g.nz / f));
    const values = new Float32Array(nx * ny * nz);
    for (let i = 0; i < nx; i++) {
        const si = Math.min(f * i, g.nx - 1);
        for (let j = 0; j < ny; j++) {
            const sj = Math.min(f * j, g.ny - 1);
            const src = (si * g.ny + sj) * g.nz;
            const dst = (i * ny + j) * nz;
            for (let k = 0; k < nz; k++) {
                values[dst + k] = g.values[src + Math.min(f * k, g.nz - 1)];
            }
        }
    }
    const sf = (v: Vec3) => Vec3.scale(Vec3(), v, f);
    return { nx, ny, nz, origin: Vec3.clone(g.origin), stepX: sf(g.stepX), stepY: sf(g.stepY), stepZ: sf(g.stepZ), values };
}

/**
 * The sub-grid enclosing every voxel >= `level`, padded so marching cubes closes the
 * surface inside it. Contouring only this box is what makes a level change cheap at the
 * levels people actually look at: the surface occupies a fraction of a cryo-EM box, and
 * marching-cubes cost scales with voxels visited, not with surface produced. The scan is
 * one pass over the values — small next to the contouring it avoids. A level above the
 * map's maximum returns a tiny all-below-level grid, which contours to an empty mesh.
 */
export function cropGrid(g: LocalresGrid, level: number, margin = 2): LocalresGrid {
    let i0 = g.nx, i1 = -1, j0 = g.ny, j1 = -1, k0 = g.nz, k1 = -1;
    for (let i = 0; i < g.nx; i++) {
        for (let j = 0; j < g.ny; j++) {
            const row = (i * g.ny + j) * g.nz;
            for (let k = 0; k < g.nz; k++) {
                if (g.values[row + k] >= level) {
                    if (i < i0) i0 = i; if (i > i1) i1 = i;
                    if (j < j0) j0 = j; if (j > j1) j1 = j;
                    if (k < k0) k0 = k; if (k > k1) k1 = k;
                }
            }
        }
    }
    if (i1 < 0) { i0 = 0; i1 = 1; j0 = 0; j1 = 1; k0 = 0; k1 = 1; }  // nothing above level
    i0 = Math.max(0, i0 - margin); i1 = Math.min(g.nx - 1, i1 + margin);
    j0 = Math.max(0, j0 - margin); j1 = Math.min(g.ny - 1, j1 + margin);
    k0 = Math.max(0, k0 - margin); k1 = Math.min(g.nz - 1, k1 + margin);
    const nx = i1 - i0 + 1, ny = j1 - j0 + 1, nz = k1 - k0 + 1;
    if (nx === g.nx && ny === g.ny && nz === g.nz) return g;  // nothing to gain, skip the copy
    const values = new Float32Array(nx * ny * nz);
    for (let i = 0; i < nx; i++) {
        for (let j = 0; j < ny; j++) {
            const src = ((i + i0) * g.ny + (j + j0)) * g.nz + k0;
            values.set(g.values.subarray(src, src + nz), (i * ny + j) * nz);
        }
    }
    const origin = Vec3.clone(g.origin);
    Vec3.scaleAndAdd(origin, origin, g.stepX, i0);
    Vec3.scaleAndAdd(origin, origin, g.stepY, j0);
    Vec3.scaleAndAdd(origin, origin, g.stepZ, k0);
    return { nx, ny, nz, origin, stepX: g.stepX, stepY: g.stepY, stepZ: g.stepZ, values };
}

// Blue (lowest value on the scale) through to red (highest) — the resolution-map reading,
// where a low value (good local resolution) is cool and a high value is hot.
const LOCALRES_PALETTE: Color[] = [
    Color(0x2166ac), Color(0x67a9cf), Color(0xd1e5f0),
    Color(0xfddbc7), Color(0xef8a62), Color(0xb2182b),
];

/** Trilinear sample of a C-order grid (`data[(i*ny + j)*nz + k]`) at a fractional index. */
function sampleGridTrilinear(
    data: Float32Array, nx: number, ny: number, nz: number, x: number, y: number, z: number,
): number {
    // Clamp to the grid: a surface vertex can fall a hair outside grid B's extent, and the
    // edge value is the honest answer there (better than wrapping or a zero seam).
    x = x < 0 ? 0 : x > nx - 1 ? nx - 1 : x;
    y = y < 0 ? 0 : y > ny - 1 ? ny - 1 : y;
    z = z < 0 ? 0 : z > nz - 1 ? nz - 1 : z;
    const x0 = Math.floor(x), y0 = Math.floor(y), z0 = Math.floor(z);
    const x1 = Math.min(x0 + 1, nx - 1), y1 = Math.min(y0 + 1, ny - 1), z1 = Math.min(z0 + 1, nz - 1);
    const fx = x - x0, fy = y - y0, fz = z - z0;
    const at = (i: number, j: number, k: number) => data[(i * ny + j) * nz + k];
    const c00 = at(x0, y0, z0) * (1 - fx) + at(x1, y0, z0) * fx;
    const c10 = at(x0, y1, z0) * (1 - fx) + at(x1, y1, z0) * fx;
    const c01 = at(x0, y0, z1) * (1 - fx) + at(x1, y0, z1) * fx;
    const c11 = at(x0, y1, z1) * (1 - fx) + at(x1, y1, z1) * fx;
    const c0 = c00 * (1 - fy) + c10 * fy;
    const c1 = c01 * (1 - fy) + c11 * fy;
    return c0 * (1 - fz) + c1 * fz;
}

const LocalresSurface = PluginStateTransform.BuiltIn({
    name: 'pxviewer-localres-surface',
    display: { name: 'pxviewer Local-resolution Surface', description: 'The primary map surface, colored by a second map.' },
    from: SO.Root,
    to: SO.Shape.Provider,
    params: {
        shape: PD.Value<Shape<Mesh>>(undefined as any, { isHidden: true }),
    },
})({
    apply({ params }) {
        const shape = (params as any).shape as Shape<Mesh>;
        return new SO.Shape.Provider({
            label: 'Local-resolution Surface',
            data: shape,
            params: PD.withDefaults(Mesh.Params, {}),
            getShape: (_ctx, data) => data,
            geometryUtils: Mesh.Utils,
        }, { label: 'Local-resolution Surface' });
    },
});
type LocalresSurface = typeof LocalresSurface;

// -- probe2 contact-dot surface ------------------------------------------
//
// A probe2 "dotkin": a point cloud of contact dots plus line "spikes" for the
// overlaps, both at raw model coordinates and colored MolProbity-style. Two
// custom state transforms turn the parsed arrays into Mol* Shapes (Points and
// Lines), each rendered by ShapeRepresentation3D.

/** Points shape from dot positions (`xyz` interleaved) + per-dot packed rgb. */
function buildDotPoints(xyz: Float32Array, rgb: Uint32Array): Shape<Points> {
    const n = rgb.length;
    const builder = PointsBuilder.create(n, 1);
    for (let i = 0; i < n; i++) builder.add(xyz[i * 3], xyz[i * 3 + 1], xyz[i * 3 + 2], i);
    return Shape.create(
        'probe-dots', {}, builder.getPoints(),
        (g) => Color(rgb[g]), () => 1, () => 'probe dot',
    );
}

/** Lines shape from spike segments (`start`/`end` interleaved) + per-spike rgb. */
function buildDotLines(starts: Float32Array, ends: Float32Array, rgb: Uint32Array): Shape<Lines> {
    const n = rgb.length;
    const builder = LinesBuilder.create(n, 1);
    for (let i = 0; i < n; i++) {
        builder.add(starts[i * 3], starts[i * 3 + 1], starts[i * 3 + 2],
                    ends[i * 3], ends[i * 3 + 1], ends[i * 3 + 2], i);
    }
    return Shape.create(
        'probe-spikes', {}, builder.getLines(),
        (g) => Color(rgb[g]), () => 1, () => 'clash spike',
    );
}

const ProbeDotsPoints = PluginStateTransform.BuiltIn({
    name: 'pxviewer-probe-points',
    display: { name: 'Probe Dots' },
    from: SO.Root,
    to: SO.Shape.Provider,
    params: {
        xyz: PD.Value<Float32Array>(new Float32Array(0), { isHidden: true }),
        rgb: PD.Value<Uint32Array>(new Uint32Array(0), { isHidden: true }),
        sizeFactor: PD.Value<number>(2.5, { isHidden: true }),
    },
})({
    apply({ params }) {
        const p = params as { xyz: Float32Array; rgb: Uint32Array; sizeFactor: number };
        return new SO.Shape.Provider({
            label: 'Probe Dots',
            // Small round dots at a physical (world-scaled) size, not the default
            // 3-unit fixed squares.
            data: p,
            params: PD.withDefaults(Points.Params, {
                pointStyle: 'circle',
                // Constant small screen-space dots (classic probe/kinemage look).
                // Attenuation would scale gl_PointSize by (viewportH/2)/-z * 5, which
                // makes each dot explode to ~200px as you zoom in — the opposite of
                // what a dense contact surface wants. Validation markers pass a larger
                // sizeFactor so a sparse handful stays prominent.
                pointSizeAttenuation: false,
                sizeFactor: p.sizeFactor,
            }),
            getShape: (_ctx, data) => buildDotPoints(data.xyz, data.rgb),
            geometryUtils: Points.Utils,
        }, { label: 'Probe Dots' });
    },
});
type ProbeDotsPoints = typeof ProbeDotsPoints;

const ProbeDotsLines = PluginStateTransform.BuiltIn({
    name: 'pxviewer-probe-lines',
    display: { name: 'Probe Spikes' },
    from: SO.Root,
    to: SO.Shape.Provider,
    params: {
        starts: PD.Value<Float32Array>(new Float32Array(0), { isHidden: true }),
        ends: PD.Value<Float32Array>(new Float32Array(0), { isHidden: true }),
        rgb: PD.Value<Uint32Array>(new Uint32Array(0), { isHidden: true }),
    },
})({
    apply({ params }) {
        const p = params as { starts: Float32Array; ends: Float32Array; rgb: Uint32Array };
        return new SO.Shape.Provider({
            label: 'Probe Spikes',
            data: p,
            params: PD.withDefaults(Lines.Params, {}),
            getShape: (_ctx, data) => buildDotLines(data.starts, data.ends, data.rgb),
            geometryUtils: Lines.Utils,
        }, { label: 'Probe Spikes' });
    },
});
type ProbeDotsLines = typeof ProbeDotsLines;

// ---- MolProbity validation markup (parsed kinemage primitives) -------------
// A validator's markup is a list of primitives (see pxviewer/kinemage.py): each is
// {kind: vectors|dots|balls|triangles, color:[r,g,b], + geometry}. We render them all
// into one Mesh — spheres for balls/dots, cylinders for vectors, filled triangles —
// colored per primitive via its group id.

// Kinemage line widths are screen-space pixels; we draw vectors as world-space
// cylinders, so map width -> radius. MolProbity's markup lists are mostly width=4, and
// that must exceed a ball-and-stick bond's radius or the rotamer markup — which runs
// along the side-chain bonds — renders inside them. So width 4 -> 0.22 A, and a
// width=1 hairline (CaBLAM's wheel outlines) -> a proportionally thin 0.055 A.
const MARKUP_RADIUS_PER_WIDTH = 0.055;
// Lists that set no width (e.g. MolProbity's rotamer outliers) are drawn prominently
// rather than at kinemage's thin default, which would hide them inside the bonds.
const MARKUP_DEFAULT_WIDTH = 4;
// Hairlines (CaBLAM's wheel outlines) are drawn as real screen-space Lines instead of
// mesh cylinders: kinemage widths *are* screen-space, and a wheel's outline traces its
// rim rather than the model, so it needs no depth-beating bulk. Thousands of thin
// cylinders cost thousands of tessellated tubes; as Lines they are nearly free.
// Wider markup stays a cylinder — it runs along the side-chain bonds, and only a
// cylinder fat enough to envelope a bond escapes being occluded inside it.
const MARKUP_MAX_LINE_WIDTH = 2;

function isHairline(prim: MarkupPrimitive): boolean {
    return prim.kind === 'vectors' && (prim.width ?? MARKUP_DEFAULT_WIDTH) <= MARKUP_MAX_LINE_WIDTH;
}

interface MarkupPrimitive {
    kind: string;
    width?: number | null;
    alpha?: number | null;     // list-level kinemage opacity (e.g. CaBLAM's wheels)
    off?: boolean;             // a kinemage list hidden by default — never drawn
    color: [number, number, number];
    segments?: number[][][];   // vectors: [[a,b], ...]
    points?: number[][];       // dots
    balls?: [number[], number][];  // [[center, radius], ...]
    triangles?: number[][][];  // [[a,b,c], ...]
}

function buildMarkupMesh(primitives: MarkupPrimitive[]): Shape<Mesh> {
    const state = MeshBuilder.createState(512, 256);
    const colors: Color[] = [];
    primitives.forEach((prim, i) => {
        state.currentGroup = i;
        colors[i] = Color.fromRgb(prim.color[0], prim.color[1], prim.color[2]);
        if (prim.kind === 'balls' && prim.balls) {
            // Cbeta's ball radius is the deviation itself (~0.3 A) — at that size
            // the marker is a sub-pixel speck at whole-molecule zoom, which is not
            // a marker. Floor it clearly above atom radius; a bad deviation still
            // out-sizes a mild one.
            for (const [c, r] of prim.balls) {
                addSphere(state, Vec3.create(c[0], c[1], c[2]), Math.max(r, 0.45), 2);
            }
        } else if (prim.kind === 'dots' && prim.points) {
            for (const p of prim.points) addSphere(state, Vec3.create(p[0], p[1], p[2]), 0.1, 0);
        } else if (prim.kind === 'vectors' && prim.segments && !isHairline(prim)) {
            const r = (prim.width ?? MARKUP_DEFAULT_WIDTH) * MARKUP_RADIUS_PER_WIDTH;
            for (const [a, b] of prim.segments) {
                addSimpleCylinder(state, Vec3.create(a[0], a[1], a[2]), Vec3.create(b[0], b[1], b[2]),
                    { radiusTop: r, radiusBottom: r, topCap: true, bottomCap: true });
            }
        } else if (prim.kind === 'triangles' && prim.triangles) {
            for (const [a, b, c] of prim.triangles) {
                const va = Vec3.create(a[0], a[1], a[2]);
                const vb = Vec3.create(b[0], b[1], b[2]);
                const vc = Vec3.create(c[0], c[1], c[2]);
                MeshBuilder.addTriangle(state, va, vb, vc);
                MeshBuilder.addTriangle(state, va, vc, vb);  // back face — double-sided
            }
        }
    });
    return Shape.create(
        'validation-markup', {}, MeshBuilder.getMesh(state),
        (g) => colors[g] ?? Color(0xffffff), () => 1, () => 'validation markup',
    );
}

/** Lines shape for the hairline vectors, each segment sized by its kinemage width. */
function buildMarkupLines(primitives: MarkupPrimitive[]): Shape<Lines> {
    const starts: number[][] = [], ends: number[][] = [];
    const colors: Color[] = [], widths: number[] = [];
    for (const prim of primitives) {
        if (!isHairline(prim) || !prim.segments) continue;
        const color = Color.fromRgb(prim.color[0], prim.color[1], prim.color[2]);
        const w = prim.width ?? MARKUP_DEFAULT_WIDTH;
        for (const [a, b] of prim.segments) {
            starts.push(a); ends.push(b); colors.push(color); widths.push(w);
        }
    }
    const builder = LinesBuilder.create(starts.length, 1);
    for (let i = 0; i < starts.length; i++) {
        builder.add(starts[i][0], starts[i][1], starts[i][2], ends[i][0], ends[i][1], ends[i][2], i);
    }
    return Shape.create(
        'validation-markup-lines', {}, builder.getLines(),
        (g) => colors[g] ?? Color(0xffffff), (g) => widths[g] ?? 1, () => 'validation markup',
    );
}

const MarkupLines = PluginStateTransform.BuiltIn({
    name: 'pxviewer-markup-lines',
    display: { name: 'Validation Markup Lines' },
    from: SO.Root,
    to: SO.Shape.Provider,
    params: {
        primitives: PD.Value<MarkupPrimitive[]>([], { isHidden: true }),
        alpha: PD.Numeric(1, { min: 0, max: 1 }, { isHidden: true }),
    },
})({
    apply({ params }) {
        const p = params as { primitives: MarkupPrimitive[]; alpha: number };
        return new SO.Shape.Provider({
            label: 'Validation Markup Lines',
            data: p,
            // Constant screen-space width, so the kinemage width reads as pixels.
            params: PD.withDefaults(Lines.Params, {
                lineSizeAttenuation: false, sizeFactor: 1, alpha: p.alpha,
            }),
            getShape: (_ctx, data) => buildMarkupLines(data.primitives),
            geometryUtils: Lines.Utils,
        }, { label: 'Validation Markup Lines' });
    },
});
type MarkupLines = typeof MarkupLines;

const MarkupMesh = PluginStateTransform.BuiltIn({
    name: 'pxviewer-markup',
    display: { name: 'Validation Markup' },
    from: SO.Root,
    to: SO.Shape.Provider,
    params: {
        primitives: PD.Value<MarkupPrimitive[]>([], { isHidden: true }),
        alpha: PD.Numeric(1, { min: 0, max: 1 }, { isHidden: true }),
    },
})({
    apply({ params }) {
        const p = params as { primitives: MarkupPrimitive[]; alpha: number };
        return new SO.Shape.Provider({
            label: 'Validation Markup',
            data: p,
            params: PD.withDefaults(Mesh.Params, { alpha: p.alpha }),
            getShape: (_ctx, data) => buildMarkupMesh(data.primitives),
            geometryUtils: Mesh.Utils,
        }, { label: 'Validation Markup' });
    },
});
type MarkupMesh = typeof MarkupMesh;

/** Split an interleaved [x0,y0,z0,x1,...] frame into existing per-axis arrays. */
function deinterleaveInto(
    flat: ArrayLike<number>, n: number,
    x: Float32Array, y: Float32Array, z: Float32Array,
) {
    for (let i = 0; i < n; i++) {
        x[i] = flat[i * 3];
        y[i] = flat[i * 3 + 1];
        z[i] = flat[i * 3 + 2];
    }
}

// -- color by per-atom attribute ----------------------------------------
//
// A custom color theme driven by a Python-supplied per-atom scalar array
// (indexed by i_seq == model element index == wire index). Values are mapped
// through a Mol* ColorScale; non-finite values take the missing color. This one
// theme handles b-factor, occupancy and any arbitrary attribute uniformly.

const ATTRIBUTE_MISSING_COLOR = Color(0x808080);

const AttributeColorThemeParams = {
    values: PD.Value<ArrayLike<number>>([], { isHidden: true }),
    domain: PD.Interval([0, 1]),
    palette: PD.Value<any>('turbo', { isHidden: true }),
    missing: PD.Color(ATTRIBUTE_MISSING_COLOR),
};

function attributeColorTheme(_ctx: any, props: any) {
    const scale = ColorScale.create({ domain: props.domain, listOrName: props.palette });
    const values = props.values as ArrayLike<number>;
    const missing = props.missing;
    const pick = (i: number) => {
        const v = values[i];
        return v == null || Number.isNaN(v) ? missing : scale.color(v);
    };
    function color(location: any) {
        if (StructureElement.Location.is(location)) return pick(location.element as unknown as number);
        if (Bond.isLocation(location)) return pick(location.aUnit.elements[location.aIndex] as unknown as number);
        return missing;
    }
    return {
        factory: attributeColorTheme,
        granularity: 'group' as const,
        preferSmoothing: true,
        color,
        props,
        description: 'Color by a pxviewer per-atom attribute.',
        legend: scale.legend,
    };
}

const AttributeColorThemeProvider: any = {
    name: 'pxviewer-attribute',
    label: 'pxviewer Attribute',
    category: ColorThemeCategory.Misc,
    factory: attributeColorTheme,
    getParams: () => AttributeColorThemeParams,
    defaultValues: PD.getDefaultValues(AttributeColorThemeParams),
    isApplicable: () => true,
};

const attributeThemeRegistered = new WeakSet<PluginContext>();

/** Register the pxviewer per-atom-attribute color theme on a plugin (once). */
export function registerAttributeColorTheme(plugin: PluginContext) {
    if (attributeThemeRegistered.has(plugin)) return;
    plugin.representation.structure.themes.colorThemeRegistry.add(AttributeColorThemeProvider);
    attributeThemeRegistered.add(plugin);
}

/** Resolve a wire palette (a Mol* color-list name, or explicit colors) for the scale. */
function resolvePalette(palette: any): any {
    if (Array.isArray(palette)) return palette.map((c) => decodeColor(c));
    return palette; // a ColorListName string
}

/**
 * Builds the Mol* state tree once from a topology BinaryCIF and exposes an
 * `update()` that swaps coordinates in place. Also forwards pick events.
 */
/**
 * The nodes that hide and show with a model: overlays that belong to it. Deliberately
 * not `localresSurface` -- that is a loaded map's own drawing (its colored
 * representation), with its own checkbox. Listing it here once hid the map with the
 * model and, worse, re-showed a map the user had hidden.
 */
export function modelOverlayRoots(viewer: any): (StateObjectSelector | undefined)[] {
    const roots: (StateObjectSelector | undefined)[] = [
        viewer.interactionsNode, viewer.clashesNode, viewer.nonbondedNode, viewer.mapVolume,
        viewer.hotspotVolume, viewer.hotspotRepr,
        ...viewer.primitives.values(),
    ];
    for (const nodes of viewer.probeChannels.values()) roots.push(...nodes);
    for (const nodes of viewer.markupChannels.values()) roots.push(...nodes);
    return roots;
}

export class LiveViewer {
    private liveTraj!: StateObjectSelector<SO.Molecule.Trajectory, LiveTrajectory>;
    private structure!: StateObjectSelector<SO.Molecule.Structure>;
    private version = 0;
    private _w2e: Int32Array | null = null;
    private _e2w: Int32Array | null = null;
    private nAtoms = 0;
    // The conformation as it currently stands, held so a frame can arrive as a delta:
    // a drag moves a fixed ~130-atom zone, and patching these is O(zone) where rebuilding
    // them from a whole streamed conformation is O(model). See `updateDelta`.
    private cx!: Float32Array;
    private cy!: Float32Array;
    private cz!: Float32Array;
    private frameDirty = false;   // the held conformation is newer than the committed one
    private committing = false;
    private highlightIndices: number[] = [];
    private highlightLoci: StructureElement.Loci | undefined;
    private primitives = new Map<string, StateObjectSelector>();
    private reprNodes: StateObjectSelector[] = [];
    private cartoonReprNodes: StateObjectSelector[] = [];
    private focusRibbonMaskNodes: StateObjectSelector[] = [];
    private focusRibbonMaskEnabled = false;
    /** Set by the connection to its shared apply chain, so subscription-driven work
     *  (the focus-mask refresh, camera slab re-aims) cannot interleave with a
     *  representation rebuild running on that chain. Work already ON the chain must
     *  call methods directly rather than going through this — see serializeApply. */
    serialize: (work: () => Promise<void> | void) => Promise<void> =
        (work) => Promise.resolve().then(work);
    private focusSub: { unsubscribe(): void } | null = null;
    private slab: Slab = { ...SLAB_OPEN };
    private slabVersion = 0;
    private interactionsNode: StateObjectSelector | undefined;
    private clashesNode: StateObjectSelector | undefined;
    private nonbondedNode: StateObjectSelector | undefined;
    private probeChannels: Map<number, StateObjectSelector[]> = new Map();
    private markupChannels: Map<number, StateObjectSelector[]> = new Map();
    private mapVolume: StateObjectSelector | undefined;  // the live difference-map density window
    private mapVersion = 0;
    private hotspotVolume: StateObjectSelector | undefined;  // the validation-severity cloud
    private hotspotRepr: StateObjectSelector | undefined;    // its direct-volume representation
    private localresSurface: StateObjectSelector | undefined;  // the primary map surface colored by a second grid
    private localresGrids: {
        A: LocalresGrid; B: LocalresGrid; lo: number; hi: number;
        levels: Map<number, LocalresGrid>;  // factor -> decimated copy of A, built lazily
        lut: Color[];           // the [lo,hi] ramp sampled once, replacing a scale call per vertex
    } | undefined;
    private localresIsoPending: number | undefined;  // latest requested level while a rebuild runs
    private localresIsoBusy = false;
    // The user-chosen display resolution: the surface is contoured from A decimated by
    // this factor, during drags AND at rest, with no exceptions -- an automatic drag
    // preview at any other resolution is a surface that changes detail on its own,
    // which is the exact behavior the explicit setting exists to remove. Full means
    // full: if dragging at it is slow, the remedy is the dropdown. Authoritative state
    // lives in Python; this is applied from its messages and defaulted the same.
    private localresFactor = 4;
    private localresLevel: number | undefined;       // last built level, for factor changes
    private localresPalette: Color[] | undefined;    // payload-supplied ramp (CC field); undefined = resolution ramp
    private localresVisible = true;                  // the one checkbox: hide/show in place
    private hotspotCutFrac = 0.25;   // where the outlier cut falls on the [0,1] value scale
    private hotspotKnee = 0.25;      // opacity onset (user slider); starts at the cut
    // Declared color positions for an imported concern field; undefined = derive from the cut.
    private hotspotAnchors: { yellow: number; orange: number; red: number } | undefined;
    private hotspotColorStops: [number, number][] | undefined;  // explicit [rgb, stop] ramp (CC deficit cloud)
    private hotspotCellDim = 1.0;    // voxel size in A, sizes the empty-space jump
    private hotspotSteps = 8;        // raymarch steps per cell (the quality dial)
    private clickMode = 'off';
    private mouseSelectionSet = new Set<number>();
    private selectByResidue = false;
    private measurePending: number[] = [];
    private pickHandler?: (info: AtomInfo | null, shift: boolean) => void;
    /** Set by the connection to report a click-built selection back to Python. */
    onSelectionChange?: (indices: number[]) => void;
    /** Set by the connection to report a click-built measurement back to Python. */
    onMeasure?: (kind: string, atoms: number[]) => void;

    private constructor(private plugin: PluginContext) {}

    static async create(
        plugin: PluginContext,
        topologyBcif: Uint8Array,
        onPick?: (info: AtomInfo | null, shift: boolean) => void,
    ): Promise<LiveViewer> {
        const viewer = new LiveViewer(plugin);
        await viewer.build(topologyBcif);
        viewer.subscribeFocus();
        viewer.subscribeClick(onPick);
        return viewer;
    }

    private async build(topologyBcif: Uint8Array) {
        const plugin = this.plugin;
        // Pick at the atom, not the residue. Mol*'s interaction granularity defaults to
        // 'residue' — a click is expanded to the whole residue, so you can't target a single
        // atom, which measurement, restraint edits and marker snapping all need. Force
        // 'element' (atom) granularity so a click resolves to exactly the atom under it.
        plugin.managers.interactivity.setProps({ granularity: 'element' });
        // Mol*'s HighlightLoci plugin behavior also binds shift+hover to "extend the
        // highlight from the current selection to the hovered element along the polymer"
        // — an unexplained red span sweeping the chain that reads as a bug, and our
        // shift-click adds/removes the clicked unit rather than extending along anything.
        // Take the binding away; the plain (unmodified) hover highlight stays.
        await plugin.state.updateBehavior(HighlightLoci, (old: any) => ({
            ...old,
            bindings: { ...old.bindings, hoverHighlightOnlyExtend: Binding.Empty },
        }));
        // Copy into a fresh ArrayBuffer-backed view (rawData wants Uint8Array<ArrayBuffer>).
        const bytes = new Uint8Array(topologyBcif);
        const data = await plugin.builders.data.rawData({ data: bytes, label: 'pxviewer-topology' });
        const topologyTraj = await plugin.builders.structure.parseTrajectory(data, 'mmcif');
        const topologyModel = await plugin.builders.structure.createModel(topologyTraj);

        const model = topologyModel.obj!.data as Model;
        this.nAtoms = model.atomicHierarchy.atoms._rowCount;

        // Mol* re-sorts the atom_site table on parse (sortAtomSite buckets by
        // entity/asym/seq), so element index !== wire index whenever the file
        // isn't already in that order. _atom_site.id is our own sequential
        // 1..n column, so it is the permutation: element -> wire.
        {
            const conf0 = model.atomicConformation as any;
            const { w2e, e2w, moved } = buildWireIndexMap(conf0.atomId, this.nAtoms);
            this._w2e = w2e; this._e2w = e2w;
            if (moved) console.log(`[pxviewer] index map: ${moved}/${this.nAtoms} atoms reordered at parse`);
        }

        const conf = model.atomicConformation;

        // Seed the live trajectory with the topology's own coordinates so there is
        // something on screen before the first streamed frame arrives. These are also the
        // conformation deltas are patched into, so the first delta has a base to apply to.
        // conf.x/y/z are ELEMENT-ordered (Mol* sorted the atom_site) but our buffers
        // are WIRE-ordered — the trajectory frame is passed with xyzOrdering.isIdentity,
        // under which Mol* applies atomSourceIndex itself. Seeding element-ordered data
        // into a wire-ordered slot double-permuted every re-sorted atom onto another
        // atom's coordinates (het atoms drawn on waters; restraint bonds spanning the
        // molecule). Pull each wire slot's coords through w2e to restore order.
        this.cx = permuteScalars(conf.x, this._w2e);
        this.cy = permuteScalars(conf.y, this._w2e);
        this.cz = permuteScalars(conf.z, this._w2e);
        this.tx = Float32Array.from(this.cx);
        this.ty = Float32Array.from(this.cy);
        this.tz = Float32Array.from(this.cz);
        const build = plugin.state.data.build().to(topologyModel).apply(LiveTrajectory, {
            version: this.version,
            x: this.cx.slice(),
            y: this.cy.slice(),
            z: this.cz.slice(),
        });
        this.liveTraj = build.selector;
        await build.commit();

        const liveModel = await plugin.builders.structure.createModel(this.liveTraj);
        const structure = await plugin.state.data.build()
            .to(liveModel).apply(LiveStructure, {}).commit();
        this.structure = structure;

        // wire index <-> mol* element index (see build): identity unless the
        // parser reordered atoms (altloc-containing files).
        await this.setRepresentations([]); // the default (ball-and-stick / element-symbol)

        // Frame the structure once, then stop the camera following the scene.
        //
        // Mol* ships `camera.manualReset: false`, meaning the camera re-fits itself to the
        // scene's bounding sphere whenever that changes. For a viewer showing a fixed
        // structure that is helpful. Here every streamed frame rebuilds the scene, so the
        // camera chases the atoms: grab one after focusing on a residue and the view jumps
        // back out to the whole structure — the focus you just set, undone by the drag you
        // just started. Measured on 1TEC, the first drag frame moved the camera radius
        // 34.99 -> 37.96 and shifted its target.
        //
        // Coordinates moving is never a reason to move the camera. So let the automatic fit
        // do its job once — framing a newly loaded structure is the one time it is wanted —
        // and then take it off the leash. From then on the camera moves only when something
        // asks it to: reset-view, focus, orient, or the user's own mouse, all of which set
        // the camera directly and are unaffected by this.
        lockCameraOnceFramed(plugin);
    }

    /**
     * Declaratively set the representations from Python specs. Tears down the
     * current ones and rebuilds; an empty list restores the default. Each spec:
     * { id, type, color?, colorValue?, on?: <index-set>, opacity?, params? }.
     * Representations hang off the live structure, so they coordinate-update per frame.
     */
    async setRepresentations(specs: any[]) {
        const decoded = decodeRepresentationSpecs(specs, this.nAtoms);
        if (!decoded) return;
        const selections = new Map<any, number[]>();
        for (const spec of decoded) {
            if (spec.on !== undefined) {
                const rawIndices = decodeIndexSet(spec.on, this.nAtoms - 1);
                if (rawIndices === undefined) return;
                const indices = this._mapIndices(rawIndices);
                if (indices.length) selections.set(spec, indices);
            }
        }
        if (this.reprNodes.length) {
            const b = this.plugin.state.data.build();
            for (const node of this.reprNodes) if (node.ref) b.delete(node.ref);
            await b.commit();
            this.reprNodes = [];
            this.cartoonReprNodes = [];
            this.focusRibbonMaskNodes = [];
        }
        const list = decoded.length
            ? decoded
            : [{ type: 'ball-and-stick', color: 'element-symbol' }];
        // Cartoon/ribbon geometry represents residues, not individual atoms. Although Mol*
        // is kept at element granularity for measurements and atomistic representations,
        // selection clicks in a ribbon view must expand back to the residue they represent.
        this.selectByResidue = list.some((spec: any) => spec.type === 'cartoon');
        for (const spec of list) {
            let target: StateObjectSelector = this.structure;
            if (spec.on) {
                const struct = this.currentStructure();
                const indices = selections.get(spec) ?? [];
                if (!struct || indices.length === 0) continue;
                // Polymer-grained representations (cartoon) need whole-residue loci —
                // an atom-level subset leaves the trace iterator with no complete
                // residue to draw and the representation silently makes no geometry.
                let loci = lociFromElementIndices(struct, indices);
                if (POLYMER_REP_TYPES.has(spec.type)) {
                    loci = StructureElement.Loci.extendToWholeResidues(loci);
                }
                const bundle = StructureElement.Bundle.fromLoci(loci);
                const comp = await this.plugin.builders.structure.tryCreateComponentFromExpression(
                    this.structure,
                    StructureElement.Bundle.toExpression(bundle),
                    `rep-comp:${spec.id}`,
                    { label: `rep:${spec.id}` },
                );
                if (!comp) continue;
                target = comp;
                this.reprNodes.push(comp);
            }
            const params: any = { type: spec.type };
            if (spec.color === 'attribute' && spec.attribute?.resolved) {
                // Values arrive on the binary attribute channel and are attached as
                // `resolved` (a Float32Array) by the connection before we get here.
                const a = spec.attribute;
                if (a.resolved.length !== this.nAtoms) continue;
                const e2w = this._e2w;
                let values: ArrayLike<number> = a.resolved;
                if (e2w) {
                    const remapped = new Float32Array(this.nAtoms);
                    for (let e = 0; e < this.nAtoms; e++) remapped[e] = a.resolved[e2w[e]];
                    values = remapped;
                }
                params.color = 'pxviewer-attribute';
                params.colorParams = { values, domain: a.domain, palette: resolvePalette(a.palette) };
            } else if (spec.color && spec.color !== 'attribute') {
                params.color = spec.color;
            }
            if (spec.colorValue != null) params.colorParams = { value: decodeColor(spec.colorValue) };
            if (spec.carbonColor != null) {
                // Element theme with a custom carbon color: tint carbons, keep O/N/S standard.
                params.color = 'element-symbol';
                params.colorParams = {
                    ...(params.colorParams || {}),
                    carbonColor: { name: 'uniform', params: { value: decodeColor(spec.carbonColor) } },
                };
            }
            const typeParams: any = spec.params ? { ...spec.params } : {};
            if (spec.opacity != null) typeParams.alpha = spec.opacity;
            // Set the clip as the representation is built: this rebuilds every node, so
            // a slab applied afterwards would be lost on the next representation change.
            if (!slabIsOpen(this.slab)) typeParams.clip = slabClip(this.plugin, this.slab);
            if (Object.keys(typeParams).length) params.typeParams = typeParams;
            const repr = await this.plugin.builders.structure.representation.addRepresentation(target, params);
            this.reprNodes.push(repr);
            if (spec.type === 'cartoon') this.cartoonReprNodes.push(repr);
            // A representation that built no geometry (cartoon on non-polymer
            // content, a subset the type can't cover) should never die silently.
            const renderObjects = (repr as any)?.cell?.obj?.data?.repr?.renderObjects;
            if (renderObjects !== undefined && renderObjects.length === 0) {
                console.warn(`[pxviewer] representation ${spec.id ?? '?'} (${spec.type}) produced no geometry`);
            }
        }
        // Directly: setRepresentations runs on the apply chain (via a control
        // message), and enqueueing from inside the chain would deadlock it.
        await this.refreshFocusRibbonMask();
    }

    /**
     * Match Mol*'s focus presentation: the focused residue is shown as sticks instead
     * of being drawn simultaneously as sticks and ribbon. The focus behavior owns the
     * stick overlay; this transparent layer only masks the same whole residue in our
     * independently managed cartoon representations.
     */
    /** Called from control messages, which already run on the apply chain — so this
     *  refreshes directly (enqueueing would deadlock the chain on itself). */
    setFocusRibbonMask(enabled: boolean) {
        if (typeof enabled !== 'boolean') return Promise.resolve();
        this.focusRibbonMaskEnabled = enabled;
        return this.refreshFocusRibbonMask();
    }

    private subscribeFocus() {
        // Focus changes arrive from Mol* on their own schedule, so the refresh rides
        // the shared apply chain — mid-rebuild, the cartoon refs it masks are dying
        // and being reborn, and an unserialized refresh raced them.
        this.focusSub = this.plugin.managers.structure.focus.behaviors.current.subscribe(() => {
            void this.serialize(() => this.refreshFocusRibbonMask());
        });
    }

    private async refreshFocusRibbonMask() {
        const state = this.plugin.state.data;

        if (this.focusRibbonMaskNodes.length) {
            const clear = state.build();
            for (const node of this.focusRibbonMaskNodes) if (node.ref) clear.delete(node.ref);
            await clear.commit({ doNotUpdateCurrent: true });
            this.focusRibbonMaskNodes = [];
        }

        const current = this.plugin.managers.structure.focus.current;
        const structure = this.currentStructure();
        if (!this.focusRibbonMaskEnabled || !current || !structure || !this.cartoonReprNodes.length) return;
        if (!Structure.areRootsEquivalent(current.loci.structure, structure)) return;

        const remapped = StructureElement.Loci.remap(current.loci, structure);
        const targetResidues = StructureElement.Loci.extendToWholeResidues(remapped);
        if (StructureElement.Loci.isEmpty(targetResidues)) return;
        // Mirror StructureFocusRepresentation's surroundings query exactly: its
        // ball-and-stick overlay includes every whole residue within 5 Å of the
        // target, so the ribbon mask must cover that same complete set of residues.
        const target = StructureElement.Bundle.toExpression(
            StructureElement.Bundle.fromLoci(targetResidues),
        );
        const surroundings = MS.struct.modifier.includeSurroundings({
            0: target,
            radius: 5,
            'as-whole-residues': true,
        });
        const selection = Script.getStructureSelection(surroundings, structure);
        const residues = StructureSelection.toLociWithSourceUnits(selection);
        const layer = {
            bundle: StructureElement.Bundle.fromLoci(residues),
            value: 1,
        };
        const apply = state.build();
        const selectors: StateObjectSelector[] = [];
        for (const repr of this.cartoonReprNodes) {
            if (!repr.ref) continue;
            const transform = apply.to(repr.ref).apply(
                StateTransforms.Representation.TransparencyStructureRepresentation3DFromBundle,
                { layers: [layer] },
                { tags: 'pxviewer-focus-ribbon-mask' },
            );
            selectors.push(transform.selector);
        }
        if (!selectors.length) return;
        await apply.commit({ doNotUpdateCurrent: true });
        this.focusRibbonMaskNodes = selectors;
    }

    dispose() {
        this.focusSub?.unsubscribe();
        this.focusSub = null;
    }

    /** Clip this model's representations to a front/rear slab. */
    async setSlab(slab: Slab) {
        const decoded = decodeClipSlab(slab);
        if (!decoded) return;
        this.slab = { ...decoded };
        const version = ++this.slabVersion;
        // An open slab lifts every clip a selection ever stood for, including the
        // depth slab orient() parks on the camera's near/far planes -- the
        // per-representation objects below cannot reach it, so the sphere would
        // lift while the view stays depth-clipped around the old selection.
        const camera = this.plugin.canvas3d?.camera;
        if (camera && slabIsOpen(decoded) && camera.state.radiusMax) {
            const radius = Math.max(camera.state.radiusMax, 1.0);
            // Lift only: a radius already deeper than the scene bound is a
            // caller-set depth (a saved view restores radius != radiusMax), not
            // a parked slab to release — shrinking it clobbered restored
            // cameras by the scene bound (figfuzz n05).
            if (camera.state.radius < radius) camera.setState({ radius });
        } else if (camera && typeof decoded.depth === 'number') {
            // A lifted clip is re-applied away from the camera flight that set its
            // depth slab up, so the near/far cut travels with the message instead.
            const radius = Math.max(decoded.depth, 1.0);
            if (radius !== camera.state.radius) camera.setState({ radius });
        }
        await this.reaimSlab(version);
        this.plugin.canvas3d?.requestDraw();
    }

    /** Re-aim the slab down the current view direction (called as the camera moves). */
    async reaimSlab(version = this.slabVersion) {
        if (!this.reprNodes.length) return;
        const slab = { ...this.slab };
        for (const node of this.reprNodes) {
            if (node.ref) await applySlabTo(this.plugin, node.ref, slab);
        }
        // A camera-triggered re-aim can overlap a slider update. If it committed an older
        // slab after the newer one, immediately reapply the current state so stale planes
        // can never survive an open (0, 1) setting.
        if (version !== this.slabVersion) {
            await this.reaimSlab(this.slabVersion);
        }
    }

    hasSlab() {
        return !slabIsOpen(this.slab);
    }

    atomCount() {
        return this.nAtoms;
    }

    /** Swap in a new frame given interleaved [x0,y0,z0,x1,...] coordinates.
     *  cx/tx are WIRE-ordered: the trajectory frame is handed to Mol* with
     *  `xyzOrdering.isIdentity`, under which Mol* applies the atomSourceIndex
     *  permutation itself (Coordinates.getAtomicConformation). Any caller that
     *  indexes these arrays by element index must go through e2w first. */
    async update(interleaved: ArrayLike<number>) {
        if (interleaved.length !== this.nAtoms * 3 || !finiteArray(interleaved)) return;
        deinterleaveInto(interleaved, this.nAtoms, this.cx, this.cy, this.cz);
        deinterleaveInto(interleaved, this.nAtoms, this.tx, this.ty, this.tz);
        await this.scheduleCommit();
    }

    /**
     * Swap in a frame that names only the atoms which moved: `indices[i]` is at
     * `xyz[3i..3i+2]`. Everything else keeps the conformation already held.
     *
     * This is the drag's shape made explicit. cctbx only ever moves a fixed zone of ~130
     * atoms, whatever the structure's size, so a whole-conformation frame spends O(model)
     * to say O(zone) of news — on the wire, and again unpacking it here. Patching costs
     * the size of the change instead.
     */
    /** Where the stream says atoms ARE; the screen eases toward it (see smoothLoop). */
    private tx!: Float32Array;
    private ty!: Float32Array;
    private tz!: Float32Array;
    private smoothing = false;
    /** Ergonomics over immediacy: the displayed model closes this fraction of its
     *  remaining distance per ~120 ms. Slow, continuous evolution was asked for
     *  explicitly — an uneven stream (minimize steps can take hundreds of ms under
     *  load) otherwise reads as freeze-then-jolt, with tugs that seem to do nothing
     *  and then snap far away. */
    private static readonly SMOOTH_TAU_S = 0.12;
    private static readonly SNAP_A = 0.004;  // close enough to land exactly

    /** A streamed full frame: retarget every atom; the screen glides there. */
    setTargetFull(coords: Float32Array) {
        if (coords.length !== this.nAtoms * 3 || !finiteArray(coords)) return;
        deinterleaveInto(coords, this.nAtoms, this.tx, this.ty, this.tz);
        this.startSmoothing();
    }

    /** A streamed delta: retarget just the atoms it names (wire indices — the
     *  same space tx is held in). */
    setTargetDelta(indices: Uint32Array, xyz: Float32Array) {
        if (!validDelta(indices, xyz, this.nAtoms)) return;
        const n = indices.length;
        for (let i = 0; i < n; i++) {
            const a = indices[i];
            this.tx[a] = xyz[i * 3];
            this.ty[a] = xyz[i * 3 + 1];
            this.tz[a] = xyz[i * 3 + 2];
        }
        this.startSmoothing();
    }

    private startSmoothing() {
        if (this.smoothing) return;
        this.smoothing = true;
        void this.smoothLoop();
    }

    private async smoothLoop() {
        let last = performance.now();
        try {
            while (true) {
                await new Promise((r) => setTimeout(r, 33));  // ~30 Hz, rAF-independent
                const now = performance.now();
                const dt = Math.min(0.25, (now - last) / 1000);
                last = now;
                const alpha = 1 - Math.exp(-dt / LiveViewer.SMOOTH_TAU_S);
                const snap2 = LiveViewer.SNAP_A * LiveViewer.SNAP_A;
                let moving = 0;
                for (let a = 0; a < this.nAtoms; a++) {
                    const dx = this.tx[a] - this.cx[a];
                    const dy = this.ty[a] - this.cy[a];
                    const dz = this.tz[a] - this.cz[a];
                    const d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 === 0) continue;
                    if (d2 <= snap2) {
                        this.cx[a] = this.tx[a]; this.cy[a] = this.ty[a]; this.cz[a] = this.tz[a];
                    } else {
                        this.cx[a] += dx * alpha; this.cy[a] += dy * alpha; this.cz[a] += dz * alpha;
                        moving++;
                    }
                }
                await this.scheduleCommit();  // coalesced; this loop is the only applier
                if (!moving) break;
            }
        } finally {
            this.smoothing = false;
        }
    }

    async updateDelta(indices: Uint32Array, xyz: Float32Array) {
        if (!validDelta(indices, xyz, this.nAtoms)) return;
        const n = indices.length;
        for (let i = 0; i < n; i++) {
            const a = indices[i];
            this.cx[a] = xyz[i * 3];
            this.cy[a] = xyz[i * 3 + 1];
            this.cz[a] = xyz[i * 3 + 2];
            this.tx[a] = this.cx[a]; this.ty[a] = this.cy[a]; this.tz[a] = this.cz[a];
        }
        await this.scheduleCommit();
    }

    /**
     * Pull every pending streamed target into the displayed conformation and
     * commit it, as the smoothing loop would eventually — but now.
     *
     * Streamed frames glide (SMOOTH_TAU_S): a big push takes seconds to settle.
     * A bounds read in that window — reset-view's scene sphere, a focus loci
     * sphere built from the current structure — measures where the atoms are
     * still travelling from, and frames the wrong box (figfuzz b8-diptych:
     * a pushed copy reset-framed where it used to sit, half out of view).
     */
    async snapToTargets() {
        if (!this.tx) return;
        this.cx.set(this.tx); this.cy.set(this.ty); this.cz.set(this.tz);
        await this.scheduleCommit();
    }

    /**
     * Commit the held conformation, coalescing bursts: while one commit is in flight,
     * further frames only mark it dirty, and a single follow-up commit picks up whatever
     * the conformation has become.
     *
     * Note where this sits — *after* the frame has been patched in, never before. Frames
     * cannot simply be dropped on arrival: a delta names only its own zone, so skipping
     * one whose zone differs from the next (a released drag followed by a grab elsewhere)
     * would strand the first zone's atoms at stale positions. Patching every frame and
     * committing only the newest state is both correct and cheap, because patching is
     * O(zone) while committing is what actually costs.
     */
    private async scheduleCommit() {
        this.frameDirty = true;
        if (this.committing) return;
        this.committing = true;
        try {
            while (this.frameDirty) {
                this.frameDirty = false;   // cleared first: anything arriving now re-dirties
                await this.commitFrame();
            }
        } finally {
            this.committing = false;
        }
    }

    /** Push the held conformation into the state tree as the next frame. */
    private async commitFrame() {
        const doneTiming = perfMonitor(this.plugin).beginCommit();
        this.version += 1;
        const version = this.version;
        // Copies, not the held arrays themselves: the transform hands them to the Model
        // without copying, so writing the next frame into them would retroactively move
        // the frame Mol* is still working with. A typed-array copy is a memcpy — far
        // cheaper than the per-element unpacking it replaces.
        const x = this.cx.slice(), y = this.cy.slice(), z = this.cz.slice();
        await this.plugin.state.data
            .build()
            .to(this.liveTraj)
            .update((old: LiveTrajectoryParams) => ({ ...old, version, x, y, z }))
            .commit();
        // A frame rebuilds the structure; cheaply remap the cached highlight loci
        // onto it (O(selected)) instead of rebuilding it from indices.
        this.reapplyHighlight();
        doneTiming();
    }

    private _mapIndices(indices: number[]): number[] {
        return mapWireIndices(indices, this._w2e);
    }

    private _mapIndex(w: number): number {
        return mapWireIndex(w, this._w2e);
    }

    private _unmapIndex(e: number): number {
        return mapWireIndex(e, this._e2w);
    }

    /** Wire (positional) index -> element index, for callers holding wire ids. */
    toElementIndex(wire: number): number { return this._mapIndex(wire); }

    /** Element index -> wire index, for messages that must speak wire space. */
    toWireIndex(element: number): number { return this._unmapIndex(element); }

    /** Show the selection overlay on the given positional atom indices (empty clears). */
    setHighlight(indices: number[]) {
        const decoded = decodeIndexSet({ list: this._mapIndices(indices) }, this.nAtoms - 1);
        if (decoded === undefined) return;
        const structure = this.currentStructure();
        this.highlightIndices = decoded;
        if (!structure || decoded.length === 0) {
            this.clearSelection();
            return;
        }
        this.highlightLoci = lociFromElementIndices(structure, decoded);
        this.applyOwnSelection(this.highlightLoci);
    }

    /**
     * Apply `loci` as *this structure's* contribution to the plugin-global
     * selection, leaving other structures (other models in a multi-model scene)
     * untouched. We remove this structure's whole loci first — that clears only
     * our previous highlight, and since the current selection here is just that
     * small highlight, 'remove' is O(selected), not O(atoms) — then add the new
     * one. Using 'set' instead would wipe every other model's selection too.
     */
    private applyOwnSelection(loci: StructureElement.Loci | undefined) {
        const structure = this.currentStructure();
        if (!structure) return;
        const selection = this.plugin.managers.structure.selection;
        selection.fromLoci('remove', Structure.toStructureElementLoci(structure));
        if (loci) selection.fromLoci('add', loci);
        if (loci) {
            // Selection owns the visual: strip the hover-highlight bit on the
            // selected atoms. The highlight manager only ever holds the loci
            // under the pointer, and a pointer that left the canvas without a
            // final hover event leaves that bit set — a stale pink edge on an
            // atom that is selected now (marker bit 1 takes precedence for the
            // edge color whenever it is set).
            const highlights = this.plugin.managers.interactivity.lociHighlights as any;
            highlights.mark({ loci, repr: undefined }, MarkerAction.RemoveHighlight);
        }
    }

    /**
     * Mark an atom as grabbed, the instant the click lands.
     *
     * The first drag on a model waits on cctbx building its restraints — up to a second or
     * so — before any atom can move. Without this the click looks lost: nothing acknowledges
     * it until the model suddenly starts following the pointer. A highlight costs nothing
     * and is honest about what has happened so far, which is that the grab registered.
     *
     * Uses the highlight channel, not the selection: a selection is the user's, and a drag
     * has no business clearing it.
     */
    markGrabbed(atom: number) {
        const structure = this.currentStructure();
        if (!structure || !Number.isSafeInteger(atom) || atom < 0 || atom >= this.nAtoms) return;
        try {
            this.plugin.managers.interactivity.lociHighlights.highlightOnly({
                loci: lociFromElementIndices(structure, [atom]),
            });
        } catch { /* a highlight is a courtesy; never let it break the drag */ }
    }

    /** Drop the grabbed-atom marker (the drag is over, or real motion has taken over). */
    clearGrabbed() {
        try {
            this.plugin.managers.interactivity.lociHighlights.clearHighlights();
        } catch { /* as above */ }
    }

    /** Zoom the camera to the given positional atom indices.
     *
     *  Bare focus only re-aims the target — Mol*'s focusLoci leaves the eye where
     *  it is, so aimed at a residue from a whole-map distance the subject stays a
     *  dot. `distance` also dollies the eye to that many Angstroms from the
     *  selection; `frame` dollies so the selection's bounding sphere fills the
     *  viewport. Both keep the current orientation — a dolly, not an orbit.
     */
    focusIndices(indices: number[], opts?: { distance?: number; frame?: boolean }) {
        const decoded = decodeIndexSet({ list: this._mapIndices(indices) }, this.nAtoms - 1);
        if (decoded === undefined || !decoded.length) return;
        if (opts !== undefined) {
            if (!opts || typeof opts !== 'object' || Array.isArray(opts)
                    || Object.keys(opts).some((key) => !['distance', 'frame'].includes(key))
                    || (opts.distance !== undefined
                        && (!finiteNumber(opts.distance) || opts.distance <= 0))
                    || (opts.frame !== undefined && typeof opts.frame !== 'boolean')) return;
        }
        const structure = this.currentStructure();
        if (!structure) return;
        const loci = lociFromElementIndices(structure, decoded);
        // focusLoci on an empty loci aims the camera at the origin — indices can
        // resolve to nothing (stale element ids, a structure that re-loaded
        // since), and "nothing to focus" must not move the camera. The scene
        // bounds are the least surprising fallback: show what is there.
        const focusScene = () => {
            const b = this.plugin.canvas3d?.boundingSphere;
            if (b && b.radius > 0) {
                this.plugin.managers.camera.focusSphere(b);
            } else {
                this.plugin.managers.camera.reset();
            }
        };
        // Bound the selection from the live trajectory buffers, not the
        // structure's conformation: cx/cy/cz are the streamed coordinates
        // themselves — the same buffers the pick path reads — and need no
        // index-space mapping through units.
        const boundary = new BoundaryHelper('98');
        const v = Vec3();
        const positions: Vec3[] = [];
        if (this.cx && this.nAtoms) {
            for (let i = 0; i < decoded.length; i++) {
                // decoded is element space; cx is wire-ordered — e2w maps back.
                const a = this._unmapIndex(decoded[i]);
                if (a < 0 || a >= this.nAtoms) continue;
                const p = Vec3.create(this.cx[a], this.cy[a], this.cz[a]);
                boundary.includePosition(p);
                positions.push(p);
            }
        } else {
            for (const e of loci.elements) {
                // e.indices holds positions into e.unit.elements (UnitIndex), so the
                // coordinate index conformation.position takes is unit.elements[i].
                OrderedSet.forEach(e.indices, (i) => {
                    e.unit.conformation.position(e.unit.elements[i], v);
                    boundary.includePosition(v);
                    positions.push(Vec3.clone(v));
                });
            }
        }
        // BoundaryHelper is a two-pass accumulator: includePosition() across the
        // whole set, ONE finishedIncludeStep() to seal the centroid, then the
        // radius pass over the same positions. Calling finishedIncludeStep per
        // position rescales the running centroid each time — the target lands at
        // centroid/n, i.e. near the origin for any sizable selection — and with
        // no radius pass the sphere collapses to r=0. Both were the "blank
        // viewport / camera at origin" bug (focus aimed at ~(0.05,0.05,0.02) for
        // a 660-atom model centered at ~(30,29,15): 30.8/660 = 0.047).
        boundary.finishedIncludeStep();
        for (const p of positions) boundary.radiusPosition(p);
        const sphere = boundary.getSphere();
        const focusOrScene = () => {
            if (positions.length > 0) {
                this.plugin.managers.camera.focusSphere(sphere);
            } else if (loci.elements.length > 0) {
                this.plugin.managers.camera.focusLoci(loci);
            } else {
                focusScene();
            }
        };
        const camera = this.plugin.canvas3d?.camera;
        if (!camera || (opts?.distance === undefined && !opts?.frame)) {
            focusOrScene();
            return;
        }
        const center = sphere.center;
        const state = camera.state;
        const finite3 = (a: ArrayLike<number>) =>
            a.length === 3 && Number.isFinite(a[0]) && Number.isFinite(a[1])
            && Number.isFinite(a[2]);
        // The frame path poisons the camera on any degenerate input: an empty
        // loci bounds the origin, a non-finite radius NaNs the distance, and a
        // camera sitting on its own target has no view axis — normalize() turns
        // that into a NaN position and setState blanks the viewport. Bail to
        // Mol*'s own focus instead of trusting the math.
        //
        // The subtler failure is a *plausible-looking* degenerate sphere: indices
        // can resolve yet read positions from an unpopulated conformation — many
        // atoms collapsing to ~identical coordinates near the origin (observed
        // on a healthy 660-atom selection dollied to target ≈(0.05,0.05,0.02),
        // radius < 1 Å). Atoms cannot stack like that; the sphere is a lie.
        // Likewise a focus sphere far outside the drawn scene bounds. Frame the
        // scene rather than trusting the math.
        const viewAxis = Vec3.sub(Vec3(), state.target, state.position);
        const scene = this.plugin.canvas3d?.boundingSphere;
        const farOutsideScene = !!scene && scene.radius > 0
            && Vec3.distance(center, scene.center) > scene.radius * 4 + 50;
        const collapsed = positions.length > 8 && sphere.radius < 1.0;
        if (positions.length === 0 || farOutsideScene || collapsed) {
            // The loci themselves are suspect — do not hand them to focusLoci.
            console.warn(`[pxviewer] focus: degenerate loci (${decoded.length} idx -> ${loci.elements.length} units, ${positions.length} pos, r=${sphere.radius.toFixed(2)}, c=(${center[0].toFixed(1)},${center[1].toFixed(1)},${center[2].toFixed(1)}), nAtoms=${this.nAtoms}, cx0=${this.cx ? this.cx[0].toFixed(2) : '—'}) — framing scene instead`);
            focusScene();
            return;
        }
        if (!finite3(center) || !Number.isFinite(sphere.radius)
            || !finite3(state.position) || !finite3(state.up)) {
            focusOrScene();
            return;
        }
        let direction: Vec3;
        if (Vec3.magnitude(viewAxis) > 1e-9 && finite3(viewAxis)) {
            direction = Vec3.normalize(Vec3(), viewAxis);
        } else {
            // No live view axis to preserve: aim from the eye at the subject,
            // or screen-forward when the eye itself is meaningless.
            const toCenter = Vec3.sub(Vec3(), center, state.position);
            direction = Vec3.magnitude(toCenter) > 1e-9
                ? Vec3.normalize(Vec3(), toCenter)
                : Vec3.create(0, 0, -1);
        }
        // A single atom is a point — give the frame a floor so 'frame' still flies
        // in *and shows context*: ~1 Å zooms into an empty void, 6 Å keeps the
        // neighboring residues in the picture.
        const r = Math.max(sphere.radius, 6.0);
        let distance = opts?.distance;
        if (distance === undefined || !(distance > 0)) {
            const fov = state.fov;
            const { width, height } = camera.viewport;
            const aspect = width > 0 && height > 0 ? width / height : 1;
            const halfTan = Math.tan(fov / 2) * FOV_CALIBRATION;
            // The same fit as orient(): fill shy of full, plus the subject's own
            // depth so its near face cannot project out of frame.
            const fill = 0.62;
            distance = Math.max(r / (fill * halfTan), r / (fill * halfTan * aspect), 5) + r;
        }
        if (!Number.isFinite(distance) || distance <= 0) {
            this.plugin.managers.camera.focusLoci(loci);
            return;
        }
        // Keep the scene's slab — a focus dolly must not clip what surrounds the
        // subject (the clip=false arm of orient()).
        const slab = Math.max(
            Number.isFinite(state.radiusMax) ? state.radiusMax : 0, r, 1.0);
        const snapshot = camera.getInvariantFocus(center, slab, state.up, direction);
        const position = Vec3();
        Vec3.scale(position, direction, distance);
        Vec3.sub(position, center, position);
        snapshot.position = position;
        this._liftRadiusMax(snapshot);
        camera.setState(snapshot, 250);
    }

    /** Camera transitions clamp state.radius to state.radiusMax — on a page whose
     *  fit never ran (a reloaded viewport still waiting on geometry, a saved-view
     *  restore in flight) radiusMax is its 0.01 bootstrap default and any explicit
     *  radius passed here collapses to a razor-thin depth slab: near ≈ far at the
     *  camera distance, and the canvas draws nothing even though the scene exists.
     *  Lift radiusMax inside the same snapshot, the way the camera-set restore does,
     *  so the slab the caller asked for actually survives setState. */
    private _liftRadiusMax(snapshot: any) {
        snapshot.radiusMax = liftedRadiusMax(
            snapshot.radius,
            snapshot.radiusMax,
            (this.plugin.canvas3d as any).boundingSphere?.radius);
    }

    /**
     * Aim the camera at `target` with an explicit orientation: `up` is screen-up and
     * `direction` is the view axis (eye -> target). Used to frame a residue with its
     * N->C backbone left-to-right and side chain up.
     */
    orient(target: number[], up: number[], direction: number[], radius: number,
           extents?: number[], clip: boolean = true) {
        const camera = this.plugin.canvas3d?.camera;
        if (!camera || typeof clip !== 'boolean') return;
        // A degenerate or non-finite frame must never reach setState: a zero-length
        // axis normalizes to NaN and poisons the camera for every later message.
        if (!finiteVec(target) || !finiteVec(up) || !finiteVec(direction)
            || !finiteNumber(radius) || radius <= 0) return;
        const t = Vec3.create(target[0], target[1], target[2]);
        const u = Vec3.create(up[0], up[1], up[2]);
        const d = Vec3.create(direction[0], direction[1], direction[2]);
        const uN = Vec3.magnitude(u), dN = Vec3.magnitude(d);
        if (uN < 1e-9 || dN < 1e-9) return;
        const cross = Vec3.cross(Vec3(), d, u);
        if (Vec3.magnitude(cross) < 1e-9 * uN * dN) return;
        if (extents !== undefined
            && !(Array.isArray(extents) && extents.length === 3
                && extents.every((e) => Number.isFinite(e) && e >= 0))) return;
        if (extents && extents.length === 3) {
            // Fill the frame with the selection, and clip a slab that just contains it.
            // The camera's near/far planes derive from state.radius (near = distance -
            // radius, far = distance + radius with clipFar), so a bounding-sphere radius
            // conflates two different numbers: how far back the camera must sit, and how
            // deep the visible slab is. With the half-extents split out, distance comes
            // from the on-screen axes against this viewport's own fov and aspect, and
            // radius carries only the depth -- which is what makes the slab hug the
            // selection and cut away what sits in front of and behind it.
            const [rx, ry, rz] = extents;
            const fov = camera.state.fov;
            const { width, height } = camera.viewport;
            const aspect = width > 0 && height > 0 ? width / height : 1;
            // Fraction of the frame the selection spans. Deliberately well shy of
            // full: the frame is centered on the selection's mass, and a residue is
            // asymmetric about it (the backbone reaches further from the COM than the
            // ring fan), so nominal 0.9 and even 0.75 cropped backbone atoms at the
            // bottom -- verified with rendered screenshots either way. 0.62 keeps the
            // whole residue in frame with margin, and a framing that sometimes crops
            // its subject is worse than one that always leaves room.
            const fill = 0.62;
            // See FOV_CALIBRATION for why the nominal fov cannot be trusted as-is.
            const halfTan = Math.tan(fov / 2) * FOV_CALIBRATION;
            // The rx/ry terms fit the selection at the *target's* depth, but the
            // selection is rz deep: an atom on the near face sits at distance - rz and
            // projects larger by distance/(distance - rz). For a residue (rz ~ 3 A)
            // the fill margin absorbed that; for a whole model (rz ~ 20 A) the near
            // face spilled well off screen. Adding rz fits the worst case -- a
            // full-width atom on the near face -- exactly, so the entire selection
            // stays in frame whatever its depth.
            const distance =
                Math.max(ry / (fill * halfTan), rx / (fill * halfTan * aspect), 5) + rz;
            // The slab: state.radius drives the near/far planes, so rz clips the view
            // to just the selection's depth. With clipping off, the scene's own radius
            // keeps everything visible while framing and orientation stay identical.
            const slab = clip ? Math.max(rz, 1.0)
                              : Math.max(camera.state.radiusMax || 0, rz, 1.0);
            const snapshot = camera.getInvariantFocus(t, slab, u, d);
            const position = Vec3();
            Vec3.scale(position, d, distance);
            Vec3.sub(position, t, position);
            snapshot.position = position;
            this._liftRadiusMax(snapshot);
            camera.setState(snapshot, 250);
            return;
        }
        // getInvariantFocus sets up/dir absolutely; camera.focus() instead runs them
        // through matchDirection (flips to stay near the current view), which would
        // not honor the requested orientation.
        const snapshot = camera.getInvariantFocus(t, radius, u, d);
        this._liftRadiusMax(snapshot);
        camera.setState(snapshot, 250);
    }

    /** Clear any active highlight. */
    clearSelection() {
        this.highlightIndices = [];
        this.highlightLoci = undefined;
        this.applyOwnSelection(undefined);
    }

    private currentStructure(): Structure | undefined {
        return this.structure?.obj?.data as Structure | undefined;
    }

    // The frame replaced the structure object, so remap the cached loci onto the
    // new one (O(selected)) and re-apply — no rebuild from indices.
    private reapplyHighlight() {
        if (!this.highlightLoci) return;
        const structure = this.currentStructure();
        if (!structure) return;
        this.highlightLoci = StructureElement.Loci.remap(this.highlightLoci, structure);
        this.applyOwnSelection(this.highlightLoci);
    }

    /** Round-robin index fanning measurement labels out around their anchors. */
    private measureSeq = 0;

    /** Label placement for one measurement: off-anchor, tethered back.
     *
     *  Mol* anchors every label at its geometry (rod midpoint, wedge center), so
     *  several measurements in one site stack their labels into a single smear.
     *  Its own callout mechanism — `attachment` pushes the label off the anchor
     *  in that direction and `tether` draws the leader triangle back — cycles
     *  through the compass so neighboring labels fan out instead of stacking.
     */
    private measureLabelParams() {
        return {
            attachment: LABEL_ATTACHMENTS[this.measureSeq++ % LABEL_ATTACHMENTS.length],
            tether: true,
            tetherLength: 1.4,
        };
    }

    /**
     * Add a measurement primitive from atom-index groups. Mol*'s measurement
     * manager builds these from position-independent bundles that depend on the
     * structure, so they recompute automatically as coordinates stream in.
     */
    async addMeasurement(
        id: string,
        kind: string,
        groups: number[][],
        options: { opacity?: number; label?: boolean; text?: string; size?: number },
    ) {
        const decoded = decodePrimitiveCommand(
            { action: 'add', id, kind, groups, options }, this.nAtoms);
        const structure = this.currentStructure();
        if (decoded?.action !== 'add' || !structure) return;
        await this.removePrimitive(decoded.id); // replace if this id already exists
        const loci = decoded.groups.map((g) =>
            lociFromElementIndices(structure, this._mapIndices(g)));
        const m = this.plugin.managers.structure.measurement;
        const opacity = decoded.options.opacity ?? 0.35;
        const labeled = decoded.options.label !== false;
        const withText = <T extends string>(base: T[]): T[] => (labeled ? ([...base, 'text'] as T[]) : base);
        // An explicit attachment (Python's arrange_labels) wins over the
        // round-robin; it was chosen against this exact camera view.
        const labelParams = labeled
            ? (decoded.options.attachment
                ? { attachment: decoded.options.attachment as any,
                    tether: decoded.options.tether ?? true,
                    tetherLength: decoded.options.tetherLength ?? 1.4 }
                : this.measureLabelParams())
            : {};
        let res: any;
        if (decoded.kind === 'distance') {
            res = await m.addDistance(loci[0], loci[1], {
                visualParams: { visuals: withText(['lines']) as any, ...labelParams },
            });
        } else if (decoded.kind === 'angle') {
            res = await m.addAngle(loci[0], loci[1], loci[2], {
                visualParams: { visuals: withText(['vectors', 'sector', 'arc']) as any, sectorOpacity: opacity, ...labelParams },
            });
        } else if (decoded.kind === 'dihedral') {
            res = await m.addDihedral(loci[0], loci[1], loci[2], loci[3], {
                visualParams: { visuals: withText(['vectors', 'extenders', 'connector', 'sector']) as any, sectorOpacity: opacity, ...labelParams },
            });
        } else {
            // scaleByRadius multiplies text by the anchor's bounding radius —
            // a single-atom anchor balloons the label to a quarter of the frame.
            const labelText: any = {
                customText: decoded.options.text ?? '',
                scaleByRadius: false,
                ...labelParams,
            };
            const size = decoded.options.size;
            if (size != null) labelText.textSize = size;
            res = await m.addLabel(loci[0], { visualParams: labelText });
        }
        if (res?.selection) this.primitives.set(decoded.id, res.selection);
        else console.warn(`pxviewer: measurement ${decoded.kind} ${decoded.id} built no representation`);
    }

    /** Remove a single primitive by id. */
    async removePrimitive(id: string) {
        if (typeof id !== 'string' || !id.length) return;
        const selection = this.primitives.get(id);
        if (!selection) return;
        this.primitives.delete(id);
        if (selection.ref) await this.plugin.state.data.build().delete(selection.ref).commit();
    }

    /** Remove all primitives. */
    async clearPrimitives() {
        this.measureSeq = 0;
        for (const id of Array.from(this.primitives.keys())) await this.removePrimitive(id);
    }

    /**
     * Draw an explicit set of non-covalent interactions supplied by Python as
     * typed atom-index pairs (e.g. hydrogen-bond between atoms 0 and 1). Unlike
     * the computed overlay, nothing is inferred — these are exactly the contacts
     * given. They hang off the live structure via `CustomInteractions`, so their
     * endpoints track streamed coordinates. An empty list clears them.
     *
     * `contacts` items: { kind, a, b, description? } where a/b are positional
     * atom indices (Mol*'s `atom_index` == our source-index identity).
     */
    async setInteractions(contacts: { kind: string; a: number; b: number; description?: string }[]) {
        const decoded = decodeInteractionContacts(contacts, this.nAtoms);
        if (!decoded) return;
        if (!decoded.length) {
            await this.clearInteractions();
            return;
        }
        const ref = this.structure.ref;
        // Each endpoint is a single atom addressed by its source index; both sides
        // live in the same live structure, so a/bStructureRef are the same ref.
        const interactions = decoded.map((c) => ({
            kind: c.kind,
            aStructureRef: ref,
            a: { atom_index: this._mapIndex(c.a) },
            bStructureRef: ref,
            b: { atom_index: this._mapIndex(c.b) },
            description: c.description,
        }));
        if (this.interactionsNode?.ref) {
            await this.plugin.state.data
                .build()
                .to(this.interactionsNode)
                .update((old: any) => ({ ...old, interactions }))
                .commit();
            return;
        }
        const node = this.plugin.state.data
            .build()
            .toRoot()
            .apply(CustomInteractions, { interactions } as any, { dependsOn: [ref] });
        node.apply(InteractionsShape).apply(ShapeRepresentation3D);
        this.interactionsNode = node.selector;
        await node.commit();
    }

    /** Remove the explicit interactions overlay, if any. */
    async clearInteractions() {
        const node = this.interactionsNode;
        this.interactionsNode = undefined;
        if (node?.ref) await this.plugin.state.data.build().delete(node.ref).commit();
    }

    /**
     * Draw steric clashes supplied by Python as atom-index pairs. Rendered as
     * distinct red solid cylinders (visually separate from the dashed interaction
     * notation) via a dedicated `CustomInteractions` node, so — like interactions
     * — the markers track streamed coordinates. An empty list clears them.
     *
     * Clashes reuse the interactions shape but on their own node, with the marker
     * kind restyled red/solid; Mol* has no general clash detector of its own, so
     * the pairs are exactly the ones Python computed.
     */
    async setClashes(pairs: { a: number; b: number }[]) {
        const decoded = decodeClashPairs(pairs, this.nAtoms);
        if (!decoded) return;
        if (!decoded.length) {
            await this.clearClashes();
            return;
        }
        const ref = this.structure.ref;
        // Marker kind is arbitrary (this node renders only 'unknown', restyled as a
        // clash); the identity that matters is the atom_index pair.
        const interactions = decoded.map((p) => ({
            kind: 'unknown',
            aStructureRef: ref,
            a: { atom_index: this._mapIndex(p.a) },
            bStructureRef: ref,
            b: { atom_index: this._mapIndex(p.b) },
        }));
        if (this.clashesNode?.ref) {
            await this.plugin.state.data
                .build()
                .to(this.clashesNode)
                .update((old: any) => ({ ...old, interactions }))
                .commit();
            return;
        }
        const node = this.plugin.state.data
            .build()
            .toRoot()
            .apply(CustomInteractions, { interactions } as any, { dependsOn: [ref] });
        node.apply(InteractionsShape, {
            kinds: ['unknown'],
            styles: { unknown: { color: CLASH_COLOR, style: 'solid', radius: 0.1 } },
        } as any).apply(ShapeRepresentation3D);
        this.clashesNode = node.selector;
        await node.commit();
    }

    /** Remove the clash overlay, if any. */
    async clearClashes() {
        const node = this.clashesNode;
        this.clashesNode = undefined;
        if (node?.ref) await this.plugin.state.data.build().delete(node.ref).commit();
    }

    /**
     * Draw the nonbonded contact pairs Python enumerated from the restraints
     * manager — cctbx's close-neighbor bookkeeping, NOT restraints. They ride
     * their own CustomInteractions node styled as thin muted hairlines, so a
     * contact never reads as restraint connectivity (dashed, colored) or a
     * clash (red). An empty list clears them.
     */
    async setNonbonded(pairs: { a: number; b: number }[]) {
        const decoded = decodeClashPairs(pairs, this.nAtoms);
        if (!decoded) return;
        if (!decoded.length) {
            await this.clearNonbonded();
            return;
        }
        const ref = this.structure.ref;
        const interactions = decoded.map((p) => ({
            kind: 'unknown',
            aStructureRef: ref,
            a: { atom_index: this._mapIndex(p.a) },
            bStructureRef: ref,
            b: { atom_index: this._mapIndex(p.b) },
        }));
        if (this.nonbondedNode?.ref) {
            await this.plugin.state.data
                .build()
                .to(this.nonbondedNode)
                .update((old: any) => ({ ...old, interactions }))
                .commit();
            return;
        }
        const node = this.plugin.state.data
            .build()
            .toRoot()
            .apply(CustomInteractions, { interactions } as any, { dependsOn: [ref] });
        node.apply(InteractionsShape, {
            kinds: ['unknown'],
            styles: { unknown: { color: NONBONDED_COLOR, style: 'solid', radius: 0.05 } },
        } as any).apply(ShapeRepresentation3D);
        this.nonbondedNode = node.selector;
        await node.commit();
    }

    /** Remove the nonbonded contact overlay, if any. */
    async clearNonbonded() {
        const node = this.nonbondedNode;
        this.nonbondedNode = undefined;
        if (node?.ref) await this.plugin.state.data.build().delete(node.ref).commit();
    }

    /**
     * Draw a probe2 contact-dot surface from a flat dot buffer: each dot is
     * `[loc xyz][spike xyz][rgb]`. All dots become a point cloud; the ones whose
     * spike differs from their location (the overlaps) also get a line spike.
     */
    async setProbeDots(buffer: ArrayBuffer, offset: number) {
        const payload = decodeProbeDots(buffer, offset);
        if (!payload) return;
        const { channel, locs, rgb, spikeStart, spikeEnd, spikeRgb } = payload;
        await this.clearProbeDots(channel);
        // Validation markers (channels >= 10) are a sparse handful, so draw them
        // large; probe2 contact/clash surfaces (channels 0/1) stay small.
        const sizeFactor = channel >= VALIDATION_CHANNEL_BASE ? 16 : 2.5;
        const nodes: StateObjectSelector[] = [];
        const build = this.plugin.state.data.build();
        const pts = build.toRoot().apply(ProbeDotsPoints, { xyz: locs, rgb, sizeFactor }).apply(ShapeRepresentation3D);
        nodes.push(pts.selector);
        if (spikeRgb.length) {
            const lines = build.toRoot().apply(ProbeDotsLines, {
                starts: new Float32Array(spikeStart),
                ends: new Float32Array(spikeEnd),
                rgb: new Uint32Array(spikeRgb),
            }).apply(ShapeRepresentation3D);
            nodes.push(lines.selector);
        }
        await build.commit();
        this.probeChannels.set(channel, nodes);
    }

    /**
     * Show or update the live difference-density window: `[u32 flags][f32 level][i32 nx,ny,nz]
     * [f32 origin][f32 stepX,stepY,stepZ][f32 grid]` starting at `offset` (see
     * pxviewer.volume_io.encode_map_box). The first call builds the volume + its isosurfaces
     * (green +level, red -level for a difference map); later calls update the same nodes in
     * place, so nothing is created or destroyed per frame.
     */
    async setMapBox(buffer: ArrayBuffer, offset: number) {
        const payload = decodeMapBox(buffer, offset);
        if (!payload) return;
        const { flags, level, nx, ny, nz, values, origin, stepX, stepY, stepZ } = payload;
        this.mapVersion += 1;

        if (this.mapVolume && this.mapVolume.ref) {
            await this.plugin.state.data.build().to(this.mapVolume.ref)
                .update((old: any) => ({ ...old, version: this.mapVersion, nx, ny, nz, values, origin, stepX, stepY, stepZ }))
                .commit();
            return;
        }
        const isDifference = (flags & 1) !== 0;
        const build = this.plugin.state.data.build();
        const vol = build.toRoot().apply(LiveDiffVolume, {
            version: this.mapVersion, nx, ny, nz, values, origin, stepX, stepY, stepZ,
        });
        this.mapBoxReprRefs = [];
        const pos = vol.apply(VolumeRepresentation3D, createVolumeRepresentationParams(this.plugin, undefined, {
            type: 'isosurface',
            typeParams: { isoValue: Volume.IsoValue.absolute(level), alpha: 1,
                          visuals: this.mapBoxVisuals },
            color: 'uniform', colorParams: { value: this.mapBoxColors.positive },
        }));
        this.mapBoxReprRefs.push(pos.selector.ref);
        if (isDifference) {
            const neg = vol.apply(VolumeRepresentation3D, createVolumeRepresentationParams(this.plugin, undefined, {
                type: 'isosurface',
                typeParams: { isoValue: Volume.IsoValue.absolute(-level), alpha: 1,
                              visuals: this.mapBoxVisuals },
                color: 'uniform', colorParams: { value: this.mapBoxColors.negative },
            }));
            this.mapBoxReprRefs.push(neg.selector.ref);
        }
        await build.commit();
        markVolumeReprsUnpickable(this.plugin);
        this.mapVolume = vol.selector;
    }

    /** The live window's look — contour colors + surface/mesh — updatable while it stands. */
    private mapBoxColors = { positive: ColorNames.green as Color, negative: ColorNames.red as Color };
    private mapBoxVisuals: ('solid' | 'wireframe')[] = ['wireframe'];  // matches the mesh default of X-ray maps
    private mapBoxReprRefs: string[] = [];

    /** Set the live window's look; repaints a standing window in place. */
    async setMapBoxStyle(positive?: string, negative?: string, style?: string) {
        if ((positive !== undefined && typeof positive !== 'string')
                || (negative !== undefined && typeof negative !== 'string')
                || (style !== undefined && typeof style !== 'string')) return;
        const pos = positive === undefined ? undefined : decodeColor(positive);
        const neg = negative === undefined ? undefined : decodeColor(negative);
        const visuals = style === undefined
            ? undefined : STYLE_VISUALS[(style as string).toLowerCase()];
        if ((positive !== undefined && pos === undefined)
                || (negative !== undefined && neg === undefined)
                || (style !== undefined && !visuals)) return;
        if (pos !== undefined) this.mapBoxColors.positive = pos;
        if (neg !== undefined) this.mapBoxColors.negative = neg;
        if (visuals) this.mapBoxVisuals = visuals as ('solid' | 'wireframe')[];
        if (!this.mapBoxReprRefs.length) return;
        const colors = [this.mapBoxColors.positive, this.mapBoxColors.negative];
        const build = this.plugin.state.data.build();
        this.mapBoxReprRefs.forEach((ref, i) => {
            build.to(ref).update((old: any) => ({
                ...old,
                colorTheme: { name: 'uniform', params: { value: colors[i] } },
                type: old.type?.name === 'isosurface'
                    ? { ...old.type, params: { ...old.type.params, visuals: this.mapBoxVisuals } }
                    : old.type,
            }));
        });
        await build.commit();
    }

    /** Remove the live difference-density window (see `setMapBox`). */
    async clearMapBox() {
        if (this.mapVolume && this.mapVolume.ref) {
            const b = this.plugin.state.data.build();
            b.delete(this.mapVolume.ref);
            await b.commit();
        }
        this.mapVolume = undefined;
        this.mapBoxReprRefs = [];
    }

    /**
     * Show a validation-severity cloud: `[f32 cutFrac][i32 nx,ny,nz][f32 origin][f32 stepX,
     * stepY,stepZ][f32 grid]` at `offset` (see pxviewer.hotspots.encode_severity_box). The
     * grid is normalized to [0, 1] as severity/cap, so `cutFrac` is where the outlier
     * threshold falls on that scale.
     *
     * Rendered as a `direct-volume` — every voxel raymarched, colored by value and made
     * transparent where clean. Color comes from the `volume-value` theme (which normalizes
     * by the palette domain), opacity from the transfer function's control points (which the
     * shader feeds the raw 0..1 value), so both are anchored at the cut regardless of this
     * structure's worst severity. Rebuilt, not updated: a hotspot run is a one-shot, unlike
     * the per-frame difference map.
     */
    async setHotspotVolume(buffer: ArrayBuffer, offset: number) {
        const payload = decodeHotspotVolume(buffer, offset);
        if (!payload) return;
        const { cutFrac, stepsPerCell, nx, ny, nz, values, origin, stepX, stepY, stepZ } = payload;

        await this.clearHotspotVolume();
        // Color anchors at the cut (cutFrac); opacity onset is the user's knee, which starts
        // at the cut and moves independently (see setHotspotOpacity).
        this.hotspotCutFrac = cutFrac;
        this.hotspotKnee = cutFrac;
        this.hotspotSteps = Math.max(1, Math.min(10, Math.round(stepsPerCell)));  // Mol* caps at 10
        // Voxel size in A, from the step vector — used to size the empty-space jump so it
        // skips about one cell at a time (see hotspotReprParams).
        this.hotspotCellDim = Math.max(1e-3, Vec3.magnitude(stepX));

        const build = this.plugin.state.data.build();
        const vol = build.toRoot().apply(HotspotVolume, { nx, ny, nz, values, origin, stepX, stepY, stepZ });
        const repr = vol.apply(VolumeRepresentation3D, this.hotspotReprParams());
        await build.commit();
        markVolumeReprsUnpickable(this.plugin);
        this.hotspotVolume = vol.selector;
        this.hotspotRepr = repr.selector;
    }

    /** Representation params for the severity cloud at the current cut and knee. */
    private hotspotReprParams() {
        const clamp01 = (x: number) => Math.max(0, Math.min(1, x));
        const cut = clamp01(this.hotspotCutFrac);
        const knee = clamp01(this.hotspotKnee);
        // Color. An imported concern field states where each color falls (setHotspotAnchors),
        // and those positions are fixed by its generator — so the same concern value is the
        // same color in every structure and metric, and the ramp does *not* follow the knee.
        // Without a declared contract (the computed severity field) the anchors are derived
        // from the cut instead, so the outlier threshold stays legible whatever this
        // structure's worst severity happens to be.
        // Mol* sizes the palette texture as 10^(most decimal places among these offsets)
        // (ColorTheme.Palette), so an offset that arrives with float noise — 0.37 * 1.5 is
        // 0.5549999999999999 — asks it to build 10^16 colors and throws "Invalid array
        // length", leaving nothing rendered. Quantize every stop: 3 decimals is the same
        // 1000-entry resolution the old fixed cut happened to produce, and it cannot blow up
        // whatever the cut or the declared anchors are.
        const stop = (x: number) => Math.round(clamp01(x) * 1000) / 1000;
        const a = this.hotspotAnchors;
        const colorList: [Color, number][] = this.hotspotColorStops
            ? this.hotspotColorStops.map(([rgb, s]) => [Color(rgb), stop(s)] as [Color, number])
            : a
            ? [
                [ColorNames.yellow, stop(a.yellow)],
                [ColorNames.orange, stop(a.orange)],
                [ColorNames.red, stop(a.red)],
            ]
            : [
                [ColorNames.green, 0.0],
                [ColorNames.yellow, stop(cut)],
                [ColorNames.orange, stop(cut * 1.5)],
                [ColorNames.red, stop(cut * 2.5)],
            ];
        // Opacity: invisible below the knee, then ramping up. The knee is the user's slider —
        // raise it to keep only the worst regions, lower it to let more of the protein haze in.
        // Deliberately low values: the raymarch composites these front-to-back, so a big
        // per-step opacity paints visible concentric shells instead of a diffuse haze. Keeping
        // each step's contribution small is what makes it read as a cloud.
        const controlPoints = [
            Vec2.create(0.0, 0.0),
            Vec2.create(clamp01(knee * 0.92), 0.0),
            Vec2.create(knee, 0.12),
            Vec2.create(clamp01(knee + (1 - knee) * 0.5), 0.35),
            Vec2.create(1.0, 0.6),
        ];
        return createVolumeRepresentationParams(this.plugin, undefined, {
            type: 'direct-volume',
            // stepsPerCell is the quality dial's step count (from the payload). Higher means a
            // smaller step, so the opacity accrues smoothly instead of in shells — coarse steps
            // are exactly what caused the onion facets. jumpLength skips the empty space (most
            // of the box is transparent below the cut), which is where the raymarch cost is,
            // so more steps buy smoothness without paying for the void.
            typeParams: { controlPoints, stepsPerCell: this.hotspotSteps, jumpLength: this.hotspotCellDim },
            color: 'volume-value',
            colorParams: { domain: { name: 'custom', params: [0, 1] }, colorList: { kind: 'interpolate', colors: colorList } },
        });
    }

    /**
     * Move the cloud's opacity knee — where the transfer function starts to become visible,
     * in the same [0, 1] units as the grid (severity / cap). Updates the existing
     * representation in place, so it is cheap enough to drive from a dragging slider without
     * re-streaming the grid.
     */
    async setHotspotOpacity(knee: number) {
        if (!Number.isFinite(knee) || knee < 0 || knee > 1) return;
        this.hotspotKnee = knee;
        if (!this.hotspotRepr?.ref) return;
        await this.plugin.state.data.build().to(this.hotspotRepr.ref).update(this.hotspotReprParams()).commit();
    }

    /**
     * Pin where yellow, orange and red sit on the cloud's [0, 1] value scale — the display
     * contract an imported concern field carries in its manifest. `undefined` restores the
     * cut-relative ramp the computed severity field uses. Updates in place when a cloud is
     * already up, so this can arrive before or after the grid.
     */
    async setHotspotAnchors(
        anchors: { yellow: number; orange: number; red: number } | undefined,
        colors?: [number, number][],
    ) {
        const decoded = decodeHotspotAnchors({ anchors, colors });
        if (!decoded) return;
        // An explicit [rgb, stop] ramp overrides both anchor modes wholesale — the
        // map-model CC deficit cloud paints the px spectrum this way. Cleared whenever
        // an anchors message arrives without one, so the severity/concern ramps return.
        this.hotspotAnchors = decoded.anchors;
        this.hotspotColorStops = decoded.colors?.length ? decoded.colors : undefined;
        if (!this.hotspotRepr?.ref) return;
        await this.plugin.state.data.build().to(this.hotspotRepr.ref).update(this.hotspotReprParams()).commit();
    }

    /** Remove the severity cloud (see `setHotspotVolume`). */
    async clearHotspotVolume() {
        if (this.hotspotVolume && this.hotspotVolume.ref) {
            const b = this.plugin.state.data.build();
            b.delete(this.hotspotVolume.ref);
            await b.commit();
        }
        this.hotspotVolume = undefined;
        this.hotspotRepr = undefined;
    }

    /**
     * Color the primary map's surface by a second, co-registered grid (a local-resolution
     * map). Payload at `offset` is `[f32 isoLevel][f32 lo, hi][affine-grid A][affine-grid B]`
     * (see pxviewer.volume_io.encode_localres): grid A is contoured at `isoLevel` to recover
     * the surface the user already sees, grid B is sampled at every vertex and mapped through
     * `[lo, hi]` onto the resolution ramp. Rebuilt, not updated — attaching a coloring map is
     * a one-shot, like the severity cloud.
     */
    async setLocalresSurface(buffer: ArrayBuffer, offset: number) {
        const payload = decodeLocalresPayload(buffer, offset);
        if (payload) await this.setLocalresPayload(payload);
    }

    /** Build from an already decoded payload (the socket decodes once). */
    async setLocalresPayload(payload: LocalresPayload) {
        const { isoLevel, lo, hi, palette, A, B } = payload;
        this.localresPalette = palette.length ? palette : undefined;

        // Kept so a level change needs no new grids. The color ramp is sampled into a
        // LUT here so the per-vertex work is an array index, not a scale evaluation.
        this.localresGrids = { A, B, lo, hi, levels: new Map(),
                               lut: localresLut(lo, hi, this.localresPalette) };
        this.localresLevel = isoLevel;
        const shape = await this.buildLocalresShape(
            this.localresGridAt(this.localresFactor), B, isoLevel, lo, hi,
            this.localresGrids.lut);
        await this.swapLocalresShape(shape);
    }

    /** Grid A decimated by `factor`, built on first use and cached. */
    private localresGridAt(factor: number): LocalresGrid {
        const held = this.localresGrids!;
        if (factor <= 1) return held.A;
        let grid = held.levels.get(factor);
        if (!grid) {
            grid = decimateGrid(held.A, factor);
            held.levels.set(factor, grid);
        }
        return grid;
    }

    /**
     * Re-map the color ramp to a new [lo, hi] domain and repaint. The mapping is
     * deliberately manual and stable -- it never follows the contour on its own, so a
     * figure's colors mean the same thing at every threshold -- and a change is this
     * ~60-byte message plus a local rebuild, like the level.
     */
    async setLocalresDomain(lo: number, hi: number) {
        if (!Number.isFinite(lo) || !Number.isFinite(hi) || lo >= hi) return;
        const held = this.localresGrids;
        if (!held) return;   // the payload header carries the domain; nothing to update yet
        held.lo = lo;
        held.hi = hi;
        held.lut = localresLut(lo, hi, this.localresPalette);
        if (this.localresLevel !== undefined) await this.setLocalresIso(this.localresLevel);
    }

    /** Set the display resolution (1 = full grid, n = every nth voxel) and rebuild. */
    async setLocalresDownsample(factor: number) {
        if (!Number.isSafeInteger(factor) || factor < 1) return;
        this.localresFactor = factor;
        const held = this.localresGrids;
        if (!held || this.localresLevel === undefined) return;  // stored; applied with the payload
        const shape = await this.buildLocalresShape(
            this.localresGridAt(this.localresFactor), held.B,
            this.localresLevel, held.lo, held.hi, held.lut);
        await this.swapLocalresShape(shape);
    }

    /** Replace the current localres surface object with `shape` (first build included).
     *  Delete and re-apply ride one state commit: each commit runs the full state-update
     *  machinery plus a draw, and a level change was paying for two of them. */
    private async swapLocalresShape(shape: Shape<Mesh>) {
        const build = this.plugin.state.data.build();
        if (this.localresSurface && this.localresSurface.ref) {
            build.delete(this.localresSurface.ref);
        }
        const provider = build.toRoot().apply(LocalresSurface, { shape });
        provider.apply(ShapeRepresentation3D);
        await build.commit();
        this.localresSurface = provider.selector;
        // Same problem as markVolumeReprsUnpickable, different object type: a pickable
        // colored surface steals identify() hits from the atoms inside it.
        for (const child of Array.from(this.plugin.state.data.cells.values())) {
            if (child.transform.parent === this.localresSurface.ref) {
                const data: any = (child.obj as any)?.data;
                (data?.repr ?? data)?.setState?.({ pickable: false });
            }
        }
        if (!this.localresVisible && this.localresSurface.ref) {
            setSubtreeVisibility(this.plugin.state.data, this.localresSurface.ref, true /* hidden */);
        }
    }

    /**
     * Hide or show the colored surface in place -- the map's one visibility checkbox,
     * routed here while color-by-resolution is on. A render skip like the plain
     * isosurface's: the grids, level and domain all stay, so showing again is instant.
     */
    setLocalresVisible(visible: boolean) {
        if (typeof visible !== 'boolean') return;
        this.localresVisible = visible;
        if (this.localresSurface && this.localresSurface.ref) {
            setSubtreeVisibility(this.plugin.state.data, this.localresSurface.ref, !visible);
        }
    }

    /**
     * Re-contour the localres surface at a new level from the retained grids — the cheap
     * path behind the Level slider. The full payload carries ~128 MB of grids that a level
     * change leaves untouched, so the server sends just the number and the rebuild happens
     * here. Coalescing: a rebuild in flight absorbs further requests and only the latest
     * level is built, so dragging the slider does one rebuild per finished frame rather
     * than queueing one per tick. No-op before the first full payload arrives.
     */
    async setLocalresIso(isoLevel: number) {
        if (!Number.isFinite(isoLevel)) return;
        this.localresIsoPending = isoLevel;
        if (this.localresIsoBusy) return;
        this.localresIsoBusy = true;
        try {
            while (this.localresIsoPending !== undefined) {
                const level = this.localresIsoPending;
                this.localresIsoPending = undefined;
                const held = this.localresGrids;
                if (!held) return;
                this.localresLevel = level;
                // The chosen factor is what is drawn, dragging or not. A first cut of
                // this kept a 2x drag preview for factor 1 "because full resolution is
                // slow" -- and that was exactly the dynamic-detail behavior the setting
                // exists to remove, just confined to one factor. The pending/coalescing
                // loop already keeps a slow drag correct (intermediate levels are
                // dropped, the latest always builds); the dropdown is the remedy for
                // slow, not an automatic resolution change.
                const shape = await this.buildLocalresShape(
                    this.localresGridAt(this.localresFactor), held.B,
                    level, held.lo, held.hi, held.lut);
                await this.swapLocalresShape(shape);
            }
        } finally {
            this.localresIsoBusy = false;
        }
    }

    /** Marching-cubes grid A at `isoLevel`, then color each vertex by grid B (see
     *  `setLocalresSurface`). Returns a ready-to-render Shape<Mesh>.
     *
     *  The grid is cropped to the voxels at or above the level before contouring
     *  (`cropGrid`): marching cubes visits every voxel it is given, and at the levels
     *  people actually look at the surface occupies a fraction of a cryo-EM box, so the
     *  crop is most of the speed of a level change. `lut` is the [lo, hi] ramp sampled
     *  once; without it the color scale was evaluated per vertex. */
    private async buildLocalresShape(
        grid: LocalresGrid, B: LocalresGrid,
        isoLevel: number, lo: number, hi: number, lut: Color[],
    ): Promise<Shape<Mesh>> {
        const A = cropGrid(grid, isoLevel);
        const space = Tensor.Space([A.nx, A.ny, A.nz], [0, 1, 2], Float32Array);
        const scalarField = Tensor.create(space, Tensor.Data1(A.values));
        const base = await this.plugin.runTask(computeMarchingCubesMesh({ isoLevel, scalarField }));
        const vc = base.vertexCount;
        const verts = base.vertexBuffer.ref.value;  // grid-A index coordinates (fractional)

        // grid A (i,j,k) -> Cartesian is both the Shape's render transform (so the index-space
        // mesh draws in the right place, normals carried by the renderer) and, composed with
        // grid B's inverse affine, the map from a vertex to its fractional position in grid B.
        const toCart = Mat4.mul(Mat4(), Mat4.fromTranslation(Mat4(), A.origin), Mat4.fromBasis(Mat4(), A.stepX, A.stepY, A.stepZ));
        const bAffine = Mat4.mul(Mat4(), Mat4.fromTranslation(Mat4(), B.origin), Mat4.fromBasis(Mat4(), B.stepX, B.stepY, B.stepZ));
        const aToB = Mat4.mul(Mat4(), Mat4.invert(Mat4(), bAffine), toCart);

        // Per-vertex color: give each vertex its own group id so the Shape's getColor can
        // return a distinct color per vertex (the renderer interpolates across triangles).
        const span = hi - lo || 1;
        const colors = new Array<Color>(vc);
        const groups = new Float32Array(vc);
        const q = Vec3();
        for (let v = 0; v < vc; v++) {
            Vec3.set(q, verts[3 * v], verts[3 * v + 1], verts[3 * v + 2]);
            Vec3.transformMat4(q, q, aToB);
            const value = sampleGridTrilinear(B.values, B.nx, B.ny, B.nz, q[0], q[1], q[2]);
            const idx = Math.min(255, Math.max(0, Math.floor(((value - lo) / span) * 256)));
            colors[v] = lut[idx];
            groups[v] = v;
        }
        const mesh = Mesh.create(verts, base.indexBuffer.ref.value, base.normalBuffer.ref.value, groups, vc, base.triangleCount);
        return Shape.create(
            'localres-surface', {}, mesh,
            (g) => colors[g] ?? Color(0x808080), () => 1, () => 'local resolution', [toCart], vc,
        );
    }

    /** Remove the local-resolution surface (see `setLocalresSurface`). */
    async clearLocalresSurface() {
        if (this.localresSurface && this.localresSurface.ref) {
            const b = this.plugin.state.data.build();
            b.delete(this.localresSurface.ref);
            await b.commit();
        }
        this.localresSurface = undefined;
        this.localresGrids = undefined;
        this.localresIsoPending = undefined;
        this.localresLevel = undefined;
    }

    /** Show or hide this model's whole structure in place — a render skip (no dispose, no
     *  reload), so hiding one object never disturbs the others. The session's
     *  overlays go with it: probe dots, validator markup, kinemage nodes, the live
     *  map window and the hotspot cloud all belong to the model — hiding it while
     *  they keep floating is not hiding it. Channels the user already cleared were
     *  deleted outright, so every node still here belongs to a visible overlay and
     *  should come back with the model. */
    setStructureVisible(visible: boolean) {
        if (typeof visible !== 'boolean') return;
        if (this.structure?.ref) {
            setSubtreeVisibility(this.plugin.state.data, this.structure.ref, !visible);
        }
        for (const node of modelOverlayRoots(this)) {
            if (node?.ref && this.plugin.state.data.tree.transforms.has(node.ref)) {
                setSubtreeVisibility(this.plugin.state.data, node.ref, !visible);
            }
        }
    }

    /** Remove a probe dot overlay: one `channel`, or all when omitted. */
    async clearProbeDots(channel?: number) {
        const channels = channel === undefined ? [...this.probeChannels.keys()] : [channel];
        const b = this.plugin.state.data.build();
        let any = false;
        for (const ch of channels) {
            const nodes = this.probeChannels.get(ch);
            if (!nodes) continue;
            for (const node of nodes) if (node.ref) b.delete(node.ref);
            this.probeChannels.delete(ch);
            any = true;
        }
        if (any) await b.commit();
    }

    /**
     * Draw a validator's MolProbity markup on `channel` (spheres/cylinders/triangles
     * in one Mesh). Empty `primitives` clears the channel.
     */
    async setMarkup(channel: number, primitives: MarkupPrimitive[]) {
        const decoded = Number.isSafeInteger(channel) && channel >= 0
            ? decodeMarkupPrimitives(primitives) : undefined;
        if (!decoded) return;
        await this.clearMarkup(channel);
        // `off` marks a kinemage list that is hidden by default (e.g. CaBLAM's
        // disfavored fan) — it stays in the payload but is never drawn.
        const visible = decoded.filter((p) => !p.off);
        if (!visible.length) return;
        // Split by how each primitive is drawn, and only build a geometry that has
        // something in it — an empty Mesh/Lines throws ("empty textures are not allowed").
        // A shape's alpha is uniform, so kinemage alpha needs one node per value —
        // in practice opaque vs. the wheels' 0.75.
        const byAlpha = (ps: MarkupPrimitive[]) => {
            const groups = new Map<number, MarkupPrimitive[]>();
            for (const p of ps) {
                const a = p.alpha ?? 1;
                let g = groups.get(a);
                if (!g) { g = []; groups.set(a, g); }
                g.push(p);
            }
            return groups;
        };
        const solids = byAlpha(visible.filter((p) => !isHairline(p)));
        const hairlines = byAlpha(visible.filter(isHairline));
        const nodes: StateObjectSelector[] = [];
        const build = this.plugin.state.data.build();
        for (const [alpha, group] of solids) {
            nodes.push(build.toRoot().apply(MarkupMesh, { primitives: group, alpha })
                .apply(ShapeRepresentation3D).selector);
        }
        for (const [alpha, group] of hairlines) {
            nodes.push(build.toRoot().apply(MarkupLines, { primitives: group, alpha })
                .apply(ShapeRepresentation3D).selector);
        }
        if (!nodes.length) return;
        await build.commit();
        this.markupChannels.set(channel, nodes);
    }

    /** Remove a validator's markup overlay. */
    async clearMarkup(channel: number) {
        const nodes = this.markupChannels.get(channel);
        if (!nodes) return;
        this.markupChannels.delete(channel);
        const b = this.plugin.state.data.build();
        for (const node of nodes) if (node.ref) b.delete(node.ref);
        await b.commit();
    }

    /**
     * Set the click interaction mode. `'select'` builds a selection reported to
     * Python; `'distance'|'angle'|'dihedral'|'label'` collect N clicks then draw
     * that measurement; `'off'` does neither. Modes are mutually exclusive.
     */
    setClickMode(mode: string) {
        if (!Object.prototype.hasOwnProperty.call(MEASURE_ARITY, mode)
                && mode !== 'off' && mode !== 'select') return;
        this.clickMode = mode;
        this.measurePending = [];
    }

    /** This viewer's structure, for deciding whether a pick belongs to it. */
    structureForPicking() {
        return this.currentStructure();
    }

    /** Deterministic screen-space hit test over the live coordinates.
     *
     *  The fallback for canvas3d.identify(): the pick buffer goes stale while streamed
     *  frames rebuild the structure and its render objects, so during — and briefly
     *  after — any drag, settle wind-down or minimization, most presses on an atom
     *  read as empty (measured: 3/20 presses on the same known-good pixel landed a
     *  tug on an idle scene). This test projects every atom from the same typed
     *  arrays the streamed frames patch — one matrix multiply each, ~1–5 ms at 100k
     *  atoms, and only on a mousedown identify already missed — and returns the atom
     *  nearest the pointer within `maxPx` CSS pixels. Among near-ties (~3 px) the
     *  atom closest to the camera wins, so what you grab is what you see; the tight
     *  radius keeps background drags rotating.
     */
    nearestAtomOnScreen(fx: number, fy: number): number | undefined {
        const canvas3d = this.plugin.canvas3d;
        if (!canvas3d || !this.cx || !this.nAtoms) return undefined;
        const camera = canvas3d.camera;
        const vp = camera.viewport;
        const canvas: HTMLCanvasElement | undefined = (canvas3d as any)?.webgl?.gl?.canvas;
        const rect = canvas?.getBoundingClientRect();
        if (!rect || !rect.width || !rect.height) return undefined;
        const p = Vec3();
        const proj = Vec4();
        const tie = 9;  // px^2: "the same spot" as far as a fingertip is concerned
        let best: number | undefined;
        let bestD2 = Infinity;
        let bestDepth = Infinity;
        for (let i = 0; i < this.nAtoms; i++) {
            Vec3.set(p, this.cx[i], this.cy[i], this.cz[i]);
            camera.project(proj, p);
            const depth = proj[2];
            if (!(depth >= 0 && depth <= 1)) continue;   // behind the camera, or past far
            const dx = ((proj[0] - vp.x) / vp.width - fx) * rect.width;
            const dy = (1 - (proj[1] - vp.y) / vp.height - fy) * rect.height;
            const d2 = dx * dx + dy * dy;
            if (best === undefined || d2 < bestD2 - tie
                    || (Math.abs(d2 - bestD2) <= tie && depth < bestDepth)) {
                best = i;
                bestD2 = Math.min(d2, bestD2);
                bestDepth = depth;
            }
        }
        if (best === undefined) return undefined;
        // Accept within the atom's APPARENT radius (plus a fingertip): rendered atoms
        // span ~2 px zoomed out and ~25 px at a fill-frame residue, so no fixed pixel
        // radius is right at both ends. The apparent radius comes from projecting a
        // 0.4 A offset at the atom's own depth — the same scale its ball is drawn at.
        Vec3.set(p, this.cx[best], this.cy[best], this.cz[best]);
        camera.project(proj, p);
        const bx = (proj[0] - vp.x) / vp.width;
        const by = (proj[1] - vp.y) / vp.height;
        const off = Vec3.scaleAndAdd(Vec3(), p, camera.state.up as Vec3, 0.4);
        camera.project(proj, off);
        const rx = ((proj[0] - vp.x) / vp.width - bx) * rect.width;
        const ry = ((proj[1] - vp.y) / vp.height - by) * rect.height;
        const apparent = Math.sqrt(rx * rx + ry * ry);
        const accept = Math.max(10, 1.3 * apparent);
        // `best` is a wire slot (cx is wire-ordered); callers work in element space.
        return bestD2 <= accept * accept ? this._mapIndex(best) : undefined;
    }

    /** Where an atom is right now — the anchor for the plane a drag happens on. */
    atomPosition(atom: number): Vec3 | undefined {
        const structure = this.currentStructure();
        if (!structure) return undefined;
        for (const unit of structure.units) {
            if (!SortedArray.has(unit.elements, atom as any)) continue;
            const c = unit.conformation;  // not destructured: these are methods on it
            return Vec3.create(c.x(atom as any), c.y(atom as any), c.z(atom as any));
        }
        return undefined;
    }

    private subscribeClick(onPick?: (info: AtomInfo | null, shift: boolean) => void) {
        this.pickHandler = onPick;
        this.plugin.behaviors.interaction.click.subscribe((e) => {
            const loci = e.current.loci;
            // The click behavior is plugin-global, so in a multi-structure scene
            // every viewer is notified. A click that landed on an atom belongs to
            // exactly one structure — only that structure's viewer responds. (An
            // empty-space click has no structure, so all viewers see it.)
            if (StructureElement.Loci.is(loci)) {
                const own = this.currentStructure();
                if (!own || !Structure.areRootsEquivalent(loci.structure, own)) return;
            }
            const location = StructureElement.Loci.is(loci)
                ? StructureElement.Loci.getFirstLocation(loci)
                : undefined;
            if (this.pickHandler) {
                // repr names the visual the click landed on: a ribbon face only ever
                // resolves to its residue's anchor atom (element granularity or not —
                // there are no atom pixels to aim at), so the GUI side needs to know
                // whether the hit representation can even express an atom pick.
                this.pickHandler(location ? {
                    id: StructureProperties.atom.id(location),
                    name: StructureProperties.atom.label_atom_id(location),
                    resname: StructureProperties.atom.label_comp_id(location),
                    resseq: StructureProperties.residue.label_seq_id(location),
                    chain: StructureProperties.chain.label_asym_id(location),
                    altloc: StructureProperties.atom.label_alt_id(location),
                    index: this._unmapIndex(location.element as unknown as number),
                    repr: (e.current.repr as unknown as { type?: { name: string } } | undefined)?.type?.name ?? '',
                } : null, !!e.modifiers?.shift);
            }
            if (this.clickMode === 'select') this.handleSelectionClick(location, !!e.modifiers?.shift);
            else if (this.clickMode !== 'off') this.handleMeasureClick(location, this.clickMode);
        });
    }

    /** Atom indices represented by this click. A ribbon has residue-level precision. */
    private selectionElements(location: StructureElement.Location): number[] {
        const clicked = location.element as unknown as number;
        if (!this.selectByResidue || !Unit.isAtomic(location.unit)) return [clicked];
        const residue = StructureProperties.residue.key(location);
        const probe = StructureElement.Location.clone(location);
        const elements: number[] = [];
        for (let i = 0; i < location.unit.elements.length; i++) {
            const element = location.unit.elements[i];
            probe.element = element;
            if (StructureProperties.residue.key(probe) === residue) {
                elements.push(element as unknown as number);
            }
        }
        return elements.length ? elements : [clicked];
    }

    // Conventional selection: a plain click replaces the selection, while Shift-click
    // adds/removes the clicked atom—or the complete residue represented by a ribbon.
    // Empty space clears on a plain click and leaves an extended selection alone with Shift.
    private handleSelectionClick(location: StructureElement.Location | undefined, shift: boolean) {
        if (!location) {
            if (!shift) this.mouseSelectionSet.clear();
        } else {
            const elements = this.selectionElements(location);
            if (shift) {
                const remove = elements.every((element) => this.mouseSelectionSet.has(element));
                for (const element of elements) {
                    if (remove) this.mouseSelectionSet.delete(element);
                    else this.mouseSelectionSet.add(element);
                }
            } else {
                this.mouseSelectionSet.clear();
                for (const element of elements) this.mouseSelectionSet.add(element);
            }
        }
        const elements = Array.from(this.mouseSelectionSet).sort((a, b) => a - b);
        const structure = this.currentStructure();
        this.highlightIndices = elements;
        this.highlightLoci = structure && elements.length
            ? lociFromElementIndices(structure, elements) : undefined;
        this.applyOwnSelection(this.highlightLoci);
        this.onSelectionChange?.(elements.map((e) => this._unmapIndex(e)));
    }

    // Collect clicks (in order) until we have the arity for `kind`, highlighting
    // progress; then report the atoms to Python, which draws the primitive. A
    // click on empty space resets the in-progress collection.
    private handleMeasureClick(location: StructureElement.Location | undefined, kind: string) {
        const arity = MEASURE_ARITY[kind];
        if (!arity) return;
        if (!location) {
            this.measurePending = [];
            this.setHighlight([]);
            return;
        }
        const el = location.element as unknown as number;
        if (this.measurePending.includes(el)) return; // ignore a repeat click on the same atom
        this.measurePending.push(el);
        this.setHighlight([...this.measurePending].sort((a, b) => a - b));
        if (this.measurePending.length >= arity) {
            const atoms = this.measurePending.slice(); // click order matters (vertex, torsion)
            this.measurePending = [];
            this.setHighlight([]);
            this.onMeasure?.(kind, atoms);
        }
    }
}

const MEASURE_ARITY: Record<string, number> = { distance: 2, angle: 3, dihedral: 4, label: 1 };

// -- interactive quality ---------------------------------------------------
//
// Mol*'s default postprocessing is built for looking, not for moving. On an M1 Air at a
// Retina 1854x1684 (3.1 megapixels) the screen-space ambient occlusion pass alone costs
// ~12 ms of a ~30 ms frame — measured by toggling it while spinning the camera: 33.7 fps
// -> 57.7 fps. That is affordable when the picture is still and you are reading it; it is
// not affordable per frame while you drag atoms, where latency is the whole experience.
//
// So drop the expensive passes while anything is moving and put them back once it goes
// quiet. Mol* already does exactly this for temporal multisampling; this extends the idea
// to occlusion. The full-quality image is what you get whenever you stop, which is when
// you are actually looking at it.

/**
 * Stop the camera re-fitting itself to the scene, once the scene has been fitted once.
 *
 * Must wait for that first fit: lock too early — before the geometry exists — and the
 * structure is never framed at all, leaving the camera at its default with nothing in view.
 * So poll until the scene has real extent, allow the reset animation to land, and only then
 * set `manualReset`. Gives up after a few seconds rather than polling forever, which leaves
 * the stock (self-fitting) behavior rather than a blank viewport.
 */
export function manualCameraResetProps(): Canvas3DProps {
    // setProps(function) starts from getProps(), whose cameraClipping.radius is
    // rounded to an integer and then written back as camera.radius — enough to
    // move a restored camera slab. A partial object changes only the flag.
    return { camera: { manualReset: true } } as Canvas3DProps;
}

function lockCameraOnceFramed(plugin: PluginContext) {
    const canvas = plugin.canvas3d;
    if (!canvas) return;
    let tries = 0;
    let lastRadius = -1;
    let stableTicks = 0;
    const tick = () => {
        // Judge against the VISIBLE bound — what a camera reset fits. The plain
        // boundingSphere grows earlier (a streamed map registers its grid extent
        // before the isosurface builds), and acting on that moment is exactly
        // the volume-only blank frame: the check ran while the surface did not
        // exist yet, then locked whatever camera was there. Also wait for the
        // bound to stop growing — a big map's surface commits in stages, and
        // fitting the first stage frames a fragment of the scene.
        const bound = canvas.boundingSphereVisible;
        const radius = bound?.radius ?? 0;
        stableTicks = radius === lastRadius ? stableTicks + 1 : 0;
        lastRadius = radius;
        const settled = radius > 0 && stableTicks >= 4;
        if (!settled && tries++ < 160) {
            setTimeout(tick, 50);
            return;
        }
        if (!settled || !bound) return;  // never got drawn geometry; leave the camera as Mol* shipped it
        // Geometry can land after Mol*'s one-shot auto-fit already missed its
        // moment — a streamed map's surface builds after the commit that would
        // have triggered the reset, leaving the camera at its degenerate start
        // (target ~origin, radius ~0) over a scene that is actually somewhere
        // else entirely. If the fit clearly never ran, ask for it now. Gated on
        // manualReset so a saved-camera restore — which sets the flag itself —
        // is never stomped.
        const cam = canvas.camera;
        if (!(canvas.props.camera as any)?.manualReset) {
            const aimedOutside = Vec3.distance(cam.state.target as Vec3, bound.center) > bound.radius;
            const neverFitted = !Number.isFinite(cam.state.radius) || cam.state.radius < 0.05;
            if (neverFitted || aimedOutside) canvas.requestCameraReset();
        }
        // Past cameraResetDurationMs, so the fit has finished moving before it is frozen.
        setTimeout(() => canvas.setProps(manualCameraResetProps()), 400);
    };
    setTimeout(tick, 50);
}

/** How long after the last interactive event the full-quality image comes back. Long
 *  enough to span the gaps between streamed drag frames (paced at ~25 ms) and between
 *  mouse-move events, short enough that letting go feels immediate. */
const QUALITY_RESTORE_MS = 250;

class InteractiveQuality {
    private geometryLowered = false;
    private geometryTimer: any = null;
    private savedQuality: [string, string][] = [];
    private occlusionForcedOff = false;

    constructor(private plugin: PluginContext) {}

    // Why this only coarsens *geometry* and never touches the screen postprocessing.
    //
    // The obvious per-frame win looks like dropping ambient occlusion during a drag — a very
    // first probe put SSAO at ~12 ms of a frame. But changing postprocessing.occlusion (or
    // multiSample) *while the render loop is actively drawing* recurses inside Mol*'s
    // setProps/immer produce — "Maximum call stack size exceeded", tens of times per drag —
    // in both the producer and object forms, in this molstar (5.10). A one-off toggle while
    // idle is fine, which is why the debug SSAO toggle below is safe; a per-frame toggle
    // during streaming is not. And measured, msaa 'off' bought nothing anyway.
    //
    // Coarsening the representation geometry has no such problem and is the bigger lever
    // regardless: at 2737 atoms a cartoon's per-frame rebuild goes 17.5 ms -> 6.2 ms between
    // 'auto' and 'low', and the representation rebuild is ~92% of a streamed frame's cost.
    // So that is what we do while coordinates stream, and screen effects are left alone.

    /** Force ambient occlusion off (debug toggle). Safe because it is a one-off call made
     *  while idle — see the note above on why per-frame occlusion changes are not. */
    setOcclusionForcedOff(off: boolean) {
        this.occlusionForcedOff = off;
        this.plugin.canvas3d?.setProps((p: Canvas3DProps) => {
            (p.postprocessing.occlusion as any).name = off ? 'off' : 'on';
        });
    }

    /** Set the render resolution scale (1 = native; lower is a cheaper, softer image).
     *  Pixel scale lives on the canvas *context*, not canvas3d.props — set it there and
     *  sync so the framebuffers resize. */
    setPixelScale(scale: number) {
        const ctx: any = (this.plugin as any).canvas3dContext;
        if (!ctx) return;
        ctx.setProps({ pixelScale: scale });
        ctx.syncPixelScale?.();
        this.plugin.canvas3d?.requestDraw();
    }

    /** A camera-only interaction (rotate/zoom). Nothing to do now that screen effects are
     *  left alone — geometry is unchanged when only the view moves — but kept as the hook
     *  the camera subscription calls, so that wiring reads clearly. */
    ping() { /* intentionally empty; see the class note */ }

    /** Coordinates are streaming: coarsen the representation geometry, and restore it once
     *  they stop. This is the whole governor now (see the class note). */
    pingCoordinates() {
        this.lowerGeometry();
        if (this.geometryTimer !== null) clearTimeout(this.geometryTimer);
        this.geometryTimer = setTimeout(() => this.restoreGeometry(), QUALITY_RESTORE_MS);
    }

    private representationCells(): any[] {
        return Array.from(this.plugin.state.data.cells.values()).filter((c: any) =>
            c?.transform?.transformer &&
            String(c.transform.transformer.id).includes('representation-3d'));
    }

    private lowerGeometry() {
        let cells: any[] = [];
        try { cells = this.representationCells(); } catch { return; }
        if (!cells.length) return;
        // Only act on cells not already low, and record each one's own prior quality so it
        // is restored to what it was. Reading the live params (not trusting a latch) keeps
        // this correct even if a representation was rebuilt out from under us.
        const b = this.plugin.state.data.build();
        let any = false;
        for (const c of cells) {
            const q = c.transform.params?.type?.params?.quality ?? 'auto';
            if (q === 'low') continue;
            this.savedQuality.push([c.transform.ref, q]);
            b.to(c.transform.ref).update((o: any) => ({
                ...o, type: { ...o.type, params: { ...o.type.params, quality: 'low' } },
            }));
            any = true;
        }
        if (any) { this.geometryLowered = true; void b.commit(); }
    }

    private restoreGeometry() {
        this.geometryTimer = null;
        if (!this.geometryLowered) return;
        this.geometryLowered = false;
        const saved = this.savedQuality;
        this.savedQuality = [];
        if (!saved.length) return;
        // Re-resolve by ref: a representation can be rebuilt mid-drag (Python can replace
        // the whole set), and putting quality back on a cell that no longer exists throws.
        const live = new Set<string>();
        try { for (const c of this.representationCells()) live.add(c.transform.ref); } catch { return; }
        const b = this.plugin.state.data.build();
        let any = false;
        for (const [ref, quality] of saved) {
            if (!live.has(ref)) continue;
            any = true;
            b.to(ref).update((o: any) => ({
                ...o, type: { ...o.type, params: { ...o.type.params, quality } },
            }));
        }
        if (any) void b.commit();
    }

}

// -- performance instrumentation ------------------------------------------
//
// A live diagnostic for drag lag. The drag pipeline is: pointer move -> (frontend throttle)
// -> socket -> cctbx step -> push -> socket -> coalesce -> state commit -> representation
// rebuild -> draw. Lag can hide in any stage, and the honest way to find it is to measure
// the real app during a real drag rather than reason about a synthetic one.
//
// PerfMonitor times the stages it can see from here — frame arrival cadence (which reveals
// whether frames are even coming fast enough, i.e. whether the bottleneck is upstream in
// Python/network), how many arrivals coalesce away, the state-commit cost, and the draw
// rate — and shows them in a toggleable overlay. It can also record every sample for a
// capture, which Python reads back and writes to a file (see DesktopApp perf capture).

interface PerfSample {
    t: number;          // ms since capture start
    kind: string;       // 'delta' | 'full'
    gapMs: number;      // since the previous arrival — the effective incoming interval
    atoms: number;      // atoms in this frame (delta: only the moved ones)
    coalesced: number;  // arrivals dropped since the last commit
    commitMs: number;   // time in the state commit this frame triggered
    latencyMs: number;  // newest-arrival -> committed, the frontend's own contribution
}

class PerfMonitor {
    private hud: HTMLDivElement | null = null;
    private visible = false;
    private drawSub: { unsubscribe(): void } | null = null;

    // Rolling windows (kept short; these are rates, not history).
    private arrivals: number[] = [];   // arrival timestamps
    private draws: number[] = [];       // draw timestamps
    private commitMsWin: number[] = [];
    private gapMsWin: number[] = [];
    private latencyMsWin: number[] = [];

    private lastArrival = 0;
    private lastCommitMs = 0;
    private recvSinceCommit = 0;   // arrivals since the last commit -> coalesced count
    private totalRecv = 0;
    private totalCommits = 0;

    private capturing = false;
    private captureStart = 0;
    private captureBuf: PerfSample[] = [];

    constructor(private plugin: PluginContext) {}

    /** A coordinate frame arrived off the socket. */
    frameReceived(kind: string, atoms: number) {
        const now = performance.now();
        const gap = this.lastArrival ? now - this.lastArrival : 0;
        this.lastArrival = now;
        this.totalRecv++;
        this.recvSinceCommit++;
        this.arrivals.push(now);
        if (gap) this.gapMsWin.push(gap);
        this.trim();
        this.pendingArrivalKind = kind;
        this.pendingArrivalAtoms = atoms;
        this.pendingArrivalTime = now;
    }
    private pendingArrivalKind = 'full';
    private pendingArrivalAtoms = 0;
    private pendingArrivalTime = 0;

    /** Wrap a state commit: returns a function to call when it finishes. */
    beginCommit(): () => void {
        const t0 = performance.now();
        return () => {
            const ms = performance.now() - t0;
            this.lastCommitMs = ms;
            this.totalCommits++;
            this.commitMsWin.push(ms);
            const coalesced = Math.max(0, this.recvSinceCommit - 1);
            const latency = this.pendingArrivalTime ? performance.now() - this.pendingArrivalTime : 0;
            this.latencyMsWin.push(latency);
            if (this.capturing) {
                this.captureBuf.push({
                    t: +(performance.now() - this.captureStart).toFixed(1),
                    kind: this.pendingArrivalKind,
                    gapMs: +(this.gapMsWin[this.gapMsWin.length - 1] ?? 0).toFixed(2),
                    atoms: this.pendingArrivalAtoms,
                    coalesced,
                    commitMs: +ms.toFixed(2),
                    latencyMs: +latency.toFixed(2),
                });
            }
            this.recvSinceCommit = 0;
            this.trim();
        };
    }

    private ensureDrawSub() {
        if (this.drawSub || !this.plugin.canvas3d) return;
        this.drawSub = this.plugin.canvas3d.didDraw.subscribe(() => {
            this.draws.push(performance.now());
            this.trim();
        });
    }

    private trim() {
        const cutoff = performance.now() - 2000;   // a 2 s window
        for (const w of [this.arrivals, this.draws]) {
            while (w.length && w[0] < cutoff) w.shift();
        }
        for (const w of [this.commitMsWin, this.gapMsWin, this.latencyMsWin]) {
            while (w.length > 120) w.shift();
        }
    }

    private p(win: number[], q: number): number {
        if (!win.length) return 0;
        const s = [...win].sort((a, b) => a - b);
        return s[Math.min(s.length - 1, Math.floor(q * s.length))];
    }

    startCapture() {
        this.capturing = true;
        this.captureStart = performance.now();
        this.captureBuf = [];
    }

    /** Stop capturing and return the log as a JSON string (read by Python).
     *  Returns '' when no capture is running — a bare re-stop used to re-emit
     *  the previous capture's buffer under a fresh name (figfuzz l03). */
    stopCapture(): string {
        if (!this.capturing) return '';
        this.capturing = false;
        const canvas = this.plugin.canvas3d;
        const props: any = canvas ? canvas.props : {};
        const cv = document.querySelector('canvas') as HTMLCanvasElement | null;
        const samples = this.captureBuf;
        this.captureBuf = [];
        return JSON.stringify({
            meta: {
                samples: samples.length,
                canvas: cv ? `${cv.width}x${cv.height}` : 'n/a',
                devicePixelRatio: window.devicePixelRatio,
                pixelScale: (this.plugin as any).canvas3dContext?.props?.pixelScale,
                occlusion: props.postprocessing?.occlusion?.name,
                multiSample: props.multiSample?.mode,
                antialiasing: props.postprocessing?.antialiasing?.name,
            },
            samples,
        });
    }

    toggle() { this.setVisible(!this.visible); }

    setVisible(on: boolean) {
        this.visible = on;
        this.ensureDrawSub();
        if (on && !this.hud) this.mount();
        if (this.hud) this.hud.style.display = on ? 'block' : 'none';
    }

    private mount() {
        this.ensureDrawSub();
        const el = document.createElement('div');
        el.style.cssText = [
            'position:fixed', 'top:8px', 'left:8px', 'z-index:99999',
            'font:11px/1.45 ui-monospace,Menlo,monospace', 'color:#d7ffd7',
            'background:rgba(0,0,0,0.72)', 'padding:8px 10px', 'border-radius:6px',
            'white-space:pre', 'pointer-events:none', 'letter-spacing:0.2px',
        ].join(';');
        document.body.appendChild(el);
        this.hud = el;
        const tick = () => {
            if (this.hud && this.visible) this.hud.textContent = this.readout();
            setTimeout(tick, 250);
        };
        tick();
    }

    private readout(): string {
        const secs = (win: number[]) => {
            if (win.length < 2) return 0;
            return win.length / ((win[win.length - 1] - win[0]) / 1000);
        };
        const inFps = secs(this.arrivals);
        const drawFps = secs(this.draws);
        const canvas = this.plugin.canvas3d;
        const props: any = canvas ? canvas.props : {};
        const scale = (this.plugin as any).canvas3dContext?.props?.pixelScale ?? '?';
        const cv = document.querySelector('canvas') as HTMLCanvasElement | null;
        const cap = this.capturing ? `  ●REC ${this.captureBuf.length}` : '';
        return [
            `pxviewer perf${cap}`,
            `frames in   ${inFps.toFixed(0)}/s   gap ${this.p(this.gapMsWin, 0.5).toFixed(0)}ms (p95 ${this.p(this.gapMsWin, 0.95).toFixed(0)})`,
            `draws       ${drawFps.toFixed(0)}/s`,
            `commit      ${this.p(this.commitMsWin, 0.5).toFixed(1)}ms (p95 ${this.p(this.commitMsWin, 0.95).toFixed(1)})`,
            `fe latency  ${this.p(this.latencyMsWin, 0.5).toFixed(1)}ms (p95 ${this.p(this.latencyMsWin, 0.95).toFixed(1)})`,
            `recv/commit ${this.totalRecv}/${this.totalCommits}  (dropped ${this.totalRecv - this.totalCommits})`,
            `render      ${cv ? cv.width + 'x' + cv.height : '?'}  scale ${scale}`,
            `ssao ${props.postprocessing?.occlusion?.name ?? '?'}  msaa ${props.multiSample?.mode ?? '?'}`,
        ].join('\n');
    }
}

const perfByPlugin = new WeakMap<PluginContext, PerfMonitor>();

function perfMonitor(plugin: PluginContext): PerfMonitor {
    let m = perfByPlugin.get(plugin);
    if (!m) {
        m = new PerfMonitor(plugin);
        perfByPlugin.set(plugin, m);
    }
    return m;
}

// One per plugin: several live connections share the one canvas, so they must share the
// governor or they would fight over restoring it.
const qualityByPlugin = new WeakMap<PluginContext, InteractiveQuality>();

function interactiveQuality(plugin: PluginContext): InteractiveQuality {
    let q = qualityByPlugin.get(plugin);
    if (!q) {
        q = new InteractiveQuality(plugin);
        qualityByPlugin.set(plugin, q);
    }
    return q;
}

/**
 * Build an element loci for the given (sorted) positional atom indices. Looks
 * each index up per unit by binary search — O(selected·log), not a full scan of
 * every element — so it stays cheap for large structures.
 */
function lociFromElementIndices(structure: Structure, indices: number[]): StructureElement.Loci {
    const elements: { unit: Unit; indices: OrderedSet }[] = [];
    for (const unit of structure.units) {
        const us = unit.elements;
        const positions: number[] = [];
        for (let i = 0; i < indices.length; i++) {
            const pos = OrderedSet.indexOf(us, indices[i] as any);
            if (pos >= 0) positions.push(pos);
        }
        if (positions.length) {
            elements.push({ unit, indices: SortedArray.ofSortedArray(positions) });
        }
    }
    return StructureElement.Loci(structure, elements as any);
}

/** Decode a wire index-set: either explicit `{list}` or run-length `{runs}`. */
// -- wire index <-> mol* element index -----------------------------------
//
// The wire protocol addresses atoms positionally (row i of the topology's
// _atom_site == i_seq on the session). Mol* is free to reorder that table at
// parse — sortAtomSite buckets rows by (entity, asym, seq) — so element index
// is NOT the wire index on files that aren't already in that order (het
// blocks, out-of-order resseqs; 185 atoms moved on 1LNF). The topology writes
// _atom_site.id sequential in wire order (1..n), which Mol* preserves on
// atomicConformation.atomId, making the permutation recoverable.

interface AtomIdColumn {
    value(index: number): number;
}

/** Build the wire<->element permutation from the _atom_site.id column.
 *  A missing/duplicated/out-of-range id degrades to identity on the affected
 *  entries rather than silently folding atoms onto element 0. */
export function buildWireIndexMap(atomId: AtomIdColumn | null | undefined, nAtoms: number):
        { w2e: Int32Array; e2w: Int32Array; moved: number } {
    const w2e = new Int32Array(nAtoms).fill(-1);
    const e2w = new Int32Array(nAtoms).fill(-1);
    if (atomId) {
        for (let e = 0; e < nAtoms; e++) {
            const w = Number(atomId.value(e)) - 1;
            if (Number.isSafeInteger(w) && w >= 0 && w < nAtoms && w2e[w] === -1) {
                w2e[w] = e;
                e2w[e] = w;
            } else {
                e2w[e] = e;   // unresolvable entry: leave as identity
            }
        }
    }
    let moved = 0;
    for (let i = 0; i < nAtoms; i++) {
        if (w2e[i] === -1) w2e[i] = i;
        if (e2w[i] === -1) e2w[i] = i;
        if (e2w[i] !== i) moved++;
    }
    return { w2e, e2w, moved };
}

/** Map wire (positional / i_seq) indices through the permutation. Entries
 *  outside the map pass through unchanged — downstream bounds checks still
 *  see and reject them. */
export function mapWireIndex(index: number, map: Int32Array | null | undefined): number {
    return (map && index >= 0 && index < map.length && map[index] >= 0) ? map[index] : index;
}

export function mapWireIndices(indices: number[], map: Int32Array | null | undefined): number[] {
    if (!map) return indices;
    return indices.map((i) => mapWireIndex(i, map));
}

/** Reorder a per-atom scalar column by an index permutation: out[i] = src[perm[i]].
 *  Used to turn Mol*'s element-ordered conformation into wire order (perm = w2e)
 *  or wire-ordered streamed data into element order (perm = e2w). A null map
 *  passes the column through unchanged. */
export function permuteScalars(src: ArrayLike<number>, perm: Int32Array | null | undefined): Float32Array {
    if (!perm) return src instanceof Float32Array ? src : Float32Array.from(src);
    const out = new Float32Array(src.length);
    for (let i = 0, il = perm.length; i < il; i++) out[i] = src[perm[i]];
    return out;
}

/** The radiusMax a camera snapshot needs so its `radius` survives setState's
 *  clamp (radius is floored to radiusMax in the transition). A page that never
 *  fitted — bootstrap state, a saved-view restore still waiting on geometry —
 *  holds the 0.01 default, and any explicit radius collapses to a razor slab.
 *  Wanted radius wins the floor; a real fitted bound and the scene bound keep
 *  their claim, never shrink below 0.01. */
export function liftedRadiusMax(
    radius: number, currentRadiusMax: number, sceneRadius: number): number {
    return Math.max(
        Number.isFinite(radius) ? radius : 0,
        Number.isFinite(currentRadiusMax) ? currentRadiusMax : 0,
        Number.isFinite(sceneRadius) ? sceneRadius : 0,
        0.01);
}

/** "Geometry exists" gate for deferred camera restores. boundingSphere is only
 *  computed on a canvas commit/draw, which headless RAF throttling can delay
 *  indefinitely — while the representation nodes are already committed in the
 *  state tree. Gating on boundingSphere alone holds the restore for the whole
 *  15 s bound and lets a queued first-frame reset (fit to the still-empty
 *  bound, radius -> 0) stomp the replayed camera-set meanwhile. Either signal
 *  is enough to say the scene is real. */
export function sceneHasGeometry(boundingRadius: number | null | undefined,
                                 reprCount: number | null | undefined): boolean {
    return (boundingRadius ?? 0) > 0 || (reprCount ?? 0) > 0;
}

export function decodeIndexSet(enc: any, maxIndex: number): number[] | undefined {
    if (!enc || typeof enc !== 'object' || Array.isArray(enc)
            || !Number.isSafeInteger(maxIndex) || maxIndex < -1) return undefined;
    const hasList = enc.list !== undefined;
    const hasRuns = enc.runs !== undefined;
    if (hasList === hasRuns) return undefined;
    const validIndex = (value: any) => typeof value === 'number'
        && Number.isSafeInteger(value) && value >= 0 && value <= maxIndex;
    if (hasList) {
        if (!Array.isArray(enc.list) || enc.list.length > maxIndex + 1) {
            return undefined;
        }
        for (let i = 0; i < enc.list.length; i++) {
            if (!validIndex(enc.list[i])
                    || (i > 0 && enc.list[i] <= enc.list[i - 1])) return undefined;
        }
        return enc.list.slice();
    }
    if (!Array.isArray(enc.runs)) return undefined;
    const ranges: [number, number][] = [];
    let count = 0;
    let previousEnd = -1;
    for (const run of enc.runs) {
        if (!Array.isArray(run) || run.length !== 2
                || !validIndex(run[0]) || !validIndex(run[1])
                || run[0] > run[1] || run[0] <= previousEnd) {
            return undefined;
        }
        count += run[1] - run[0] + 1;
        if (count > maxIndex + 1) return undefined;
        previousEnd = run[1];
        ranges.push([run[0], run[1]]);
    }
    const out: number[] = [];
    for (const [start, end] of ranges) for (let i = start; i <= end; i++) out.push(i);
    return out;
}

// -- JSON control payloads ------------------------------------------------
//
// Python validates before sending, but this socket is still the public wire:
// malformed JSON must not coerce values, update Mol* partly, or leave queued
// state behind. These decoders return normalized objects or undefined.

const finiteNumber = (v: any): v is number => typeof v === 'number' && Number.isFinite(v);
const finiteVec = (v: any): v is number[] =>
    Array.isArray(v) && v.length === 3 && v.every(finiteNumber);
const atomIndex = (v: any, atomCount: number): v is number =>
    Number.isSafeInteger(v) && v >= 0 && v < atomCount;

export function decodeVolumeRef(ref: any): string | undefined {
    return typeof ref === 'string' && ref.length ? ref : undefined;
}

function decodeOpacity(value: any): number | undefined {
    return finiteNumber(value) && value >= 0 && value <= 1 ? value : undefined;
}

function decodeContourKind(value: any): 'relative' | 'absolute' | undefined {
    return value === undefined ? 'relative'
        : value === 'relative' || value === 'absolute' ? value : undefined;
}

export function decodeClipSlab(msg: any): Slab | undefined {
    if (!msg || typeof msg !== 'object' || Array.isArray(msg)) return undefined;
    const front = msg.front ?? 0;
    const back = msg.back ?? 1;
    if (!finiteNumber(front) || !finiteNumber(back)
            || front < 0 || back > 1 || front > back) return undefined;
    if (msg.radius !== undefined && msg.radius !== null
            && (!finiteNumber(msg.radius) || msg.radius <= 0)) return undefined;
    if (msg.center !== undefined && msg.center !== null && !finiteVec(msg.center)) {
        return undefined;
    }
    if (msg.depth !== undefined && msg.depth !== null
            && (!finiteNumber(msg.depth) || msg.depth <= 0)) return undefined;
    return {
        front, back,
        radius: msg.radius ?? null,
        center: msg.center ?? null,
        depth: msg.depth ?? null,
    };
}

export function decodeHotspotAnchors(msg: any):
    { anchors?: { yellow: number; orange: number; red: number };
      colors?: [number, number][] } | undefined {
    if (!msg || typeof msg !== 'object' || Array.isArray(msg)) return undefined;
    const out: { anchors?: { yellow: number; orange: number; red: number };
                 colors?: [number, number][] } = {};
    if (msg.anchors !== null && msg.anchors !== undefined) {
        const anchors = msg.anchors;
        if (!anchors || typeof anchors !== 'object' || Array.isArray(anchors)
                || Object.keys(anchors).some((key) => !['yellow', 'orange', 'red'].includes(key))) {
            return undefined;
        }
        const yellow = anchors.yellow, orange = anchors.orange, red = anchors.red;
        if (![yellow, orange, red].every((v) => finiteNumber(v) && v >= 0 && v <= 1)
                || yellow > orange || orange > red) {
            return undefined;
        }
        out.anchors = { yellow, orange, red };
    }
    if (msg.colors !== null && msg.colors !== undefined) {
        if (!Array.isArray(msg.colors)) return undefined;
        const colors: [number, number][] = [];
        for (const [i, item] of msg.colors.entries()) {
            if (!Array.isArray(item) || item.length !== 2
                    || !Number.isSafeInteger(item[0]) || item[0] < 0 || item[0] > 0xFFFFFF
                    || !finiteNumber(item[1]) || item[1] < 0 || item[1] > 1
                    || (i > 0 && item[1] < colors[i - 1][1])) return undefined;
            colors.push([item[0], item[1]]);
        }
        out.colors = colors;
    }
    return out;
}

export function decodeMarkersMessage(msg: any):
    { markers: { id: string; position: Vec3 }[]; radius: number } | undefined {
    if (!msg || !Array.isArray(msg.markers)
            || !finiteNumber(msg.radius) || msg.radius <= 0) return undefined;
    const seen = new Set<string>();
    const markers: { id: string; position: Vec3 }[] = [];
    for (const marker of msg.markers) {
        if (!marker || typeof marker !== 'object' || Array.isArray(marker)
                || typeof marker.id !== 'string' || !marker.id.length
                || seen.has(marker.id) || !finiteVec(marker.position)) return undefined;
        seen.add(marker.id);
        markers.push({ id: marker.id, position: Vec3.create(
            marker.position[0], marker.position[1], marker.position[2]) });
    }
    return { markers, radius: msg.radius };
}

const INTERACTION_KINDS = new Set([
    'unknown', 'ionic', 'pi-stacking', 'cation-pi', 'halogen-bond',
    'hydrogen-bond', 'weak-hydrogen-bond', 'hydrophobic',
    'metal-coordination', 'water-bridge', 'covalent',
]);

export function decodeInteractionContacts(contacts: any, atomCount: number):
    { kind: string; a: number; b: number; description?: string }[] | undefined {
    if (!Array.isArray(contacts)) return undefined;
    const out: { kind: string; a: number; b: number; description?: string }[] = [];
    const seen = new Set<string>();
    for (const c of contacts) {
        if (!c || typeof c !== 'object' || Array.isArray(c)
                || !INTERACTION_KINDS.has(c.kind)
                || !atomIndex(c.a, atomCount) || !atomIndex(c.b, atomCount)
                || c.a === c.b) return undefined;
        if (c.description !== undefined && typeof c.description !== 'string') return undefined;
        const a = Math.min(c.a, c.b), b = Math.max(c.a, c.b);
        const key = `${c.kind}:${a}:${b}`;
        if (seen.has(key)) continue;
        seen.add(key);
        const row = { kind: c.kind, a, b };
        if (c.description !== undefined) (row as any).description = c.description;
        out.push(row);
    }
    return out;
}

export function decodeClashPairs(pairs: any, atomCount: number):
    { a: number; b: number }[] | undefined {
    if (!Array.isArray(pairs)) return undefined;
    const out: { a: number; b: number }[] = [];
    const seen = new Set<string>();
    for (const p of pairs) {
        if (!p || typeof p !== 'object' || Array.isArray(p)
                || !atomIndex(p.a, atomCount) || !atomIndex(p.b, atomCount)
                || p.a === p.b) return undefined;
        const a = Math.min(p.a, p.b), b = Math.max(p.a, p.b);
        const key = `${a}:${b}`;
        if (seen.has(key)) continue;
        seen.add(key);
        out.push({ a, b });
    }
    return out;
}

export const LABEL_ATTACHMENTS = [
    'top-left', 'top-center', 'top-right', 'middle-right',
    'bottom-right', 'bottom-center', 'bottom-left', 'middle-left',
] as const;

export function decodePrimitiveCommand(msg: any, atomCount: number):
    { action: 'clear' } |
    { action: 'remove'; id: string } |
    { action: 'add'; id: string; kind: string; groups: number[][];
      options: { opacity?: number; label?: boolean; text?: string; size?: number;
                 attachment?: string; tether?: boolean; tetherLength?: number } } | undefined {
    if (!msg || typeof msg !== 'object' || Array.isArray(msg)) return undefined;
    if (msg.action === 'clear') return { action: 'clear' };
    if (msg.action === 'remove') {
        return typeof msg.id === 'string' && msg.id.length
            ? { action: 'remove', id: msg.id } : undefined;
    }
    if (msg.action !== 'add') return undefined;
    if (typeof msg.id !== 'string' || !msg.id.length
            || !Object.prototype.hasOwnProperty.call(MEASURE_ARITY, msg.kind)
            || !Array.isArray(msg.groups)
            || msg.groups.length !== MEASURE_ARITY[msg.kind]) return undefined;
    const groups: number[][] = [];
    for (const group of msg.groups) {
        if (!Array.isArray(group) || !group.length
                || !group.every((i) => atomIndex(i, atomCount))) return undefined;
        groups.push(group.slice());
    }
    const options: { opacity?: number; label?: boolean; text?: string; size?: number;
                     attachment?: string; tether?: boolean; tetherLength?: number } = {};
    const raw = msg.options;
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)
            || Object.keys(raw).some((key) =>
                !['opacity', 'label', 'text', 'size', 'attachment', 'tether', 'tetherLength']
                    .includes(key))) return undefined;
    if (raw.opacity !== undefined) {
        const opacity = decodeOpacity(raw.opacity);
        if (opacity === undefined) return undefined;
        options.opacity = opacity;
    }
    if (raw.label !== undefined) {
        if (typeof raw.label !== 'boolean') return undefined;
        options.label = raw.label;
    }
    if (raw.text !== undefined) {
        if (typeof raw.text !== 'string' || !raw.text.length) return undefined;
        options.text = raw.text;
    }
    if (raw.size !== undefined) {
        if (typeof raw.size !== 'number' || !Number.isFinite(raw.size)
                || raw.size <= 0) return undefined;
        options.size = raw.size;
    }
    if (raw.attachment !== undefined) {
        if (typeof raw.attachment !== 'string'
                || !(LABEL_ATTACHMENTS as readonly string[]).includes(raw.attachment))
            return undefined;
        options.attachment = raw.attachment;
    }
    if (raw.tether !== undefined) {
        if (typeof raw.tether !== 'boolean') return undefined;
        options.tether = raw.tether;
    }
    if (raw.tetherLength !== undefined) {
        if (typeof raw.tetherLength !== 'number' || !Number.isFinite(raw.tetherLength)
                || raw.tetherLength <= 0) return undefined;
        options.tetherLength = raw.tetherLength;
    }
    if (msg.kind === 'label' && options.text === undefined) return undefined;
    return { action: 'add', id: msg.id, kind: msg.kind, groups, options };
}

const vec3Rows = (value: any, points: number): number[][][] | undefined => {
    if (!Array.isArray(value)) return undefined;
    const rows: number[][][] = [];
    for (const row of value) {
        if (!Array.isArray(row) || row.length !== points
                || !row.every(finiteVec)) return undefined;
        rows.push(row.map((point) => point.slice()));
    }
    return rows;
};

export function decodeMarkupPrimitives(value: any): MarkupPrimitive[] | undefined {
    if (!Array.isArray(value)) return undefined;
    const out: MarkupPrimitive[] = [];
    for (const p of value) {
        if (!p || typeof p !== 'object' || Array.isArray(p)
                || !['vectors', 'dots', 'balls', 'triangles'].includes(p.kind)) {
            return undefined;
        }
        if (!Array.isArray(p.color) || p.color.length !== 3
                || !p.color.every((c: any) => Number.isSafeInteger(c) && c >= 0 && c <= 255)) {
            return undefined;
        }
        const prim: MarkupPrimitive = { kind: p.kind, color: p.color.slice() as any };
        if (p.width !== undefined && p.width !== null) {
            if (!finiteNumber(p.width) || p.width <= 0) return undefined;
            prim.width = p.width;
        }
        if (p.alpha !== undefined && p.alpha !== null) {
            const alpha = decodeOpacity(p.alpha);
            if (alpha === undefined) return undefined;
            prim.alpha = alpha;
        }
        if (p.off !== undefined) {
            if (typeof p.off !== 'boolean') return undefined;
            prim.off = p.off;
        }
        if (p.kind === 'vectors') {
            const segments = vec3Rows(p.segments, 2);
            if (!segments) return undefined;
            prim.segments = segments;
        } else if (p.kind === 'dots') {
            if (!Array.isArray(p.points) || !p.points.every(finiteVec)) return undefined;
            prim.points = p.points.map((point: number[]) => point.slice());
        } else if (p.kind === 'balls') {
            if (!Array.isArray(p.balls)) return undefined;
            prim.balls = [];
            for (const ball of p.balls) {
                if (!Array.isArray(ball) || ball.length !== 2 || !finiteVec(ball[0])
                        || !finiteNumber(ball[1]) || ball[1] <= 0) return undefined;
                prim.balls.push([ball[0].slice(), ball[1]]);
            }
        } else {
            const triangles = vec3Rows(p.triangles, 3);
            if (!triangles) return undefined;
            prim.triangles = triangles;
        }
        out.push(prim);
    }
    return out;
}

const CONTROL_KEYS = new Set(['__proto__', 'prototype', 'constructor']);
function safeJsonValue(value: any): boolean {
    if (typeof value === 'number') return Number.isFinite(value);
    if (value === null || typeof value === 'string' || typeof value === 'boolean') return true;
    if (Array.isArray(value)) return value.every(safeJsonValue);
    if (value && typeof value === 'object') {
        return Object.entries(value).every(([key, item]) =>
            !CONTROL_KEYS.has(key) && safeJsonValue(item));
    }
    return false;
}

const POST_PASSES = new Set([
    'occlusion', 'shadow', 'outline', 'dof', 'antialiasing',
    'sharpening', 'bloom', 'background',
]);
const BACKGROUND_VARIANTS = new Set([
    'off', 'skybox', 'image', 'horizontalGradient', 'radialGradient',
]);
const PERF_KEYS = new Set(['type', 'overlay', 'occlusionOff', 'pixelScale', 'post', 'illumination']);

const STRUCTURE_REPR_TYPES = new Set([
    'ball-and-stick', 'spacefill', 'cartoon', 'molecular-surface', 'carbohydrate',
]);
const REPR_KEYS = new Set([
    'id', 'type', 'color', 'colorValue', 'carbonColor', 'on', 'opacity',
    'params', 'attribute',
]);

export function decodeRepresentationSpecs(value: any, atomCount: number):
    any[] | undefined {
    if (!Array.isArray(value) || !Number.isSafeInteger(atomCount) || atomCount < 0) {
        return undefined;
    }
    const out: any[] = [];
    const seen = new Set<string>();
    for (const spec of value) {
        if (!spec || typeof spec !== 'object' || Array.isArray(spec)
                || Object.keys(spec).some((key) => !REPR_KEYS.has(key))
                || typeof spec.id !== 'string' || !spec.id.length
                || seen.has(spec.id)
                || !STRUCTURE_REPR_TYPES.has(spec.type)) return undefined;
        seen.add(spec.id);
        const decoded: any = { id: spec.id, type: spec.type };
        if (spec.color !== undefined) {
            if (typeof spec.color !== 'string' || !spec.color.length) return undefined;
            decoded.color = spec.color;
        }
        for (const key of ['colorValue', 'carbonColor'] as const) {
            if (spec[key] !== undefined) {
                if (typeof spec[key] !== 'string'
                        || decodeColor(spec[key]) === undefined) return undefined;
                decoded[key] = spec[key];
            }
        }
        if (spec.on !== undefined) {
            const indices = decodeIndexSet(spec.on, atomCount - 1);
            if (indices === undefined) return undefined;
            decoded.on = { list: indices };
        }
        if (spec.opacity !== undefined) {
            const opacity = decodeOpacity(spec.opacity);
            if (opacity === undefined) return undefined;
            decoded.opacity = opacity;
        }
        if (spec.params !== undefined) {
            if (!spec.params || typeof spec.params !== 'object' || Array.isArray(spec.params)
                    || !safeJsonValue(spec.params)) return undefined;
            decoded.params = spec.params;
        }
        if (spec.attribute !== undefined) {
            const attribute = spec.attribute;
            if (decoded.color !== 'attribute' || !attribute
                    || typeof attribute !== 'object' || Array.isArray(attribute)
                    || typeof attribute.name !== 'string' || !attribute.name.length
                    || typeof attribute.key !== 'string' || !attribute.key.length
                    || !Array.isArray(attribute.domain) || attribute.domain.length !== 2
                    || !attribute.domain.every(finiteNumber)
                    || !(attribute.domain[0] < attribute.domain[1])) return undefined;
            if (typeof attribute.palette === 'string') {
                if (!attribute.palette.length) return undefined;
            } else if (!Array.isArray(attribute.palette) || !attribute.palette.length
                    || !attribute.palette.every((c: any) => typeof c === 'string'
                        && decodeColor(c) !== undefined)) return undefined;
            const normalized: any = {
                name: attribute.name,
                key: attribute.key,
                domain: attribute.domain.slice(),
                palette: attribute.palette,
            };
            if (attribute.resolved !== undefined) {
                if (!(attribute.resolved instanceof Float32Array)
                        || attribute.resolved.length !== atomCount) return undefined;
                normalized.resolved = attribute.resolved;
            }
            decoded.attribute = normalized;
        } else if (decoded.color === 'attribute') {
            return undefined;
        }
        out.push(decoded);
    }
    return out;
}

export function decodePerfPrefs(msg: any): Record<string, any> | undefined {
    if (!msg || typeof msg !== 'object' || Array.isArray(msg)
            || Object.keys(msg).some((key) => !PERF_KEYS.has(key))) return undefined;
    const prefs: Record<string, any> = {};
    for (const key of ['overlay', 'occlusionOff'] as const) {
        if (msg[key] !== undefined) {
            if (typeof msg[key] !== 'boolean') return undefined;
            prefs[key] = msg[key];
        }
    }
    if (msg.pixelScale !== undefined) {
        if (!finiteNumber(msg.pixelScale) || msg.pixelScale <= 0) return undefined;
        prefs.pixelScale = msg.pixelScale;
    }
    if (msg.post !== undefined) {
        if (!msg.post || typeof msg.post !== 'object' || Array.isArray(msg.post)
                || !safeJsonValue(msg.post)
                || Object.keys(msg.post).some((key) => !POST_PASSES.has(key))) {
            return undefined;
        }
        const post: Record<string, any> = {};
        for (const [key, value] of Object.entries(msg.post)) {
            const def = (PostprocessingParams as any)[key];
            if (def?.type === 'mapped') {
                const validName = (name: any) => typeof name === 'string' && !!def.map(name);
                if (typeof value === 'string') {
                    if (!validName(value)) return undefined;
                    post[key] = value;
                } else if (value && typeof value === 'object' && !Array.isArray(value)) {
                    const name = (value as any).name;
                    const params = (value as any).params;
                    if (Object.keys(value).some((field) => !['name', 'params'].includes(field))
                            || (name !== undefined && !validName(name))
                            || (params !== undefined && (!params || typeof params !== 'object'
                                || Array.isArray(params)))) return undefined;
                    post[key] = { ...(value as object) };
                } else return undefined;
            } else {
                const variant = (value as any)?.variant;
                const name = variant?.name;
                const params = variant?.params;
                if (!value || typeof value !== 'object' || Array.isArray(value)
                        || Object.keys(value).length !== 1
                        || !variant || typeof variant !== 'object' || Array.isArray(variant)
                        || Object.keys(variant).some((field) => !['name', 'params'].includes(field))
                        || (name !== undefined && (typeof name !== 'string'
                            || !BACKGROUND_VARIANTS.has(name)))
                        || (params !== undefined && (!params || typeof params !== 'object'
                            || Array.isArray(params)))) return undefined;
                post[key] = { variant: { ...(variant as object) } };
            }
        }
        prefs.post = post;
    }
    if (msg.illumination !== undefined) {
        const illumination = msg.illumination;
        if (typeof illumination === 'boolean') prefs.illumination = illumination;
        else if (illumination && typeof illumination === 'object'
                && !Array.isArray(illumination) && safeJsonValue(illumination)) {
            prefs.illumination = { ...(illumination as object) };
        } else return undefined;
    }
    return prefs;
}

const TAG_TOPOLOGY = 0;
const TAG_FRAME = 1;
const TAG_ATTRIBUTE = 2;
const TAG_DOTS = 3;
const TAG_MAP = 4;
const TAG_FRAME_DELTA = 5;  // only the atoms that moved; see LiveViewer.updateDelta
const TAG_HOTSPOT_VOLUME = 6;  // a validation-severity cloud; see LiveViewer.setHotspotVolume
const TAG_LOCALRES = 7;  // primary map surface colored by a second grid; see LiveViewer.setLocalresSurface
type LocalresPayload = NonNullable<ReturnType<typeof decodeLocalresPayload>>;

function hasWireBytes(buffer: ArrayBuffer, offset: number, bytes: number): boolean {
    return buffer instanceof ArrayBuffer && Number.isSafeInteger(offset)
        && Number.isSafeInteger(bytes) && offset >= 0 && bytes >= 0
        && offset <= buffer.byteLength && bytes <= buffer.byteLength - offset;
}

function finiteArray(values: ArrayLike<number>): boolean {
    for (let i = 0; i < values.length; i++) if (!Number.isFinite(values[i])) return false;
    return true;
}

function validDelta(indices: Uint32Array, xyz: Float32Array, atomCount: number): boolean {
    if (!(indices instanceof Uint32Array) || !(xyz instanceof Float32Array)
            || xyz.length !== indices.length * 3 || !finiteArray(xyz)) return false;
    for (let i = 0; i < indices.length; i++) if (indices[i] >= atomCount) return false;
    return true;
}

function finiteVec3(dv: DataView, offset: number): Vec3 | undefined {
    if (!hasWireBytes(dv.buffer as ArrayBuffer, offset, 12)) return undefined;
    const value = Vec3.create(
        dv.getFloat32(offset, true), dv.getFloat32(offset + 4, true),
        dv.getFloat32(offset + 8, true));
    return Number.isFinite(value[0]) && Number.isFinite(value[1])
        && Number.isFinite(value[2]) ? value : undefined;
}

/** The message tag, or undefined for a short/unknown binary envelope. */
export function decodeLiveTag(buffer: ArrayBuffer): number | undefined {
    if (!hasWireBytes(buffer, 0, 4)) return undefined;
    const tag = new DataView(buffer).getUint32(0, true);
    return tag <= TAG_LOCALRES ? tag : undefined;
}

/** `[u32 tag][u32 frameIndex][f32 * 3N]` -> interleaved coordinates. */
export function decodeLiveFullFrame(buffer: ArrayBuffer): Float32Array | undefined {
    if (decodeLiveTag(buffer) !== TAG_FRAME || !hasWireBytes(buffer, 8, 0)
            || (buffer.byteLength - 8) % 12 !== 0 || buffer.byteLength === 8) {
        return undefined;
    }
    const coords = new Float32Array(buffer, 8, (buffer.byteLength - 8) / 4);
    return finiteArray(coords) ? coords : undefined;
}

/** `[u32 tag][u32 frameIndex][u32 n][u32 * n indices][f32 * 3n]`. */
export function decodeLiveDeltaFrame(
    buffer: ArrayBuffer, maxIndex?: number,
): { indices: Uint32Array; xyz: Float32Array } | undefined {
    if (decodeLiveTag(buffer) !== TAG_FRAME_DELTA || !hasWireBytes(buffer, 8, 4)) {
        return undefined;
    }
    const dv = new DataView(buffer);
    const n = dv.getUint32(8, true);
    const xyzOffset = 12 + n * 4;
    if (!hasWireBytes(buffer, 12, n * 4)
            || !hasWireBytes(buffer, xyzOffset, n * 12)
            || xyzOffset + n * 12 !== buffer.byteLength) return undefined;
    const indices = new Uint32Array(buffer, 12, n);
    const xyz = new Float32Array(buffer, xyzOffset, n * 3);
    if (!finiteArray(xyz)) return undefined;
    if (maxIndex !== undefined) {
        if (!Number.isSafeInteger(maxIndex) || maxIndex < 0) return undefined;
        for (let i = 0; i < indices.length; i++) if (indices[i] > maxIndex) return undefined;
    }
    return { indices, xyz };
}

/** `[u32 tag][u32 keyLen][utf-8 key][pad to 4][f32 * N]`. */
export function decodeLiveAttribute(
    buffer: ArrayBuffer,
): { key: string; values: Float32Array } | undefined {
    if (decodeLiveTag(buffer) !== TAG_ATTRIBUTE || !hasWireBytes(buffer, 4, 4)) {
        return undefined;
    }
    const keyLen = new DataView(buffer).getUint32(4, true);
    if (keyLen === 0 || !hasWireBytes(buffer, 8, keyLen)) return undefined;
    const valuesOffset = 8 + keyLen + ((4 - (keyLen % 4)) % 4);
    if (!hasWireBytes(buffer, valuesOffset, 0)
            || (buffer.byteLength - valuesOffset) % 4 !== 0) return undefined;
    try {
        const key = new TextDecoder('utf-8', { fatal: true }).decode(
            new Uint8Array(buffer, 8, keyLen));
        if (!key.length) return undefined;
        return {
            key,
            values: new Float32Array(
                buffer, valuesOffset, (buffer.byteLength - valuesOffset) / 4),
        };
    } catch {
        return undefined;
    }
}

/** `[u32 channel][u32 n][n * (6 f32 + u32 rgb)]` starting at `offset`. */
export function decodeProbeDots(buffer: ArrayBuffer, offset: number) {
    if (!hasWireBytes(buffer, offset, 8)) return undefined;
    const dv = new DataView(buffer);
    const channel = dv.getUint32(offset, true);
    const n = dv.getUint32(offset + 4, true);
    const dataOffset = offset + 8;
    if (!hasWireBytes(buffer, dataOffset, n * 28)
            || dataOffset + n * 28 !== buffer.byteLength) return undefined;
    const locs = new Float32Array(n * 3);
    const rgb = new Uint32Array(n);
    const spikeStart: number[] = [];
    const spikeEnd: number[] = [];
    const spikeRgb: number[] = [];
    let p = dataOffset;
    for (let i = 0; i < n; i++) {
        const lx = dv.getFloat32(p, true), ly = dv.getFloat32(p + 4, true), lz = dv.getFloat32(p + 8, true);
        const sx = dv.getFloat32(p + 12, true), sy = dv.getFloat32(p + 16, true), sz = dv.getFloat32(p + 20, true);
        if (![lx, ly, lz, sx, sy, sz].every(Number.isFinite)) return undefined;
        const c = dv.getUint32(p + 24, true);
        p += 28;
        locs[i * 3] = lx; locs[i * 3 + 1] = ly; locs[i * 3 + 2] = lz;
        rgb[i] = c;
        if (lx !== sx || ly !== sy || lz !== sz) {
            spikeStart.push(lx, ly, lz); spikeEnd.push(sx, sy, sz); spikeRgb.push(c);
        }
    }
    return { channel, locs, rgb, spikeStart, spikeEnd, spikeRgb };
}

/** The shared `[i32 nx,ny,nz][affine][f32 grid]` block, with its end offset. */
export function decodeAffineGrid(buffer: ArrayBuffer, offset: number) {
    if (!hasWireBytes(buffer, offset, 60)) return undefined;
    const dv = new DataView(buffer);
    const nx = dv.getInt32(offset, true);
    const ny = dv.getInt32(offset + 4, true);
    const nz = dv.getInt32(offset + 8, true);
    if (nx <= 0 || ny <= 0 || nz <= 0) return undefined;
    const count = nx * ny * nz;
    const origin = finiteVec3(dv, offset + 12);
    const stepX = finiteVec3(dv, offset + 24);
    const stepY = finiteVec3(dv, offset + 36);
    const stepZ = finiteVec3(dv, offset + 48);
    const dataOffset = offset + 60;
    if (!origin || !stepX || !stepY || !stepZ
            || !Vec3.magnitude(stepX) || !Vec3.magnitude(stepY) || !Vec3.magnitude(stepZ)
            || !hasWireBytes(buffer, dataOffset, count * 4)) return undefined;
    const values = new Float32Array(buffer, dataOffset, count).slice();
    return {
        grid: { nx, ny, nz, origin, stepX, stepY, stepZ, values },
        nextOffset: dataOffset + count * 4,
    };
}

/** `[u32 flags][f32 level]<affine-grid>` starting at `offset`. */
export function decodeMapBox(buffer: ArrayBuffer, offset: number) {
    if (!hasWireBytes(buffer, offset, 8)) return undefined;
    const dv = new DataView(buffer);
    const flags = dv.getUint32(offset, true);
    const level = dv.getFloat32(offset + 4, true);
    if ((flags & ~1) !== 0 || !Number.isFinite(level) || level <= 0) return undefined;
    const decoded = decodeAffineGrid(buffer, offset + 8);
    if (!decoded || decoded.nextOffset !== buffer.byteLength) return undefined;
    return { flags, level, ...decoded.grid };
}

/** `[f32 cutFrac][f32 stepsPerCell]<affine-grid>` starting at `offset`. */
export function decodeHotspotVolume(buffer: ArrayBuffer, offset: number) {
    if (!hasWireBytes(buffer, offset, 8)) return undefined;
    const dv = new DataView(buffer);
    const cutFrac = dv.getFloat32(offset, true);
    const stepsPerCell = dv.getFloat32(offset + 4, true);
    if (!Number.isFinite(cutFrac) || cutFrac < 0 || cutFrac > 1
            || !Number.isFinite(stepsPerCell) || stepsPerCell <= 0) return undefined;
    const decoded = decodeAffineGrid(buffer, offset + 8);
    if (!decoded || decoded.nextOffset !== buffer.byteLength) return undefined;
    return { cutFrac, stepsPerCell, ...decoded.grid };
}

/** `[f32 iso][f32 lo,hi][u32 nColors][colors]<grid A><grid B>`. */
export function decodeLocalresPayload(buffer: ArrayBuffer, offset: number) {
    if (!hasWireBytes(buffer, offset, 16)) return undefined;
    const dv = new DataView(buffer);
    const isoLevel = dv.getFloat32(offset, true);
    const lo = dv.getFloat32(offset + 4, true);
    const hi = dv.getFloat32(offset + 8, true);
    const nColors = dv.getUint32(offset + 12, true);
    if (!Number.isFinite(isoLevel) || !Number.isFinite(lo) || !Number.isFinite(hi)
            || lo >= hi || !hasWireBytes(buffer, offset + 16, nColors * 4)) {
        return undefined;
    }
    let p = offset + 16;
    const palette: Color[] = [];
    for (let i = 0; i < nColors; i++) {
        const rgb = dv.getUint32(p, true);
        if (rgb > 0xffffff) return undefined;
        palette.push(Color(rgb));
        p += 4;
    }
    const decodedA = decodeAffineGrid(buffer, p);
    if (!decodedA) return undefined;
    const decodedB = decodeAffineGrid(buffer, decodedA.nextOffset);
    if (!decodedB || decodedB.nextOffset !== buffer.byteLength) return undefined;
    const A = decodedA.grid, B = decodedB.grid;
    if (A.nx !== B.nx || A.ny !== B.ny || A.nz !== B.nz) return undefined;
    const close = (a: Vec3, b: Vec3) => a.every(
        (v, i) => Math.abs(v - b[i]) <= 1e-5 * (1 + Math.abs(v) + Math.abs(b[i])));
    if (!close(A.origin, B.origin) || !close(A.stepX, B.stepX)
            || !close(A.stepY, B.stepY) || !close(A.stepZ, B.stepZ)) return undefined;
    return { isoLevel, lo, hi, palette, A, B };
}

// Dot channels >= this are validation markers (drawn large); must match
// pxviewer.validation.CHANNEL_BASE.
const VALIDATION_CHANNEL_BASE = 10;

const CLASH_COLOR = 0xee2222; // red — reads as "bad contact"
const NONBONDED_COLOR = 0x8fa8bd; // muted steel — "near", never "bond"

/** Smallest gap between tug targets sent upstream. cctbx needs ~10 ms a frame, and
 *  asking faster only queues stale pointer positions. */
const TUG_MIN_INTERVAL_MS = 16;

/** Contour level step per wheel notch, and the ceiling shared with the controls. */
const ISO_WHEEL_STEP = 0.1;
const ISO_MAX_SIGMA = 100;

/** Put the mouse where a crystallographer's hands already expect it — Coot's layout.
 *
 *  Coot gives the bare wheel to the contour level, because in map work that is the most
 *  adjusted control there is, and zoom to a right-drag. Mol* does the opposite: the
 *  wheel zooms, the right button pans, and dragZoom is not bound at all. So taking the
 *  wheel for contouring is not a swap — zoom has to be given somewhere to live first,
 *  or it simply disappears.
 *
 *      left drag        rotate        (Mol* and Coot agree)
 *      ctrl + left      pan           (Mol* and Coot agree)
 *      right drag       zoom          (Coot; was pan in Mol*)
 *      wheel            contour       (Coot; was zoom in Mol*)
 *      ctrl + wheel     zoom          (ours: see below)
 *
 *  ctrl+wheel is the one thing here Coot does not have. On a laptop trackpad a
 *  right-drag is a two-finger click and drag, which is a poor home for the one control
 *  you cannot work without — so zoom keeps a scroll binding as well.
 */
async function applyCootBindings(plugin: PluginContext) {
    await plugin.canvas3dInitialized;
    if (!plugin.canvas3d) return;
    const { Binding } = await import('molstar/lib/mol-util/binding');
    const { ButtonsType, ModifiersKeys } = await import('molstar/lib/mol-util/input/input-observer');
    const trigger = Binding.Trigger;
    // setAttribs, not setProps: bindings live in the trackball's *attribs*
    // (DefaultTrackballControlsAttribs), and are not among its params — so setProps
    // cannot reach them and quietly does nothing.
    // No auto-adjusted zoom bounds. Mol* re-derives the trackball's min/maxDistance
    // from the *visible* bounding sphere whenever a scene commit requests a camera
    // reset -- and a commit that momentarily has nothing visible (mid-reload, or
    // while a color-by surface is being built after its plain contour was parked)
    // latches maxDistance at the empty-scene floor of 20 A without ever resetting
    // the camera, leaving zoom-out walled there for the rest of the session. Our
    // scenes are molecular scale and the app does its own framing, so the static
    // defaults (0.01 .. 1e150) are the honest bounds.
    plugin.canvas3d.setProps({
        trackball: { autoAdjustMinMaxDistance: { name: 'off', params: {} } },
    } as any);
    plugin.canvas3d.setAttribs({
        trackball: {
            bindings: {
                // Pan loses the right button but keeps ctrl+left, which is Coot's anyway.
                dragPan: Binding(
                    [trigger(ButtonsType.Flag.Primary, ModifiersKeys.create({ control: true }))],
                    'Pan', 'Drag using ${triggers}'),
                dragZoom: Binding(
                    [trigger(ButtonsType.Flag.Secondary, ModifiersKeys.create())],
                    'Zoom', 'Drag using ${triggers}'),
                // The wheel is the contour level now (taken in connectLive, before Mol*
                // sees it); zoom keeps ctrl+wheel, which is what a trackpad has.
                scrollZoom: Binding(
                    [trigger(ButtonsType.Flag.Auxilary, ModifiersKeys.create({ control: true }))],
                    'Zoom', 'Scroll using ${triggers}'),
            },
        },
    } as any);
}

// -- clipping ------------------------------------------------------------
//
// A front/rear slab, per representation — so the density can be cut open while the
// model inside it stays whole, which a camera-wide slab could never do.
//
// Mol*'s clip planes are model-space (the shader tests vModelPosition), so a slab that
// stays square to the view has to be re-aimed whenever the camera moves. That costs a
// fraction of a millisecond per representation, which fits inside a frame, so it can
// simply follow the camera the way a viewer's clipping is expected to.

export interface Slab {
    /** front/back are in [0, 1] across the scene's depth. front=0/back=1 clips nothing;
     *  when the two meet, everything is clipped and the object disappears. */
    front: number;
    back: number;
    /** Angstrom around the view center; null draws the whole thing. A crystallographic
     *  map fills the unit cell, and contouring all of it buries the model in density —
     *  which is what Coot's map radius exists to stop. */
    radius?: number | null;
    /** Where the radius sphere sits, in Angstrom coordinates. Absent: the camera's
     *  current target — right for the pane's manual controls, which the user drives
     *  with the view already where they want it. A caller clipping around something it
     *  just told the camera to fly to must pass the point instead: the clip applies
     *  immediately while the camera is still mid-animation, so sampling the target here
     *  would center the sphere on wherever the view used to be and clip out the very
     *  thing being framed. */
    center?: number[] | null;
    /** The camera depth slab to (re)establish alongside the objects, as a bounding
     *  radius in Angstrom — the selection's view-axis half-extent, which orient()
     *  parks on the camera's near/far planes when it clips. Carried on re-apply so a
     *  lifted clip comes back as the same view it left, depth cut included. */
    depth?: number | null;
}

const SLAB_OPEN: Slab = { front: 0, back: 1, radius: null };

const slabIsOpen = (s: Slab) =>
    s.front <= 0 && s.back >= 1 && (s.radius === null || s.radius === undefined);

/** A clip plane discarding everything on the far side of `at` along `normal`. */
function clipPlane(normal: Vec3, at: Vec3) {
    // A plane's normal is +y turned by `rotation`, so supply the axis/angle taking +y
    // onto the normal we want.
    const y = Vec3.create(0, 1, 0);
    const axis = Vec3.cross(Vec3(), y, normal);
    const len = Vec3.magnitude(axis);
    const dot = Vec3.dot(y, normal);
    let angle: number;
    if (len < 1e-6) {
        Vec3.set(axis, 1, 0, 0);
        angle = dot > 0 ? 0 : 180;  // parallel or antiparallel to +y
    } else {
        Vec3.normalize(axis, axis);
        angle = (Math.atan2(len, dot) * 180) / Math.PI;
    }
    return {
        type: 'plane', invert: false, position: Vec3.clone(at),
        rotation: { axis, angle }, scale: Vec3.create(1, 1, 1), transform: Mat4.identity(),
    };
}

/** A sphere keeping only what is within `radius` of the view center.
 *
 *  `invert` because the shader discards where the signed distance is negative — which
 *  for a sphere is its inside — and we want the opposite. `scale` is twice the radius:
 *  the shader halves it (getSignedDistance passes scale * 0.5 as the size).
 */
function clipRadius(center: Vec3, radius: number) {
    return {
        type: 'sphere', invert: true, position: Vec3.clone(center),
        rotation: { axis: Vec3.create(1, 0, 0), angle: 0 },
        scale: Vec3.create(radius * 2, radius * 2, radius * 2), transform: Mat4.identity(),
    };
}

/** The clip params for a slab, aimed down the current view direction. */
function slabClip(plugin: PluginContext, slab: Slab) {
    if (slabIsOpen(slab)) return { variant: 'pixel', objects: [] };  // no shader cost
    const camera = plugin.canvas3d?.camera;
    if (!camera) return { variant: 'pixel', objects: [] };
    const dir = Vec3.sub(Vec3(), camera.state.target, camera.state.position);
    // A degenerate eye (position == target) would normalize to NaN and hand the
    // shader NaN clip objects — fall back to a fixed axis rather than poison it.
    if (Vec3.magnitude(dir) < 1e-9) Vec3.set(dir, 0, 0, 1);
    else Vec3.normalize(dir, dir);
    const extent = plugin.canvas3d?.boundingSphere.radius || 50;
    // Handles span the scene's depth: 0 is the near edge, 1 the far edge.
    const at = (t: number) =>
        Vec3.scaleAndAdd(Vec3(), camera.state.target, dir, (t * 2 - 1) * extent);
    const objects: any[] = [];
    if (!(slab.front <= 0 && slab.back >= 1)) {
        objects.push(clipPlane(Vec3.negate(Vec3(), dir), at(slab.front)));  // drop nearer
        objects.push(clipPlane(dir, at(slab.back)));                        // drop further
    }
    if (slab.radius !== null && slab.radius !== undefined && slab.radius > 0) {
        // An explicit center wins; otherwise what the camera is looking at, so the
        // pane's manual radius follows the view like Coot's.
        const center = (slab.center && slab.center.length === 3)
            ? Vec3.create(slab.center[0], slab.center[1], slab.center[2])
            : camera.state.target;
        objects.push(clipRadius(center, slab.radius));
    }
    return { variant: 'pixel', objects };
}

/** Apply a slab to a state cell whose params carry geometry `clip`. */
async function applySlabTo(plugin: PluginContext, ref: string, slab: Slab) {
    const clip = slabClip(plugin, slab);
    await plugin.state.data.build().to(ref).update((old: any) => {
        // Components sit alongside representations and have no clip to set.
        if (!old?.type?.params || !('clip' in old.type.params)) return;
        // A fresh params object: Mol*'s createOrUpdate can skip an update whose
        // incoming props are identity-equal to the stored ones, which is what an
        // in-place mutation of `old` produces -- the clip then exists in the
        // state tree but never reaches the drawn render objects.
        return { ...old, type: { ...old.type, params: { ...old.type.params, clip } } };
    }).commit();
}

const STYLE_VISUALS: Record<string, string[]> = {
    surface: ['solid'],
    mesh: ['wireframe'],        // chickenwire — the crystallographer's map "mesh" (edges only)
    wireframe: ['wireframe'],   // legacy alias for 'mesh'
};

/** Update one representation cell's params in place — no scene rebuild, so this is cheap
 *  enough to drive from a slider being dragged.
 *
 *  Per contour, not per map. A difference map's two contours each have a row of their
 *  own in the object panel and a pane of their own, so style and opacity belong to the
 *  contour the user is editing; only what is genuinely one map (which part of the box is
 *  drawn, and at what sampling) is still shared.
 */
async function updateReprCell(plugin: PluginContext, cell: any, mutate: (old: any) => void) {
    if (!cell) return;
    await plugin.state.data.build().to(cell.transform.ref).update(mutate).commit();
}

function styleMutation(style: string) {
    const visuals = STYLE_VISUALS[style.toLowerCase()];
    if (!visuals) {
        console.warn('Unknown volume style:', style);
        return undefined;
    }
    return (old: any) => old.type?.name === 'isosurface'
        ? { ...old, type: { ...old.type, params: { ...old.type.params, visuals } } }
        : old;
}

const opacityMutation = (opacity: number) => (old: any) => old.type?.name === 'isosurface'
    ? { ...old, type: { ...old.type, params: { ...old.type.params, alpha: opacity } } }
    : old;

async function setVolumeStyle(plugin: PluginContext, ref: string, style: string) {
    if (!decodeVolumeRef(ref) || typeof style !== 'string'
            || !STYLE_VISUALS[style.toLowerCase()]) return;
    const mutate = styleMutation(style);
    if (mutate) await updateReprCell(plugin, await findVolumeReprCell(plugin, ref), mutate);
}

async function setVolumeNegativeStyle(plugin: PluginContext, ref: string, style: string) {
    if (!decodeVolumeRef(ref) || typeof style !== 'string'
            || !STYLE_VISUALS[style.toLowerCase()]) return;
    const mutate = styleMutation(style);
    if (mutate) {
        await updateReprCell(plugin, await awaitVolumeNegativeReprCell(plugin, ref), mutate);
    }
}

async function setVolumeNegativeOpacity(plugin: PluginContext, ref: string, opacity: number) {
    if (!decodeVolumeRef(ref) || decodeOpacity(opacity) === undefined) return;
    await updateReprCell(plugin, await awaitVolumeNegativeReprCell(plugin, ref),
                         opacityMutation(opacity));
}

/** Per-map state for the negative contour, held here because the level also moves from
 *  the scroll wheel (which knows only the map it is over, not what the panel has set).
 *
 *  `negativeIsoOverride` holds a *magnitude*: present means the negative contour has been
 *  detached and sits at minus that, absent means it mirrors the positive level — which is
 *  the default, and what "contour at 3 sigma" classically means for a difference map.
 *  `negativeHidden` is the same idea for visibility: half a difference map is a legitimate
 *  thing to want on screen, so hiding the red one must survive the map being toggled.
 *  Both are re-asserted by the desktop after a scene reload; these copies serve the
 *  viewer-side changes in between.
 */
const negativeIsoOverride = new Map<string, number>();
const negativeHidden = new Set<string>();

/** How many contour levels have actually been drawn. A slider drag sends one per step;
 *  this counts the ones the viewer paid for, which is the whole question when the
 *  complaint is that a map takes minutes to reach the level you let go at. Read as
 *  `window.__isoApplied` (see the harness hooks). */
let isoApplied = 0;

function isoParams(v: number, kind?: string) {
    return (old: any) => {
        if (old.type?.name !== 'isosurface') return old;
        const isoValue = kind === 'absolute'
            ? { kind: 'absolute', absoluteValue: v }
            : { kind: 'relative', relativeValue: v };
        // Fresh objects down to the changed leaf: Mol* can skip an update whose
        // incoming params are identity-equal to the stored ones, which is what an
        // in-place mutation produces — the change then sits in the state tree but
        // never reaches the drawn render objects (see applySlabTo).
        return { ...old, type: { ...old.type, params: { ...old.type.params, isoValue } } };
    };
}

/** Contour level, in sigma. Mol* does the sigma scaling, so the value means the same
 *  thing for any map — which is why a fixed slider range works.
 *
 *  A difference map's second contour follows at the negative of it, unless it has been
 *  given a level of its own (see setVolumeNegativeIso).
 *
 *  kind='absolute' carries density values, not sigma — a boxed (carved) grid cannot
 *  take a sigma, since its own statistics are not the map's. negative_value then
 *  spells the second contour out: -(absolute positive) is not mean - n*sigma. The
 *  sender has already folded any detached negative level into it, so it wins over
 *  the local override.
 */
async function setVolumeIso(plugin: PluginContext, ref: string, value: number,
                            kind?: string, negativeValue?: number) {
    if (!decodeVolumeRef(ref) || !finiteNumber(value)
            || decodeContourKind(kind) === undefined
            || (negativeValue !== undefined && !finiteNumber(negativeValue))) return;
    const repr = await findVolumeReprCell(plugin, ref);
    if (!repr) return;
    isoApplied += 1;
    const build = plugin.state.data.build().to(repr.transform.ref).update(isoParams(value, kind));
    const negative = findVolumeNegativeReprCell(plugin, ref);
    if (negative) {
        const v = kind === 'absolute'
            ? (negativeValue ?? -value)
            : -(negativeIsoOverride.get(ref) ?? value);
        build.to(negative.transform.ref).update(isoParams(v, kind));
    }
    await build.commit();
}

/** Give a difference map's negative contour its own level (a magnitude in sigma), or
 *  `null` to put it back to mirroring the positive one.
 *
 *  The two features a difference map shows are not obliged to be equally strong, and one
 *  knob driving both at once means a level that reads the green well over-contours the
 *  red, or the reverse. */
async function setVolumeNegativeIso(plugin: PluginContext, ref: string,
                                    value: number | null, kind?: string) {
    const contourKind = decodeContourKind(kind);
    if (!decodeVolumeRef(ref) || contourKind === undefined
            || (value !== null && (!finiteNumber(value)
                || (contourKind === 'relative' && value < 0)))) return;
    if (contourKind === 'absolute') {
        // A boxed grid's contour arrives as a density value, not a magnitude —
        // the sender owns the semantics, so no local override is kept.
        negativeIsoOverride.delete(ref);
        if (value === null) return;
        const negative = await awaitVolumeNegativeReprCell(plugin, ref);
        if (!negative) return;
        await plugin.state.data.build().to(negative.transform.ref)
            .update(isoParams(value, 'absolute')).commit();
        return;
    }
    if (value === null) negativeIsoOverride.delete(ref);
    else negativeIsoOverride.set(ref, value);
    const negative = await awaitVolumeNegativeReprCell(plugin, ref);
    if (!negative) return;
    let magnitude = value;
    if (magnitude === null) {
        // Re-linked: read the level off the positive contour rather than trusting a
        // number from the panel, so the two genuinely agree afterwards.
        const repr = await findVolumeReprCell(plugin, ref);
        const iso = repr?.transform?.params?.type?.params?.isoValue;
        if (iso === undefined) return;
        magnitude = typeof iso.relativeValue === 'number' ? iso.relativeValue : null;
        if (magnitude === null) return;
    }
    await plugin.state.data.build().to(negative.transform.ref)
        .update(isoParams(-magnitude)).commit();
}

/** Show or hide only a difference map's negative contour. */
async function setVolumeNegativeVisible(plugin: PluginContext, ref: string, visible: boolean) {
    if (!decodeVolumeRef(ref) || typeof visible !== 'boolean') return;
    if (visible) negativeHidden.delete(ref);
    else negativeHidden.add(ref);
    const negative = await awaitVolumeNegativeReprCell(plugin, ref);
    if (!negative) return;
    const repr = await findVolumeReprCell(plugin, ref);
    const mapShown = repr ? repr.state?.isHidden !== true : true;
    setSubtreeVisibility(plugin.state.data, negative.transform.ref, !(visible && mapShown));
}

async function setVolumeOpacity(plugin: PluginContext, ref: string, opacity: number) {
    if (!decodeVolumeRef(ref) || decodeOpacity(opacity) === undefined) return;
    await updateReprCell(plugin, await findVolumeReprCell(plugin, ref),
                         opacityMutation(opacity));
}

async function setVolumeVisible(plugin: PluginContext, ref: string, visible: boolean) {
    if (!decodeVolumeRef(ref) || typeof visible !== 'boolean') return;
    // A render skip on the map's isosurface (no dispose, no reload). Hide/show the
    // whole volume node: both contours are its subtree, so one call covers the
    // negative lobe too — including one still being built when the call lands,
    // which the synchronous cell lookup below would miss (g04).
    const cell = await findVolumeCell(plugin, ref);
    if (cell) setSubtreeVisibility(plugin.state.data, cell.transform.ref, !visible);
    const repr = await findVolumeReprCell(plugin, ref);
    if (repr) setSubtreeVisibility(plugin.state.data, repr.transform.ref, !visible);
    // A negative contour switched off on its own stays off: showing the map again
    // must not undo a deliberate "just the green one, please". Its cell may still
    // be building on a fresh scene, so wait — but only when the flag says one
    // exists, or every plain map would stall the chain for a contour it lacks.
    if (visible && negativeHidden.has(ref)) {
        const negative = await awaitVolumeNegativeReprCell(plugin, ref);
        if (negative) {
            setSubtreeVisibility(plugin.state.data, negative.transform.ref, true);
        }
    }
}

async function setVolumeColor(plugin: PluginContext, ref: string, color: string) {
    if (!decodeVolumeRef(ref) || typeof color !== 'string') return;
    const decoded = decodeColor(color);
    if (decoded === undefined) {
        console.warn('Unknown volume color:', color);
        return;
    }
    // Only the positive contour: a difference map's negative lobe keeps its own color,
    // and the pair being different colors is the whole point of drawing both.
    const repr = await findVolumeReprCell(plugin, ref);
    if (!repr) return;
    await plugin.state.data.build().to(repr.transform.ref).update((old: any) =>
        ({ ...old, colorTheme: { name: 'uniform', params: { value: decoded } } })).commit();
}

/** Make every volume representation invisible to identify().
 *
 *  Nothing in this app acts on a picked *volume*, but Mol* volumes are pickable by
 *  default — so once maps were on screen, identify() at a drag start often returned the
 *  map's surface or wireframe instead of the atom visually underneath, the tug hit-test
 *  saw "not an atom", and refine-drag fell through to camera rotation. Called after
 *  every point where volume representations are (re)built.
 */
export function markVolumeReprsUnpickable(plugin: PluginContext) {
    for (const cell of Array.from(plugin.state.data.cells.values())) {
        const obj: any = cell.obj;
        if (!(obj instanceof SO.Volume.Representation3D)) continue;
        const repr = obj.data?.repr;
        if (!repr || repr.state?.pickable === false) continue;
        repr.setState?.({ pickable: false });
    }
}

/** Re-fetch a volume's map file and swap the density in place.
 *
 *  The camera, contour level, colors, style and clip all stand — unlike a viewport
 *  reload, which re-runs the scene's camera fit (the auto re-phase after a drag used
 *  to snap the camera home through exactly that). The volume's data node is found by
 *  walking up from its representation to the transform that carries a URL; Mol* only
 *  re-runs a transform whose params changed, so the URL gets a version stamp (the
 *  server already sends no-store, this is for the state diff, not the browser).
 */
async function reloadVolumeData(plugin: PluginContext, ref: string) {
    if (!decodeVolumeRef(ref)) return;
    const LOG: any[] = ((window as any).__reload_log = (window as any).__reload_log ?? []);
    const repr = await findVolumeReprCell(plugin, ref);
    if (!repr) { LOG.push({ ref, fail: 'no-repr' }); return; }
    let cur: any = repr;
    for (let hops = 0; cur && hops < 10; hops++) {
        LOG.push({ ref, hop: hops, t: cur.transform?.transformer?.id,
                   keys: Object.keys(cur.transform?.params ?? {}) });
        const url = (cur.transform?.params as any)?.url;
        if (url !== undefined) {
            const raw = typeof url === 'string' ? url : url?.url;
            if (typeof raw !== 'string') { LOG.push({ ref, fail: 'url-shape' }); return; }
            const fresh = `${raw.split(/[?#]/)[0]}?v=${Date.now()}`;
            const next = typeof url === 'string' ? fresh : { ...url, url: fresh };
            try {
                await plugin.state.data.build().to(cur.transform.ref)
                    .update((old: any) => ({ ...old, url: next })).commit();
                LOG.push({ ref, ok: fresh, cellStatus: plugin.state.data.cells.get(cur.transform.ref)?.status });
            } catch (e) { LOG.push({ ref, fail: 'commit', e: String(e) }); }
            // The refresh rebuilt the repr's render objects, which come back pickable.
            markVolumeReprsUnpickable(plugin);
            return;
        }
        if (cur.transform?.parent === cur.transform?.ref) { LOG.push({ ref, fail: 'hit-root' }); return; }
        cur = plugin.state.data.cells.get(cur.transform.parent);
    }
}

/** A difference map's negative contour color — the counterpart of setVolumeColor. */
async function setVolumeNegativeColor(plugin: PluginContext, ref: string, color: string) {
    if (!decodeVolumeRef(ref) || typeof color !== 'string') return;
    const decoded = decodeColor(color);
    if (decoded === undefined) {
        console.warn('Unknown volume color:', color);
        return;
    }
    const repr = await awaitVolumeNegativeReprCell(plugin, ref);
    if (!repr) return;
    await plugin.state.data.build().to(repr.transform.ref).update((old: any) =>
        ({ ...old, colorTheme: { name: 'uniform', params: { value: decoded } } })).commit();
}

/** Clip a volume (an MVSJ representation) to a front/rear slab. */
async function setVolumeSlab(plugin: PluginContext, ref: string, slab: Slab) {
    const decoded = decodeClipSlab(slab);
    if (!decodeVolumeRef(ref) || !decoded) return;
    const repr = await findVolumeReprCell(plugin, ref);
    if (!repr) return;
    await applySlabTo(plugin, repr.transform.ref, decoded);
}

/** Read a volume's current contour level back out of the Mol* state. */
async function readVolumeIso(plugin: PluginContext, ref: string): Promise<number | undefined> {
    if (!decodeVolumeRef(ref)) return undefined;
    const repr = await findVolumeReprCell(plugin, ref);
    const iso = (repr?.transform.params as any)?.type?.params?.isoValue;
    return iso?.kind === 'relative' ? iso.relativeValue : undefined;
}

async function setVolumePosition(plugin: PluginContext, ref: string, position: [number, number, number]) {
    if (!decodeVolumeRef(ref) || !finiteVec(position)) return;
    const cell = await findVolumeCell(plugin, ref);
    if (!cell) return;
    const [x, y, z] = position;
    await plugin.state.data.build().to(cell.transform.ref).update((old: any) => {
        if (old.transform?.name === 'matrix' && old.transform.params?.data) {
            const data = old.transform.params.data.slice();
            data[12] = x;
            data[13] = y;
            data[14] = z;
            return { ...old, transform: { ...old.transform, params: { ...old.transform.params, data } } };
        } else if (old.transform?.name === 'components' && old.transform.params?.translation) {
            const translation = old.transform.params.translation.slice();
            translation[0] = x;
            translation[1] = y;
            translation[2] = z;
            return { ...old, transform: { ...old.transform, params: { ...old.transform.params, translation } } };
        } else {
            console.warn('Volume', ref, 'does not have a position transform; set Volume.position to enable live position updates.');
            return old;
        }
    }).commit();
}

async function findVolumeCell(plugin: PluginContext, ref: string) {
    const tag = `mvs-ref:${ref}`;
    for (let i = 0; i < 200; i++) {
        const cells = plugin.state.data.selectQ((q: any) => q.root.subtree().withTag(tag));
        if (cells.length) return cells[0];
        await new Promise((r) => setTimeout(r, 25));
    }
    return undefined;
}

/** A difference map is drawn twice from one download: +level in green, -level in red.
 *  The scene names the second `<ref>-repr-neg` (see pxviewer.volume). */
const NEGATIVE_SUFFIX = '-repr-neg';

function findCellByTag(plugin: PluginContext, tag: string) {
    const cells = plugin.state.data.selectQ((q: any) => q.root.subtree().withTag(tag));
    return cells.length ? cells[0] : undefined;
}

async function findVolumeReprCell(plugin: PluginContext, ref: string) {
    for (let i = 0; i < 200; i++) {
        const cell = findCellByTag(plugin, `mvs-ref:${ref}-repr`);
        if (cell) return cell;
        await new Promise((r) => setTimeout(r, 25));
    }
    return undefined;
}

/** A volume's negative contour, when it has one (only difference maps do). */
function findVolumeNegativeReprCell(plugin: PluginContext, ref: string) {
    return findCellByTag(plugin, `mvs-ref:${ref}${NEGATIVE_SUFFIX}`);
}

/** The same, but waiting for the cell the way findVolumeReprCell does.
 *
 *  Only for the messages the desktop sends exclusively for difference maps, where the
 *  cell is known to be on its way. Those are replayed to a late client, and a viewport
 *  reload is a late client: the replay lands BEFORE the new scene has been parsed, so
 *  the synchronous lookup missed and the setting was silently dropped -- a negative
 *  contour switched off came back on the next scene rebuild. Anything that runs for
 *  ordinary maps too must keep using the synchronous form, or every plain map would
 *  stall the apply chain for five seconds waiting for a contour it does not have.
 */
async function awaitVolumeNegativeReprCell(plugin: PluginContext, ref: string) {
    // The replay case only needs the wait until the volume's OWN repr exists —
    // the negative sibling is built in the same mvs apply, so it follows within
    // a few frames. A ref whose volume never arrives is bogus, not late; a ref
    // whose volume has a repr but no negative contour is a plain map. Neither
    // should pay the full five seconds.
    const vol = await findVolumeReprCell(plugin, ref);
    if (!vol) {
        console.warn(`[pxviewer] negative-contour message for unknown volume ${ref} — ignoring`);
        return undefined;
    }
    for (let i = 0; i < 40; i++) {   // ~1 s of grace for the same-build sibling
        const cell = findVolumeNegativeReprCell(plugin, ref);
        if (cell) return cell;
        await new Promise((r) => setTimeout(r, 25));
    }
    console.warn(`[pxviewer] volume ${ref} has no negative contour — ignoring`);
    return undefined;
}

// -- tugging -------------------------------------------------------------
//
// Drag an atom and let the model give way. The browser's whole job is to say which atom
// and where the pointer is in space; cctbx decides what the model does about it.
//
// The Tools tab explicitly arms this mode. Then a left-drag on an atom tugs while a
// left-drag on the background still rotates. When disarmed, Mol* owns every drag.

/** Where the pointer is, in space, on the plane through `anchor` facing the camera.
 *
 *  A pointer is two numbers and an atom is three, so the missing one has to be invented:
 *  the atom is held on the plane it started on. Dragging is therefore always across the
 *  view, never into it — which is what you want, since depth under a pointer is a guess.
 */
function pointerInSpace(plugin: PluginContext, fx: number, fy: number, anchor: Vec3): Vec3 {
    const camera = plugin.canvas3d!.camera;
    // project() already returns viewport coordinates with the depth in [0,1], which is
    // exactly what unproject() wants back. Its 4th component is 1/w, not w — dividing
    // the depth by it lands the point wildly off in space.
    const projected = camera.project(Vec4(), anchor);
    // `fx`/`fy` are fractions of the canvas, y-down, because that is the only frame the
    // pointer and the viewport agree on: the viewport is in device pixels (twice the
    // CSS ones on this screen) and its y runs the other way.
    const vp = camera.viewport;
    return camera.unproject(Vec3(), Vec3.create(
        vp.x + fx * vp.width, vp.y + (1 - fy) * vp.height, projected[2]));
}

// -- marker dragging ------------------------------------------------------
//
// A ligand marker (and the generic marker under it) is a handle, not an atom. Shift-drag is
// already the drag gesture, so it moves a marker too — but a marker drag must never start a
// tug, or grabbing the sphere would deform whatever molecule is behind it.
//
// The state is module-level, shared across every live connection: markers ride the control
// session (its ws delivers the positions), but the drag can be handled by whichever session
// sees the mousedown first, and Python routes the marker-move back the same either way.
let missReportedStamp = -1;  // one grab-miss report per press, whoever notices first
let markerPositions: { id: string; position: Vec3 }[] = [];
let markerRadius = 0.5;
let markerDrag: { id: string; anchor: Vec3; last: Vec3; ws: WebSocket } | null = null;

/** The marker under the cursor for a Shift-drag, nearest the camera when they overlap. */
function markerHitTest(plugin: PluginContext, fx: number, fy: number): { id: string; position: Vec3 } | null {
    if (!plugin.canvas3d || !markerPositions.length) return null;
    const grab = markerRadius * 1.25;   // a touch forgiving, so the sphere is easy to catch
    const eye = plugin.canvas3d.camera.state.position;
    let best: { id: string; position: Vec3 } | null = null;
    let bestDepth = Infinity;
    for (const m of markerPositions) {
        // Where the cursor ray meets the plane through the marker: its distance to the
        // marker center is how far off-center the click is, i.e. a disc test on the sphere.
        const inPlane = pointerInSpace(plugin, fx, fy, m.position);
        if (Vec3.distance(inPlane, m.position) > grab) continue;
        const depth = Vec3.distance(eye, m.position);
        if (depth < bestDepth) { best = { id: m.id, position: Vec3.clone(m.position) }; bestDepth = depth; }
    }
    return best;
}

/** The atom to grab for whatever is under the pointer, or undefined.
 *
 *  A handle on the whole surface, not just the atom spheres: in ball-and-stick most of
 *  what you see is bonds, so a bond has to be grabbable too. A bond gives the endpoint
 *  nearer the pointer, which is the atom you meant.
 */
function atomAt(plugin: PluginContext, viewer: LiveViewer | null,
                point: { x: number; y: number; fx: number; fy: number }) {
    if (!viewer || !plugin.canvas3d) return undefined;
    const { x, y } = point;
    const picked = plugin.canvas3d.identify(Vec2.create(x, y));
    if (picked?.id) {
        const loci = plugin.canvas3d.getLoci(picked.id).loci;
        const own = viewer.structureForPicking();

        if (StructureElement.Loci.is(loci)) {
            // Another model's atom: its own viewer handles this event — never fall
            // through to the geometric test, or two viewers would claim one press.
            if (!own || !Structure.areRootsEquivalent(loci.structure, own)) return undefined;
            const location = StructureElement.Loci.getFirstLocation(loci);
            if (location) return location.element as unknown as number;
        } else if (Bond.isLoci(loci) && loci.bonds.length) {
            if (!own || !Structure.areRootsEquivalent(loci.structure, own)) return undefined;
            const bond = loci.bonds[0];
            const a = bond.aUnit.elements[bond.aIndex] as unknown as number;
            const b = bond.bUnit.elements[bond.bIndex] as unknown as number;
            // Whichever end is nearer the pointer on screen is the one you were aiming at.
            return nearerOnScreen(plugin, viewer, x, y, a, b);
        }
    }
    // identify() saw nothing — which, while frames stream, it does even on an atom
    // (the pick buffer trails the rebuilt render objects). The geometric test is
    // deterministic and reads the same coordinates the screen is drawn from.
    return viewer.nearestAtomOnScreen(point.fx, point.fy);
}

/** Of two atoms, the one whose projection is closer to `(x, y)` in the viewport. */
function nearerOnScreen(
    plugin: PluginContext, viewer: LiveViewer, x: number, y: number, a: number, b: number,
) {
    const camera = plugin.canvas3d!.camera;
    const vp = camera.viewport;
    const screen = (atom: number) => {
        const p = viewer.atomPosition(atom);
        if (!p) return undefined;
        const proj = camera.project(Vec4(), p);
        // project() is viewport-framed (device px, y-up); the pointer is CSS px, y-down.
        return Vec2.create(
            (proj[0] - vp.x) / vp.width, 1 - (proj[1] - vp.y) / vp.height);
    };
    const sa = screen(a);
    const sb = screen(b);
    if (!sa) return sb ? b : undefined;
    if (!sb) return a;
    // x,y are CSS px; comparing fractions of the canvas is frame-independent.
    const canvas: HTMLCanvasElement | undefined = (plugin.canvas3d as any)?.webgl?.gl?.canvas;
    const rect = canvas?.getBoundingClientRect();
    const fx = rect ? x / rect.width : 0;
    const fy = rect ? y / rect.height : 0;
    const d2 = (s: Vec2) => (s[0] - fx) ** 2 + (s[1] - fy) ** 2;
    return d2(sa) <= d2(sb) ? a : b;
}

export interface LiveConnectionHandle {
    close(): void;
}

// Every model session opens its own connection and builds its own LiveViewer,
// each with its own smoothing targets. Scene-wide bounds reads — reset-view's
// bounding sphere — span all of them, so a control message arriving on one
// connection must be able to land every viewer's streamed frame, not just its
// own (figfuzz b8-diptych: two displaced models, one framed mid-glide).
const liveViewers = new Set<LiveViewer>();

// The apply chain is page-global on purpose: every model session opens its own
// connection, and each serializes its own work — but the Mol* state tree is
// shared, so two per-connection chains would interleave state updates exactly
// the way a single unsynchronized page did: one connection deleting nodes the
// other's in-flight update still references ("Node 'X' is not present in the
// tree" in multi-model scenes). Serialization, and hence in-order application,
// only holds if all connections queue on the same promise.
let applyChain: Promise<void> = Promise.resolve();

/**
 * Connect to a pxviewer `LiveSession` WebSocket, build the viewer from the
 * topology message, and drive it from streamed frames. Pick events are sent back.
 */
// Control messages that act on the LiveViewer. On connect the server replays
// state (representations, highlight, …) right after the topology, which can
// arrive while the viewer is still building asynchronously — so these are
// queued until the viewer exists, then flushed in order. The invariant: every
// text message the handler gates on `viewer` belongs here — anything missing
// is dropped silently mid-build (the clip bug class).
export const VIEWER_MSG_TYPES = new Set([
    'interactions', 'clashes', 'highlight', 'focus', 'orient', 'representations',
    'click-mode', 'tug-mode', 'primitive', 'dots', 'markup', 'map_box',
    'localres', 'structure_visible', 'focus-surroundings',
    // A model clip that beats the build is replayed into a void: the
    // handler's model branch guards on `viewer`, so without queueing the
    // message is dropped silently — a reloaded page (load_edits) renders
    // the whole unclipped model. Volume-ref clips don't need the viewer,
    // but deferring them costs nothing and keeps the type uniform.
    'clip',
    // Same class: nonbonded endpoints address viewer atoms; the map-box style
    // and hotspot opacity/ordering setters must land before their payloads.
    'nonbonded', 'map_box_style', 'hotspot_opacity', 'hotspot_volume',
    // Queued so a restored view's camera lands AFTER the build's own first
    // frame rather than being overwritten by it (saved views).
    'camera-set',
    // Queued so it lands before the cloud it describes: queued control messages are
    // flushed ahead of pendingHotspotVolume, so the grid is built on the right scale
    // rather than painted once on the default ramp and corrected afterwards.
    'hotspot_anchors',
]);

export function connectLive(plugin: PluginContext, url: string): LiveConnectionHandle {
    registerAttributeColorTheme(plugin);
    // A promise-chain rejection silently stops the draw loop — the page stays
    // alive, screenshots just time out, and the console shows only the error
    // line. Log the stack so a wedged loop is diagnosable from the log alone.
    window.addEventListener('unhandledrejection', (e) => {
        const err = (e as PromiseRejectionEvent).reason;
        console.error(`[pxviewer] unhandled rejection: ${err?.stack || err}`);
    });
    window.addEventListener('error', (e) => {
        const err = (e as ErrorEvent).error;
        if (err?.stack) console.error(`[pxviewer] uncaught error: ${err.stack}`);
    });
    void applyCootBindings(plugin);  // the mouse, as a crystallographer expects it
    const quality = interactiveQuality(plugin);
    const perf = perfMonitor(plugin);
    // ?perf=1 brings the overlay up from the first frame; it also toggles from the Settings
    // "Performance (debug)" group and with the F9 key.
    if (new URLSearchParams(window.location.search).get('perf') === '1') perf.setVisible(true);
    // Expose the monitor so the desktop can drive a capture (start, then read the log back).
    (window as any).__pxviewerPerf = perf;
    (window as any).__pxviewerQuality = quality;
    window.addEventListener('keydown', (e) => { if (e.key === 'F9') perf.toggle(); });
    const ws = new WebSocket(url);
    ws.binaryType = 'arraybuffer';
    let viewer: LiveViewer | null = null;
    let building = false;

    // Streamed frames are coalesced inside LiveViewer (see scheduleCommit): a drag can
    // produce them faster than one can be drawn, and drawing every stale conformation in
    // turn does not make the picture more current, it makes it lag. The camera path above
    // coalesces for the same reason, and setMapBox keeps only the latest window.
    // Per-atom attribute values (color-by-attribute), received as binary and
    // referenced by key from representation specs. Held independent of the viewer,
    // since they may arrive while it is still building.
    const attributeValues = new Map<string, Float32Array>();

    // The bare wheel steps the contour level of whichever volume the controls are
    // pointing at — Coot's binding, and the wheel is a shortcut for the Level slider you
    // can see, so the server names the target and we echo every change back to keep the
    // two in step. See applyCootBindings for where zoom went.
    // State-tree work serializes through one promise chain. ws.onmessage does not
    // wait for an async handler before dispatching the next message, and the focus
    // and camera subscriptions fire whenever they like -- so without this, two
    // representation rebuilds (or a rebuild and a mask/slab/volume apply) interleave:
    // one deletes nodes the other is still building on, and Mol* throws "Could not
    // find node" / "not present in the tree" from whichever loses. Python sends
    // commands assuming in-order application; this chain restores that. Two rules:
    // work already running ON the chain (anything reached from handleControlMessage)
    // must call further updates directly, never enqueue-and-await them -- that is a
    // deadlock; and coordinate frames plus the live map box stay OUT of the chain --
    // they are latest-wins by design (targets + pumpLiveBox) and must never queue
    // behind a slow rebuild. The chain itself is module scope, shared by every
    // model's connection — see the declaration above connectLive.
    // Chain health, so a stalled item is visible instead of silently swallowing every
    // message queued behind it (screenshots included). `busy` names the item currently
    // holding the chain and `pending` counts what is queued behind it; a stall sends a
    // wire event so the Python side can say "busy in <label>" rather than "never came up".
    let chainPending = 0;
    let chainBusySince: number | null = null;
    let chainBusyLabel: string | null = null;
    let chainStallTimer: ReturnType<typeof setTimeout> | null = null;
    const STALL_WARN_MS = 5000;
    // How long a screenshot waits for quiet before it just captures what exists.
    const SCREENSHOT_SETTLE_MS = 10000;
    const serializeApply = (work: () => Promise<void> | void, label = 'work'): Promise<void> => {
        chainPending++;
        applyChain = applyChain.then(() => {
            chainPending--;
            chainBusyLabel = label;
            chainBusySince = performance.now();
            const reportStall = () => {
                if (chainBusySince === null) return;
                const ms = Math.round(performance.now() - chainBusySince);
                console.warn(`pxviewer: apply chain held ${ms} ms by ${chainBusyLabel}`);
                try {
                    ws.send(JSON.stringify({ type: 'chain-stall', ms, label: chainBusyLabel }));
                } catch { /* a send failure must never touch the chain it reports on */ }
                chainStallTimer = setTimeout(reportStall, 15000);
            };
            chainStallTimer = setTimeout(reportStall, STALL_WARN_MS);
            return Promise.resolve().then(work).finally(() => {
                if (chainStallTimer !== null) { clearTimeout(chainStallTimer); chainStallTimer = null; }
                chainBusySince = null;
                chainBusyLabel = null;
            });
        }).catch((e) => console.warn(`pxviewer: applying ${label} failed:`, e?.stack || e));
        return applyChain;
    };

    // Values that are only worth drawing at their newest: a slider being dragged.
    //
    // One sweep of the Level slider emits a change per step -- measured at 56 -- and each
    // one re-meshes an isosurface (both lobes, for a difference map). Queued in order,
    // the viewer spends its time drawing levels the user has already moved past, and on a
    // real map that is minutes of it "clicking its way" towards where the slider was let
    // go. Every value but the last is stale before it is applied, so superseded ones are
    // dropped rather than queued. The scroll wheel has always done this for itself (see
    // flushIso); this is the same rule for everything the panel drives.
    const latestTargets = new Map<string, any>();
    const latestRunning = new Set<string>();

    const applyLatest = (key: string, value: any, apply: (v: any) => Promise<void>) => {
        latestTargets.set(key, value);
        if (latestRunning.has(key)) return;      // a pump is already chasing this key
        latestRunning.add(key);
        void (async () => {
            for (;;) {
                // Nothing awaits between the check and the take, so a value arriving
                // mid-flight is always either picked up here or starts a fresh pump.
                if (!latestTargets.has(key)) { latestRunning.delete(key); return; }
                const target = latestTargets.get(key);
                latestTargets.delete(key);
                await serializeApply(() => apply(target), 'latest:' + key);
            }
        })();
    };

    // A screenshot means "everything sent so far, drawn" — and it is itself just
    // another message, so it cannot ride the apply chain it must wait on (a
    // chain item that awaits the chain is a deadlock). Instead it waits OFF the
    // chain until the chain's tail stops growing AND no latest-wins pump has a
    // target outstanding — those pumps enqueue their real work while their
    // handler runs, so a screenshot that merely queued behind 'msg:volume_iso'
    // would still capture the map BEFORE the level it was told to show
    // (figfuzz fig1: 'set iso; screenshot' returned the old surface). A camera
    // tween gets the same courtesy, and one rendered frame, since a committed
    // state is not yet a rasterized frame. Bounded: a stalled chain already
    // reports itself via 'chain-stall'; past the deadline we capture what
    // exists rather than hang the caller.
    const answerScreenshot = async (msg: any) => {
        const deadline = performance.now() + SCREENSHOT_SETTLE_MS;
        let dataUri: string | undefined;
        let error: string | undefined;
        try {
            for (;;) {
                const tail = applyChain;
                const remain = deadline - performance.now();
                if (remain <= 0) break;
                // Race the wait: a stalled chain item cannot hang the answer.
                await Promise.race([tail, new Promise(r => setTimeout(r, Math.min(remain, 1000)))]);
                // Quiet means more than an empty chain: while a topology build
                // runs, every viewer-bound message waits in pendingControl and
                // the deferred binary payloads sit in their own slots — real
                // work the chain tail cannot see (figfuzz fig1b: a screenshot
                // taken mid-build caught measurement labels on a white void —
                // the primitives had queued but the model's reps never got to).
                const quiet = applyChain === tail
                    && latestTargets.size === 0 && latestRunning.size === 0
                    && !building && pendingControl.length === 0
                    && pendingDots.length === 0 && pendingMapBox === null
                    && pendingHotspotVolume === null && pendingLocalres === null;
                if (quiet) break;
            }
            const cam: any = plugin.canvas3d?.camera;
            while (cam?.transition?.inTransition && performance.now() < deadline)
                await new Promise(r => setTimeout(r, 50));
            await new Promise<void>(resolve => {
                let done = false;
                const finish = () => { if (!done) { done = true; resolve(); } };
                try { (plugin.canvas3d as any)?.requestDraw?.(); } catch { /* capture anyway */ }
                requestAnimationFrame(() => requestAnimationFrame(finish));
                // A throttled RAF (hidden tab, headless) must not stall the answer.
                setTimeout(finish, 400);
            });
            // The capture itself can wedge (a renderer that never rasterizes
            // leaves getImageDataUri pending forever) — race it against the
            // same bound so the answer always goes back.
            dataUri = await Promise.race<string | undefined>([
                plugin.helpers.viewportScreenshot?.getImageDataUri() ?? Promise.resolve(undefined),
                new Promise<undefined>((_, reject) =>
                    setTimeout(() => reject(new Error('screenshot capture timed out')),
                               Math.max(deadline - performance.now(), 5000))),
            ]);
        } catch (e) {
            error = String(e);
        }
        ws.send(JSON.stringify({ type: 'screenshot-result', reqId: msg.reqId, dataUri, error }));
    };

    // Volumes clipped by this connection (models carry their own slab on the viewer).
    // Both must be re-aimed as the camera turns, so the slab stays square to the view.
    const volumeSlabs = new Map<string, Slab>();
    let reaiming = false;
    let reaimAgain = false;
    const reaimSlabs = async () => {
        if (!volumeSlabs.size && !viewer?.hasSlab()) return;
        // Camera events outpace state updates, so coalesce — but the *last* one has to
        // win, or the slab is left aimed down a view the camera has already left.
        if (reaiming) {
            reaimAgain = true;
            return;
        }
        reaiming = true;
        try {
            do {
                reaimAgain = false;
                // On the apply chain: camera events fire mid-rebuild, and re-aiming
                // representations whose nodes a rebuild is replacing raced it.
                await serializeApply(async () => {
                    for (const [ref, slab] of volumeSlabs) await setVolumeSlab(plugin, ref, slab);
                    if (viewer?.hasSlab()) await viewer.reaimSlab();
                }, 'reaim');
            } while (reaimAgain);
        } finally {
            reaiming = false;
        }
    };
    // The settled camera, reported upstream so a viewport reload can hand the
    // new page its framing back (LiveSession stores it and replays camera-set on
    // reconnect). Trailing-edge debounce — one send per gesture, not per frame.
    let cameraReportTimer: ReturnType<typeof setTimeout> | null = null;
    const cameraSub = plugin.canvas3d?.camera.stateChanged.subscribe(() => {
        void reaimSlabs();   // (quality.ping is a no-op now — see InteractiveQuality's note)
        if (cameraReportTimer !== null) clearTimeout(cameraReportTimer);
        cameraReportTimer = setTimeout(() => {
            cameraReportTimer = null;
            const cam = plugin.canvas3d?.camera;
            // Same readback rule as camera-state: report the transition's
            // destination, not a mid-flight interpolation.
            const settled = cam?.transition.inTransition
                ? cam.transition.target : cam?.state;
            if (cam && settled && ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({ type: 'camera-report', state: {
                    target: Array.from(settled.target), position: Array.from(settled.position),
                    up: Array.from(settled.up), radius: settled.radius,
                    distance: Math.hypot(
                        settled.position[0] - settled.target[0],
                        settled.position[1] - settled.target[1],
                        settled.position[2] - settled.target[2]),
                    radiusMax: cam.state.radiusMax, fov: settled.fov ?? cam.state.fov,
                }}));
            }
        }, 400);
    });

    // Tugging is coordinate-changing and therefore off until the Tools-tab mode explicitly
    // arms it. While armed, a left-drag on the model pulls; otherwise Mol* owns the drag.
    let tugMode = false;
    let tugging: { atom: number; anchor: Vec3 } | null = null;
    let tugPending: Vec3 | null = null;
    let tugSending = false;

    // Place-marker: armed one-shot by the server ('marker-mode'). While armed, the next
    // left-click reports a 3D point back instead of rotating — snapped to the atom under
    // the cursor, or unprojected at the camera's focus depth for a click in empty space.
    let markerArmed = false;

    /** The pointer, as CSS pixels for picking and as canvas fractions for unprojecting.
     *  identify() wants the first (it is fed by Mol*'s own input observer); the camera
     *  wants the second, in device pixels. */
    const canvasPoint = (ev: MouseEvent) => {
        const canvas: HTMLCanvasElement | undefined = (plugin.canvas3d as any)?.webgl?.gl?.canvas;
        const rect = (canvas ?? (ev.target as HTMLElement)).getBoundingClientRect();
        const x = ev.clientX - rect.left;
        const y = ev.clientY - rect.top;
        return { x, y, fx: x / rect.width, fy: y / rect.height };
    };

    const flushTug = async () => {
        // The pointer moves faster than cctbx minimizes, so only the newest target
        // matters: an old one is a place the pointer has already left.
        if (tugSending) return;
        tugSending = true;
        try {
            while (tugPending && tugging) {
                const target = tugPending;
                tugPending = null;
                ws.send(JSON.stringify({
                    type: 'tug', action: 'move', atom: viewer!.toWireIndex(tugging.atom),
                    target: [target[0], target[1], target[2]],
                }));
                // One in flight at a time: the model that comes back is the answer to
                // this target, and queueing more would only be asking about the past.
                await new Promise((r) => setTimeout(r, TUG_MIN_INTERVAL_MS));
            }
        } finally {
            tugSending = false;
        }
    };

    const onMouseDown = (ev: MouseEvent) => {
        if (markerArmed && ev.button === 0 && viewer && plugin.canvas3d) {
            const point = canvasPoint(ev);
            const atom = atomAt(plugin, viewer, point);
            // Snap to the atom under the cursor; for empty space, unproject at the
            // camera's focus depth — the plane through the rotation center.
            let pos = atom !== undefined ? viewer.atomPosition(atom) : undefined;
            if (!pos) pos = pointerInSpace(plugin, point.fx, point.fy, plugin.canvas3d!.camera.state.target);
            markerArmed = false;  // one-shot
            ev.preventDefault();
            ev.stopPropagation();
            ws.send(JSON.stringify({ type: 'marker', position: [pos[0], pos[1], pos[2]], atom: atom !== undefined ? viewer.toWireIndex(atom) : null }));
            return;
        }
        if (ev.button !== 0 || !plugin.canvas3d) return;
        if (ev.defaultPrevented) return;  // another connection already claimed this press
        const point = canvasPoint(ev);
        // A marker under the cursor wins over the molecule: Shift-drag moves the marker,
        // and must not start a tug (see the marker-dragging note). Any session may own the
        // drag — stopImmediatePropagation keeps the other sessions' handlers off this event.
        if (ev.shiftKey) {
            const marker = markerHitTest(plugin, point.fx, point.fy);
            if (marker) {
                if (!markerDrag) markerDrag = { id: marker.id, anchor: marker.position, last: marker.position, ws };
                ev.preventDefault();
                ev.stopImmediatePropagation();
                return;
            }
        }
        const W: any = window as any;
        if (!tugMode) { W.__why = 'no-tugmode'; return; }
        if (!viewer) { W.__why = 'no-viewer'; return; }
        const atom = atomAt(plugin, viewer, point);
        if (atom === undefined) { W.__why = 'no-atom'; return; }  // background: rotate
        const anchor = viewer.atomPosition(atom);
        if (!anchor) { W.__why = 'no-anchor'; return; }
        W.__why = 'tug';
        tugging = { atom, anchor };
        // Taken from the trackball only now that an atom is really under the pointer.
        ev.preventDefault();
        ev.stopPropagation();
        // Acknowledge the grab now. The server may need up to a second to build this
        // model's restraints before the first atom can move, and an unmarked click in that
        // gap reads as a click that did not land.
        viewer.markGrabbed(atom);
        ws.send(JSON.stringify({ type: 'tug', action: 'begin', atom: viewer.toWireIndex(atom) }));
    };

    const onMouseMove = (ev: MouseEvent) => {
        if (markerDrag && markerDrag.ws === ws && plugin.canvas3d) {
            ev.preventDefault();
            ev.stopImmediatePropagation();
            const point = canvasPoint(ev);
            const pos = pointerInSpace(plugin, point.fx, point.fy, markerDrag.anchor);
            markerDrag.last = pos;
            ws.send(JSON.stringify({ type: 'marker-move', id: markerDrag.id, position: [pos[0], pos[1], pos[2]] }));
            return;
        }
        if (!tugging || !plugin.canvas3d) return;
        ev.preventDefault();
        ev.stopPropagation();
        const point = canvasPoint(ev);
        tugPending = pointerInSpace(plugin, point.fx, point.fy, tugging.anchor);
        void flushTug();
    };

    const endTug = () => {
        if (!tugging) return;
        ws.send(JSON.stringify({ type: 'tug', action: 'end', atom: viewer!.toWireIndex(tugging.atom) }));
        viewer?.clearGrabbed();
        tugging = null;
        tugPending = null;
    };

    /** Finish a marker drag this session owns: report the resting place and let go. */
    const endMarkerDrag = () => {
        if (!markerDrag || markerDrag.ws !== ws) return;
        const p = markerDrag.last;
        ws.send(JSON.stringify({ type: 'marker-move', id: markerDrag.id, position: [p[0], p[1], p[2]], final: true }));
        markerDrag = null;
    };

    const onMouseUp = (ev: MouseEvent) => {
        if (markerDrag && markerDrag.ws === ws) {
            ev.preventDefault();
            ev.stopImmediatePropagation();
            endMarkerDrag();
            return;
        }
        if (!tugging) return;
        ev.preventDefault();
        ev.stopPropagation();
        endTug();
    };

    const onBlur = () => { endTug(); endMarkerDrag(); };

    window.addEventListener('mousedown', onMouseDown, { capture: true });
    window.addEventListener('mousemove', onMouseMove, { capture: true });
    window.addEventListener('mouseup', onMouseUp, { capture: true });
    window.addEventListener('blur', onBlur);

    let isoScrollTarget: string | null = null;
    let isoScrollValue: number | null = null;
    let isoPending: number | null = null;
    let isoFlushing = false;

    async function flushIso() {
        if (isoFlushing) return;
        isoFlushing = true;
        try {
            // Coalesce: the wheel fires far faster than a state update commits.
            while (isoPending !== null && isoScrollTarget) {
                const value = isoPending;
                isoPending = null;
                await setVolumeIso(plugin, isoScrollTarget, value);
                ws.send(JSON.stringify({ type: 'volume-iso-changed', ref: isoScrollTarget, value }));
            }
        } finally {
            isoFlushing = false;
        }
    }

    const onWheel = (ev: WheelEvent) => {
        // ctrl+wheel is zoom (see applyCootBindings), so leave it alone. A modifier held
        // means the user is asking Mol* for something, not asking for a contour.
        if (ev.ctrlKey || ev.shiftKey || ev.altKey || ev.metaKey) return;
        if (!isoScrollTarget || isoScrollValue === null) return;
        // Capture phase + stopPropagation so this never reaches Mol*'s own handlers.
        ev.preventDefault();
        ev.stopPropagation();
        const next = isoScrollValue - Math.sign(ev.deltaY) * ISO_WHEEL_STEP;
        isoScrollValue = Math.min(ISO_MAX_SIGMA, Math.max(0, Math.round(next * 100) / 100));
        isoPending = isoScrollValue;
        void flushIso();
    };
    window.addEventListener('wheel', onWheel, { capture: true, passive: false });

    ws.onopen = () => {
        console.log('pxviewer live connected to', url);
    };
    ws.onerror = (err) => {
        console.error('pxviewer live WebSocket error for', url, err);
    };
    ws.onclose = (ev) => {
        if (viewer) liveViewers.delete(viewer);
        if (!ev.wasClean) {
            console.error('pxviewer live WebSocket closed unexpectedly:', ev.code, ev.reason);
        }
    };

    // Control messages that act on the LiveViewer. On connect the server replays
    // state (representations, highlight, …) right after the topology, which can
    // arrive while the viewer is still building asynchronously — so these are
    // queued until the viewer exists, then flushed in order.
    const pendingControl: any[] = [];
    let pendingDots: ArrayBuffer[] = [];  // dot buffers (per channel) that beat the viewer build
    let pendingMapBox: ArrayBuffer | null = null;  // a density window that beat the viewer build (latest only)
    let pendingHotspotVolume: ArrayBuffer | null = null;  // a severity cloud that beat the viewer build (latest only)
    let pendingLocalres: LocalresPayload | null = null;  // a decoded local-resolution coloring that beat the viewer build
    // Topology parsing/building is asynchronous. The server deliberately sends its saved full
    // coordinate frame immediately after topology on every reconnect, so dropping frames while
    // `viewer` is absent restores the coordinates baked into the BCIF and makes a just-applied
    // model shift visibly snap back after a page reload. Preserve coordinate messages in wire
    // order and apply them as soon as the live trajectory exists.
    // The live density window applies latest-wins: arrivals fill one slot, and this
    // pump applies the newest whenever the previous apply finishes. After each apply
    // the window's rebuilt render objects are marked unpickable again — an in-place
    // data update recreates them pickable, and a pickable box parked around the very
    // atoms being grabbed ate the drag hit test.
    let pendingLiveBox: ArrayBuffer | null = null;
    let applyingLiveBox = false;
    const pumpLiveBox = async () => {
        if (applyingLiveBox) return;
        applyingLiveBox = true;
        try {
            while (viewer && pendingLiveBox) {
                const buffer = pendingLiveBox;
                pendingLiveBox = null;
                await viewer.setMapBox(buffer, 4);
                markVolumeReprsUnpickable(plugin);
            }
        } finally {
            applyingLiveBox = false;
        }
    };

    // Streamed frames set the viewer's TARGET coordinates; the screen eases toward
    // them (LiveViewer.smoothLoop). Two problems die here at once. Backpressure:
    // ws.onmessage is async, so applying frames here let a 125 Hz stream out-run a
    // ~25 Hz apply rate and queue commits without bound — sluggish input, stale
    // playback, motion long after the stream stopped. Ergonomics: applying whatever
    // arrives makes an uneven stream read as freeze-then-jolt; the eased display
    // evolves smoothly however the frames come, which matters more than relaying
    // each minimizer state verbatim. Retargeting is O(patch) with no commit, so
    // arrival cost is trivial and nothing can back up.
    const pendingCoordinates: Array<
        { kind: 'full', coords: Float32Array } |
        { kind: 'delta', indices: Uint32Array, xyz: Float32Array }
    > = [];

    // The destination of the most recent zoom step, while its transition is
    // still animating — see the 'zoom' branch for why it must not be derived
    // from cam.position mid-flight.
    let zoomPending: { position: Vec3; target: Vec3; expires: number } | null = null;

    const handleControlMessage = async (msg: any) => {
            if (msg.type === 'reset-view') {
                // A streamed frame still gliding toward its target has to land
                // before the scene sphere is measured, or a just-pushed model
                // frames where it used to sit (figfuzz b8-diptych). Every model
                // has its own viewer — snap them all, not only this session's.
                for (const v of liveViewers) await v.snapToTargets();
                plugin.canvas3d?.requestDraw();
                await new Promise(r => setTimeout(r, 40));  // boundingSphere refreshes on the draw
                plugin.managers.camera.reset();  // reframe the whole scene, default orientation
            } else if (msg.type === 'zoom' && finiteNumber(msg.factor) && msg.factor > 0) {
                // Step the camera along its own view direction, keeping the target and
                // orientation exactly as they are: a zoom button must not re-frame or
                // re-center the way Reset view does -- you press it to look closer at
                // what you are already looking at.
                const cam = plugin.canvas3d?.camera;
                if (cam) {
                    // A press landing while the previous step's transition is still
                    // animating reads cam.position mid-flight — or worse, before the
                    // first frame ticked, the ORIGIN — so two presses in one exec used
                    // to compute the same destination and collapse to one step. Chain
                    // off the last requested position instead (figfuzz j04); once the
                    // transition has had time to land, the live position is the truth
                    // again, so the pending spot expires rather than pinning forever.
                    const now = Date.now();
                    const pending = (zoomPending && now < zoomPending.expires
                        && Vec3.distance(zoomPending.target, cam.target) < 1e-3)
                        ? zoomPending.position : cam.position;
                    const eye = Vec3.sub(Vec3(), pending, cam.target);
                    const distance = Vec3.magnitude(eye);
                    // Bounded by the scene, not by absolute numbers: stepping in must stop
                    // before the camera is inside the atom it is looking at, and stepping
                    // out before the structure is a dot. The trackball's own clamps are
                    // deliberately wide open (see applyCootBindings). Clamp the
                    // destination, never reverse the step: a camera parked outside the
                    // bounds by focus()/set_camera() must not be snapped back the other
                    // way by a step it requested.
                    const radius = plugin.canvas3d?.boundingSphere.radius || 10;
                    const raw = distance * msg.factor;
                    const next = msg.factor < 1
                        ? Math.min(distance, Math.max(raw, radius * 0.05))
                        : Math.max(distance, Math.min(raw, radius * 40));
                    if (Math.abs(next - distance) > 1e-6) {
                        Vec3.setMagnitude(eye, eye, next);
                        const position = Vec3.add(Vec3(), cam.target, eye);
                        zoomPending = { position, target: Vec3.copy(Vec3(), cam.target),
                                        expires: now + 200 };
                        cam.setState({ position }, 120);
                    } else {
                        zoomPending = null;
                    }
                }
            } else if (msg.type === 'focus-surroundings') {
                if (typeof msg.enabled !== 'boolean') return;
                const enabled = msg.enabled;
                await plugin.state.updateBehavior(StructureFocusRepresentation, (params: any) => ({
                    ...params,
                    // Interactions have their own per-structure Show authority. Never let
                    // the focus behavior silently create another interaction overlay.
                    components: enabled ? ['target', 'surroundings'] : [],
                }));
                await viewer?.setFocusRibbonMask(enabled);
                if (!enabled) plugin.managers.structure.focus.clear();
            } else if (msg.type === 'perf_prefs') {
                // Debug render overrides from the Settings "Performance (debug)" group.
                const prefs = decodePerfPrefs(msg);
                if (!prefs) return;
                if (prefs.overlay !== undefined) perf.setVisible(prefs.overlay);
                if (prefs.occlusionOff !== undefined) quality.setOcclusionForcedOff(prefs.occlusionOff);
                if (prefs.pixelScale !== undefined) quality.setPixelScale(prefs.pixelScale);
                if (prefs.post !== undefined) {
                    // Merge into Mol*'s postprocessing group — each entry is a
                    // named pass ('occlusion', 'shadow', 'outline', 'dof',
                    // 'antialiasing', 'sharpening', 'bloom', 'background') taking
                    // a name ('on'/'off'/'smaa'/'fxaa') or { name, params }.
                    // One-off setProps is safe (the recursion hazard is per-frame
                    // toggling during streaming, not an idle switch — see
                    // InteractiveQuality's note).
                    plugin.canvas3d?.setProps((p: Canvas3DProps) => {
                        const post = p.postprocessing as any;
                        post.enabled = true;
                        for (const [k, v] of Object.entries(prefs.post)) {
                            const entry = post[k];
                            if (!entry) continue;
                            // Mapped variants carry their params with them:
                            // switching `name` without seeding the variant's
                            // params leaves `{}` behind — a missing `define`
                            // (e.g. CAS denoise) then crashes program-variant
                            // hashing mid-draw and wedges the render loop.
                            const def = (PostprocessingParams as any)[k];
                            if (def?.type !== 'mapped') {
                                const variant = v && typeof v === 'object' ? (v as any).variant : undefined;
                                if (!variant || typeof variant !== 'object' || !entry.variant) continue;
                                const name = typeof variant.name === 'string'
                                    ? variant.name : entry.variant.name;
                                const variantDef = def?.params?.variant?.map?.(name);
                                if (!variantDef) continue;
                                const params = name === entry.variant.name
                                    ? { ...(entry.variant.params || {}) }
                                    : PD.getDefaultValues(variantDef.params);
                                if (variant.params && typeof variant.params === 'object') {
                                    Object.assign(params, variant.params);
                                }
                                entry.variant = { name, params };
                                continue;
                            }
                            const variantParams = (name: string) => def.map(name)?.params;
                            if (typeof v === 'string') {
                                if (entry.name !== v) {
                                    entry.name = v;
                                    const vp = variantParams(v);
                                    if (vp) entry.params = PD.getDefaultValues(vp);
                                }
                            } else if (v && typeof v === 'object') {
                                const name = typeof (v as any).name === 'string' ? (v as any).name : entry.name;
                                if (name !== entry.name) {
                                    entry.name = name;
                                    const vp = variantParams(name);
                                    if (vp) entry.params = PD.getDefaultValues(vp);
                                }
                                if ((v as any).params && typeof (v as any).params === 'object') {
                                    Object.assign(entry.params ??= {}, (v as any).params);
                                }
                            }
                        }
                    });
                }
                if (prefs.illumination !== undefined) {
                    // The progressive illumination pass — bounces, soft shadows,
                    // denoise: Mol*'s closest thing to raytracing. Boolean toggles
                    // it; an object merges params (bounces, steps, denoise). The
                    // most expensive render mode there is — a figure switch, not
                    // an interactive one.
                    plugin.canvas3d?.setProps((p: Canvas3DProps) => {
                        const il = (p as any).illumination;
                        if (!il) return;
                        const asked = (typeof prefs.illumination === 'object' && prefs.illumination !== null)
                            ? prefs.illumination : {};
                        if (typeof prefs.illumination === 'boolean') il.enabled = prefs.illumination;
                        else if (prefs.illumination && typeof prefs.illumination === 'object') {
                            Object.assign(il, prefs.illumination);
                        }
                        // Unbounded illumination stalls the render loop for
                        // minutes — the default maxIterations multiplies into
                        // tens of tracing passes at high pixelScale, and a held
                        // apply chain can refuse even reload_viewport. A caller
                        // who wants the long render names its iterations.
                        if (il.enabled && asked.maxIterations === undefined) {
                            il.maxIterations = Math.min(il.maxIterations ?? 5, 2);
                        }
                    });
                }
            } else if (msg.type === 'markers') {
                // Where the visible markers are, for the Shift-drag hit-test (module-level,
                // shared across sessions). We hit-test these rather than the drawn spheres.
                const decoded = decodeMarkersMessage(msg);
                if (!decoded) return;
                markerPositions = decoded.markers;
                markerRadius = decoded.radius;
            } else if (msg.type === 'marker-mode') {
                if (typeof msg.on !== 'boolean') return;
                markerArmed = msg.on;  // arm/disarm the next-click place-marker (see onMouseDown)
            } else if (msg.type === 'interactions' && viewer) {
                if (msg.action === 'clear') await viewer.clearInteractions();
                else if (msg.action === 'set') {
                    const contacts = decodeInteractionContacts(msg.contacts, viewer.atomCount());
                    if (contacts === undefined) return;
                    await viewer.setInteractions(contacts);
                }
            } else if (msg.type === 'clashes' && viewer) {
                if (msg.action === 'clear') await viewer.clearClashes();
                else if (msg.action === 'set') {
                    const pairs = decodeClashPairs(msg.pairs, viewer.atomCount());
                    if (pairs === undefined) return;
                    await viewer.setClashes(pairs);
                }
            } else if (msg.type === 'nonbonded' && viewer) {
                if (msg.action === 'clear') await viewer.clearNonbonded();
                else if (msg.action === 'set') {
                    const pairs = decodeClashPairs(msg.pairs, viewer.atomCount());
                    if (pairs === undefined) return;
                    await viewer.setNonbonded(pairs);
                }
            } else if (msg.type === 'dots' && viewer) {
                if (msg.action === 'clear') {
                    if (msg.channel !== undefined
                            && (!Number.isSafeInteger(msg.channel) || msg.channel < 0)) return;
                    await viewer.clearProbeDots(msg.channel);
                }
            } else if (msg.type === 'map_box_style' && viewer) {
                await viewer.setMapBoxStyle(msg.positive, msg.negative, msg.style);
            } else if (msg.type === 'map_box' && viewer) {
                if (msg.action === 'clear') await viewer.clearMapBox();
            } else if (msg.type === 'hotspot_volume' && viewer) {
                if (msg.action === 'clear') await viewer.clearHotspotVolume();
            } else if (msg.type === 'localres' && viewer) {
                if (msg.action === 'clear') await viewer.clearLocalresSurface();
                else if (msg.action === 'level' && finiteNumber(msg.value)) {
                    await viewer.setLocalresIso(msg.value);
                } else if (msg.action === 'downsample' && Number.isSafeInteger(msg.value)) {
                    await viewer.setLocalresDownsample(msg.value);
                } else if (msg.action === 'domain'
                        && finiteNumber(msg.lo) && finiteNumber(msg.hi)) {
                    await viewer.setLocalresDomain(msg.lo, msg.hi);
                } else if (msg.action === 'visible' && typeof msg.value === 'boolean') {
                    viewer.setLocalresVisible(msg.value);
                }
            } else if (msg.type === 'hotspot_opacity' && viewer && typeof msg.knee === 'number') {
                await viewer.setHotspotOpacity(msg.knee);
            } else if (msg.type === 'hotspot_anchors' && viewer) {
                const decoded = decodeHotspotAnchors(msg);
                if (!decoded) return;
                await viewer.setHotspotAnchors(decoded.anchors, decoded.colors);
            } else if (msg.type === 'structure_visible' && viewer && typeof msg.value === 'boolean') {
                viewer.setStructureVisible(msg.value);   // hide/show this model in place
            } else if (msg.type === 'volume_visible' && typeof msg.value === 'boolean') {
                const ref = decodeVolumeRef(msg.ref);
                if (ref === undefined) return;
                await setVolumeVisible(plugin, ref, msg.value);
            } else if (msg.type === 'volume_color' && typeof msg.ref === 'string' && typeof msg.color === 'string') {
                await setVolumeColor(plugin, msg.ref, msg.color);
            } else if (msg.type === 'volume_negative_color' && typeof msg.ref === 'string' && typeof msg.color === 'string') {
                await setVolumeNegativeColor(plugin, msg.ref, msg.color);
            } else if (msg.type === 'volume_negative_style' && typeof msg.ref === 'string' && typeof msg.style === 'string') {
                await setVolumeNegativeStyle(plugin, msg.ref, msg.style);
            } else if (msg.type === 'volume_negative_opacity' && typeof msg.opacity === 'number') {
                const ref = decodeVolumeRef(msg.ref);
                const opacity = decodeOpacity(msg.opacity);
                if (ref === undefined || opacity === undefined) return;
                applyLatest(`negopacity:${ref}`, opacity,
                            (v) => setVolumeNegativeOpacity(plugin, ref, v));
            } else if (msg.type === 'volume_reload') {
                const ref = decodeVolumeRef(msg.ref);
                if (ref === undefined) return;
                await reloadVolumeData(plugin, ref);
            } else if (msg.type === 'volume_opacity' && typeof msg.opacity === 'number') {
                const ref = decodeVolumeRef(msg.ref);   // a slider too: only its newest value is worth drawing
                const opacity = decodeOpacity(msg.opacity);
                if (ref === undefined || opacity === undefined) return;
                applyLatest(`opacity:${ref}`, opacity,
                            (v) => setVolumeOpacity(plugin, ref, v));
            } else if (msg.type === 'volume_style' && typeof msg.ref === 'string' && typeof msg.style === 'string') {
                await setVolumeStyle(plugin, msg.ref, msg.style);
            } else if (msg.type === 'camera-state') {
                // Diagnostic readback: the state the camera actually holds, as opposed
                // to what a command sent -- the gap between the two is where
                // orientation bugs live.
                const cam = plugin.canvas3d?.camera;
                // Mid-transition cam.state reads interpolated — a caller checking
                // that its orient() landed sees the take-off, not the destination.
                // The transition's target is the state the last command committed.
                const settled = cam?.transition.inTransition
                    ? cam.transition.target : cam?.state;
                const state = cam && settled ? {
                    // In-flight reads are honest but potentially torn: the pose
                    // comes from the transition target while near/far below are
                    // the live per-frame planes. Callers comparing "did it land"
                    // should poll until transitioning is false.
                    transitioning: cam.transition.inTransition,
                    target: Array.from(settled.target), position: Array.from(settled.position),
                    up: Array.from(settled.up), radius: settled.radius,
                    // `radius` is the depth slab that drives near/far — NOT how far
                    // the camera sits. The dolly distance is what a caller checking
                    // "did my focus land" needs; they diverge after any zoom.
                    distance: Math.hypot(
                        settled.position[0] - settled.target[0],
                        settled.position[1] - settled.target[1],
                        settled.position[2] - settled.target[2]),
                    radiusMax: cam.state.radiusMax,
                    near: cam.near, far: cam.far, fov: settled.fov ?? cam.state.fov,
                    viewport: { width: cam.viewport.width, height: cam.viewport.height },
                } : null;
                ws.send(JSON.stringify({ type: 'camera-state-result', reqId: msg.reqId, state }));
            } else if (msg.type === 'camera-set' && msg.state) {
                // The restore half of a saved view: put the camera back on the
                // snapshot camera-state returned. No transition -- a saved view is
                // a state, not a camera move the user watches.
                const cam = plugin.canvas3d?.camera;
                const s = msg.state as any;
                const validVec = (v: any) => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite);
                // A corrupt snapshot must not touch the camera: non-finite or
                // malformed components would stick in state (and in radiusMax) and
                // poison every later setState/restore.
                const valid = cam && validVec(s.target) && validVec(s.position) && validVec(s.up)
                    // radius is the depth slab — a ~zero value clips everything, the
                    // signature of a never-fitted camera rather than a saved view.
                    && Number.isFinite(s.radius) && s.radius > 0.05
                    // fov is RADIANS — the old < 180 bound admitted fov=100 rad,
                    // which stuck in state and broke every later reset_view.
                    && Number.isFinite(s.fov) && s.fov > 0 && s.fov < Math.PI
                    // Degenerate bases poison the camera the same way NaN does:
                    // no view axis, no up, or up parallel to the axis leaves no
                    // frame to build (figfuzz m04).
                    && (() => {
                        const axis = [s.target[0] - s.position[0], s.target[1] - s.position[1], s.target[2] - s.position[2]];
                        const an = Math.hypot(...axis), un = Math.hypot(...s.up);
                        if (an < 1e-9 || un < 1e-9) return false;
                        const cx = axis[1] * s.up[2] - axis[2] * s.up[1],
                            cy = axis[2] * s.up[0] - axis[0] * s.up[2],
                            cz = axis[0] * s.up[1] - axis[1] * s.up[0];
                        return Math.hypot(cx, cy, cz) >= 1e-9 * an * un;
                    })();
                if (valid) {
                    // A saved view is a fixed camera, so take it off the
                    // bounding-sphere leash immediately — including while the
                    // restore is waiting for geometry below, which is exactly
                    // when the first-frame auto-fit would otherwise run.
                    plugin.canvas3d!.setProps(manualCameraResetProps());
                }
                if (valid && cam) {
                    const applySnapshot = () => {
                        const snapshot: any = {
                            target: Vec3.create(s.target[0], s.target[1], s.target[2]),
                            position: Vec3.create(s.position[0], s.position[1], s.position[2]),
                            up: Vec3.create(s.up[0], s.up[1], s.up[2]),
                            radius: s.radius,
                            fov: s.fov,
                        };
                        // The transition clamps radius to radiusMax — apply a restore
                        // while radiusMax is still its 0 default and the saved radius
                        // collapses to the 0.01 floor. It is also how commits tell
                        // "framed at least once". Saved value wins; the current scene
                        // bound is the fallback, the saved radius its floor.
                        const sceneR = (plugin.canvas3d as any).boundingSphere?.radius;
                        snapshot.radiusMax = Math.max(
                            liftedRadiusMax(s.radius, 0, sceneR),
                            Number.isFinite(s.radiusMax) ? s.radiusMax : 0);
                        cam.setState(snapshot, 0);
                        // A reset requested before this message can still resolve on
                        // a later frame — a queued reset runs resolveCameraReset off
                        // the animation loop regardless of the manualReset gate, and
                        // slow first frames (shader compiles, async volume builds)
                        // can put that resolve hundreds of ms out — under heavy
                        // throttling, seconds. Re-assert past the next frame, past
                        // any reset tween already running (cameraResetDurationMs)
                        // and the build's own 400 ms camera lock, and once more for
                        // a resolve that only lands after both.
                        setTimeout(() => cam.setState(snapshot, 0), 150);
                        setTimeout(() => cam.setState(snapshot, 0), 600);
                        setTimeout(() => cam.setState(snapshot, 0), 2000);
                    };
                    const hasGeometry = () => sceneHasGeometry(
                        plugin.canvas3d?.boundingSphere?.radius,
                        (viewer as any)?.reprNodes?.length);
                    if (!hasGeometry()) {
                        // The replay of a stored camera lands before the rebuilt scene
                        // has geometry — and the first-frame auto-fit that follows
                        // would stomp a restore applied now. Hold for the fit, then
                        // take it back. Bounded: ~15 s with no geometry applies the
                        // saved view to the empty scene rather than polling forever —
                        // a restore that never lands leaves the bootstrap camera
                        // (radiusMax 0.01) in charge, and every later camera move
                        // with an explicit radius clamps to that floor.
                        let tries = 0;
                        const wait = () => {
                            if (hasGeometry() || tries++ > 300) {
                                applySnapshot();
                            } else {
                                setTimeout(wait, 50);
                            }
                        };
                        setTimeout(wait, 50);
                    } else {
                        applySnapshot();
                    }
                }
            } else if (msg.type === 'screenshot') {
                // The scene only exists here, so the picture is taken here and sent
                // back — which works for a remote viewer as much as the desktop one.
                let dataUri: string | undefined;
                let error: string | undefined;
                try {
                    dataUri = await plugin.helpers.viewportScreenshot?.getImageDataUri();
                } catch (e) {
                    error = String(e);
                }
                ws.send(JSON.stringify({ type: 'screenshot-result', reqId: msg.reqId, dataUri, error }));
            } else if (msg.type === 'query-background') {
                // The renderer's background lives here; report it so a caller can color
                // "clean" atoms to match it and let the unremarkable protein fade away.
                let color: string | undefined;
                let error: string | undefined;
                try {
                    const bg = (plugin.canvas3d?.props?.renderer as any)?.backgroundColor;
                    if (typeof bg === 'number') color = '#' + bg.toString(16).padStart(6, '0');
                } catch (e) {
                    error = String(e);
                }
                ws.send(JSON.stringify({ type: 'background-result', reqId: msg.reqId, color, error }));
            } else if (msg.type === 'background-set' && typeof msg.color === 'string') {
                // The restore half of query-background: a saved view's backdrop.
                const c = decodeColor(msg.color);
                if (c !== undefined) {
                    plugin.canvas3d?.setProps((p: Canvas3DProps) => {
                        p.renderer.backgroundColor = c;
                    });
                }
            } else if (msg.type === 'clip') {
                const slab = decodeClipSlab(msg);
                if (!slab) return;
                if (typeof msg.ref === 'string') {
                    const ref = decodeVolumeRef(msg.ref);
                    if (!ref) return;
                    if (slabIsOpen(slab)) volumeSlabs.delete(ref);
                    else volumeSlabs.set(ref, slab);
                    await setVolumeSlab(plugin, ref, slab);
                } else if ((msg.ref === undefined || msg.ref === null) && viewer) {
                    await viewer.setSlab(slab);
                }
            } else if (msg.type === 'volume_iso' && typeof msg.value === 'number') {
                const ref = decodeVolumeRef(msg.ref);
                const kind = decodeContourKind(msg.kind);
                const negative = msg.negative_value;
                if (ref === undefined || !finiteNumber(msg.value) || kind === undefined
                        || (negative !== undefined && !finiteNumber(negative))) return;
                const args = { v: msg.value, kind, neg: negative };
                applyLatest(`iso:${ref}`, args,
                            (a) => setVolumeIso(plugin, ref, a.v, a.kind, a.neg));
            } else if (msg.type === 'volume_negative_iso') {
                const ref = decodeVolumeRef(msg.ref);
                const kind = decodeContourKind(msg.kind);
                const value = msg.value === null || msg.value === undefined ? null : msg.value;
                if (ref === undefined || kind === undefined
                        || (value !== null && !finiteNumber(value))) return;
                const args = { v: value, kind };
                applyLatest(`negiso:${ref}`, args,
                            (a) => setVolumeNegativeIso(plugin, ref, a.v, a.kind));
            } else if (msg.type === 'volume_negative_visible'
                       && typeof msg.value === 'boolean') {
                const ref = decodeVolumeRef(msg.ref);
                if (ref === undefined) return;
                await setVolumeNegativeVisible(plugin, ref, msg.value);
                if (ref === isoScrollTarget) isoScrollValue = msg.value;
            } else if (msg.type === 'volume_scroll_target') {
                if (msg.ref !== null && decodeVolumeRef(msg.ref) === undefined) return;
                isoScrollTarget = msg.ref;
                isoScrollValue = isoScrollTarget
                    ? (await readVolumeIso(plugin, isoScrollTarget)) ?? null : null;
            } else if (msg.type === 'volume_position' && finiteVec(msg.position)) {
                const ref = decodeVolumeRef(msg.ref);
                if (ref === undefined) return;
                await setVolumePosition(plugin, ref, msg.position);
            } else if (msg.type === 'highlight' && viewer) {
                const indices = decodeIndexSet(msg.atoms, viewer.atomCount() - 1);
                if (indices === undefined) return;
                viewer.setHighlight(indices);
            } else if (msg.type === 'focus' && viewer) {
                if (msg.distance !== undefined
                        && (!finiteNumber(msg.distance) || msg.distance <= 0)) return;
                if (msg.frame !== undefined && typeof msg.frame !== 'boolean') return;
                const indices = decodeIndexSet(msg.atoms, viewer.atomCount() - 1);
                if (indices === undefined) return;
                await viewer.snapToTargets();  // focus the settled positions, not mid-glide
                viewer.focusIndices(indices, {
                    distance: msg.distance,
                    frame: msg.frame === true,
                });
            } else if (msg.type === 'orient' && viewer) {
                if (msg.clip !== undefined && typeof msg.clip !== 'boolean') return;
                viewer.orient(msg.target, msg.up, msg.direction, msg.radius, msg.extents,
                              msg.clip !== false);
            } else if (msg.type === 'markup' && viewer) {
                await viewer.setMarkup(msg.channel, msg.primitives);
            } else if (msg.type === 'representations' && viewer) {
                // Attach the per-atom values (received on the binary attribute
                // channel) to any attribute-colored spec before applying. The map
                // itself runs after the array check so malformed rows cannot throw
                // before setRepresentations can reject them atomically.
                if (!Array.isArray(msg.reprs)) return;
                const reprs = msg.reprs.map((r: any) =>
                    r && typeof r === 'object' && !Array.isArray(r)
                        && r.color === 'attribute' && r.attribute
                        ? { ...r, attribute: { ...r.attribute, resolved: attributeValues.get(r.attribute.key) } }
                        : r
                );
                await viewer.setRepresentations(reprs);
            } else if (msg.type === 'tug-mode') {
                if (typeof msg.enabled !== 'boolean') return;
                tugMode = msg.enabled;
                if (!tugMode) endTug();
                const canvas: HTMLCanvasElement | undefined =
                    (plugin.canvas3d as any)?.webgl?.gl?.canvas;
                if (canvas) canvas.style.cursor = tugMode ? 'grab' : '';
                if (tugMode) ws.send(JSON.stringify({ type: 'tug', action: 'arm' }));
            } else if (msg.type === 'click-mode' && viewer) {
                if (typeof msg.mode !== 'string') return;
                viewer.setClickMode(msg.mode);
            } else if (msg.type === 'primitive' && viewer) {
                const command = decodePrimitiveCommand(msg, viewer.atomCount());
                if (!command) return;
                try {
                    if (command.action === 'add') {
                        await viewer.addMeasurement(command.id, command.kind, command.groups, command.options);
                    } else if (command.action === 'remove') {
                        await viewer.removePrimitive(command.id);
                    } else {
                        await viewer.clearPrimitives();
                    }
                } catch {
                    // Mol* may still decline a well-formed measurement locus.
                }
            }
    };

    ws.onmessage = async (ev) => {
        if (typeof ev.data === 'string') {
            // Server -> client control messages (JSON text).
            let msg: any;
            try { msg = JSON.parse(ev.data); } catch { return; }
            if (!msg || typeof msg !== 'object' || Array.isArray(msg)) return;
            // Defer viewer-dependent messages that beat the (async) viewer build.
            if (VIEWER_MSG_TYPES.has(msg.type) && !viewer) {
                pendingControl.push(msg);
                return;
            }
            // Liveness probe, deliberately OFF the apply chain: everything else queues
            // behind scene work, so a stalled chain item can only be told apart from a
            // dead page by a message that does not join the queue.
            if (msg.type === 'ping') {
                ws.send(JSON.stringify({
                    type: 'pong', reqId: msg.reqId,
                    pending: chainPending,
                    busy: chainBusyLabel,
                    busyMs: chainBusySince === null ? 0 : Math.round(performance.now() - chainBusySince),
                    viewer: !!viewer,
                }));
                return;
            }
            // A screenshot waits on the chain, so it cannot queue on it: answered
            // off-chain once the work it was sent after has actually drawn.
            if (msg.type === 'screenshot') {
                void answerScreenshot(msg);
                return;
            }
            await serializeApply(() => handleControlMessage(msg), 'msg:' + msg.type);
            return;
        }
        const buffer = ev.data as ArrayBuffer;
        const tag = decodeLiveTag(buffer);
        if (tag === undefined) return;

        if (tag === TAG_TOPOLOGY) {
            if (building || viewer || buffer.byteLength <= 4) return;
            building = true;
            const bcif = new Uint8Array(buffer, 4);
            try {
                viewer = await LiveViewer.create(plugin, bcif, (info, shift) => {
                    ws.send(JSON.stringify({ type: 'pick', empty: info === null, atom: info ?? undefined, shift }));
                });
            } catch (error) {
                building = false;
                console.warn('pxviewer: malformed live topology ignored:', error);
                return;
            }
            liveViewers.add(viewer);
            viewer.serialize = serializeApply;  // subscription-driven work joins the apply chain
            viewer.onSelectionChange = (indices) => ws.send(JSON.stringify({ type: 'mouse-selection', indices }));
            (window as any).__isoApplied = () => isoApplied;
            (window as any).__dumpVol = (ref: string) => {
                const cell = findCellByTag(plugin, `mvs-ref:${ref}-repr`);
                const neg = findVolumeNegativeReprCell(plugin, ref);
                const grab = (c: any) => c && {
                    iso: c.transform?.params?.type?.params?.isoValue,
                    status: c.status,
                    // Whether this lobe is actually being drawn. A difference map has two,
                    // each hideable on its own, and "is it on screen" is otherwise only
                    // answerable by counting pixels.
                    hidden: c.state?.isHidden === true,
                };
                let stats: any = null;
                let cur: any = cell;
                for (let i = 0; i < 6 && cur; i++) {
                    const d: any = cur.obj?.data;
                    if (d?.grid?.stats) { stats = d.grid.stats; break; }
                    cur = plugin.state.data.cells.get(cur.transform.parent);
                }
                return JSON.stringify({ pos: grab(cell), neg: grab(neg), stats });
            };
            // Test hook for the rendered-app harness (QTest probes aim presses with it);
            // reads the same live coordinates and camera the fallback hit-test uses.
            (window as any).__projectAtom = (i: number) => {
                const cam = plugin.canvas3d?.camera; const v: any = viewer;
                if (!cam || !v) return null;
                const pr = cam.project(Vec4(), Vec3.create(v.cx[i], v.cy[i], v.cz[i]));  // i is wire; cx is wire-ordered
                const vp = cam.viewport;
                return { sx: (pr[0] - vp.x) / vp.width, sy: 1 - (pr[1] - vp.y) / vp.height };
            };
            viewer.onMeasure = (kind, atoms) => ws.send(JSON.stringify({ type: 'measure', kind, atoms }));
            // Harness hook: the camera's zoom-relevant state, for tests that must see why
            // a zoom gesture is (or is not) taking effect. Read-only.
            (window as any).__cameraState = () => {
                const cam = plugin.canvas3d?.camera;
                if (!cam) return null;
                const scene: any = (plugin.canvas3d as any).boundingSphere;
                return JSON.stringify({
                    distance: Vec3.distance(cam.position, cam.target),
                    radiusMax: cam.state.radiusMax,
                    radius: cam.state.radius,
                    minNear: cam.state.minNear,
                    fog: cam.state.fog,
                    sceneRadius: scene?.radius,
                });
            };
            // What the scene actually contains — the diagnostic for "the page is
            // alive but nothing drew": which cells the build committed and
            // whether the live viewer's representation nodes survived.
            (window as any).__sceneDump = () => {
                const cells: any[] = [];
                plugin.state.data.cells.forEach(c => cells.push({
                    ref: c.transform.ref, label: c.obj?.label,
                    status: c.status, hidden: c.state?.isHidden === true,
                }));
                return JSON.stringify({
                    cells, nRepr: (viewer as any)?.reprNodes?.length ?? -1,
                    hasSlab: viewer?.hasSlab?.() ?? null,
                });
            };
            building = false;
            for (const frame of pendingCoordinates.splice(0)) {
                if (frame.kind === 'full') await viewer.update(frame.coords);
                else await viewer.updateDelta(frame.indices, frame.xyz);
            }
            ws.send(JSON.stringify({ type: 'ready' }));
            // Now that the viewer exists, apply anything that arrived while building --
            // enqueued on the apply chain (in this order, ahead of anything arriving
            // from here on) rather than awaited in place, so a message landing while
            // this flush runs cannot interleave with it.
            for (const m of pendingControl.splice(0)) void serializeApply(() => handleControlMessage(m), 'msg:' + m.type);
            await serializeApply(async () => {
                const v = viewer!;
                for (const buf of pendingDots.splice(0)) await v.setProbeDots(buf, 4);
                if (pendingMapBox) { await v.setMapBox(pendingMapBox, 4); pendingMapBox = null; }
                if (pendingHotspotVolume) { await v.setHotspotVolume(pendingHotspotVolume, 4); pendingHotspotVolume = null; }
                if (pendingLocalres) {
                    await v.setLocalresPayload(pendingLocalres);
                    pendingLocalres = null;
                    ws.send(JSON.stringify({ type: 'localres-shown' }));
                }
            }, 'post-build');
        } else if (tag === TAG_FRAME) {
            // [u32 tag][u32 frameIndex][f32 * 3N]; coordinates start at byte 8.
            const coords = decodeLiveFullFrame(buffer);
            if (!coords) return;
            perf.frameReceived('full', coords.length / 3);
            quality.pingCoordinates();  // geometry is being rebuilt, not just redrawn
            if (viewer) viewer.setTargetFull(coords);  // copies into targets; no retention
            else pendingCoordinates.push({ kind: 'full', coords });
        } else if (tag === TAG_FRAME_DELTA) {
            // [u32 tag][u32 frameIndex][u32 n][u32 * n indices][f32 * 3n] — only the atoms
            // that moved, at their absolute positions. See LiveViewer.updateDelta.
            const frame = decodeLiveDeltaFrame(
                buffer, viewer ? viewer.atomCount() - 1 : undefined);
            if (!frame) return;
            perf.frameReceived('delta', frame.indices.length);
            quality.pingCoordinates();
            if (viewer) viewer.setTargetDelta(frame.indices, frame.xyz);  // copies; no retention
            else pendingCoordinates.push({ kind: 'delta', indices: frame.indices, xyz: frame.xyz });
        } else if (tag === TAG_ATTRIBUTE) {
            // [u32 tag][u32 keyLen][key utf8][pad to 4][f32 * N]. Stored regardless
            // of viewer state (it may still be building); applied when the matching
            // representation is processed. NaN = missing.
            const attribute = decodeLiveAttribute(buffer);
            if (!attribute) return;
            if (viewer && attribute.values.length !== viewer.atomCount()) return;
            attributeValues.set(attribute.key, attribute.values);
        } else if (tag === TAG_DOTS) {
            // [u32 tag][u32 channel][u32 n][per dot: 6 f32 (loc, spike) + u32 rgb].
            // Buffer per channel if the viewer is still building (dots are not a
            // droppable frame).
            if (viewer) { const v = viewer; await serializeApply(() => v.setProbeDots(buffer, 4), 'dots'); }
            else pendingDots.push(buffer);
        } else if (tag === TAG_MAP) {
            // A live density window (see viewer.setMapBox). Only the latest matters —
            // and applying each payload here (an async handler, no backpressure) let
            // box commits pile up during a drag exactly the way coordinate frames
            // once did: main thread saturated, grabs starving. One slot, one pump.
            if (viewer) {
                pendingLiveBox = buffer;
                void pumpLiveBox();
            } else pendingMapBox = buffer;
        } else if (tag === TAG_HOTSPOT_VOLUME) {
            // A validation-severity cloud (see viewer.setHotspotVolume). Like the map box,
            // only the most recent matters while the viewer is still building.
            if (viewer) { const v = viewer; await serializeApply(() => v.setHotspotVolume(buffer, 4), 'hotspot_volume'); }
            else pendingHotspotVolume = buffer;
        } else if (tag === TAG_LOCALRES) {
            // The primary map surface colored by a second grid (see viewer.setLocalresSurface).
            // Like the other volumes, only the most recent matters while the viewer is building.
            const payload = decodeLocalresPayload(buffer, 4);
            if (!payload) return;
            if (viewer) {
                const v = viewer;
                await serializeApply(async () => {
                    await v.setLocalresPayload(payload);
                    // Only after the build commits: the payload is ~128 MB and the marching
                    // cubes over it is seconds -- the app holds its busy indicator up until
                    // this arrives, so "sent" is never mistaken for "on screen and usable".
                    ws.send(JSON.stringify({ type: 'localres-shown' }));
                }, 'localres');
            } else pendingLocalres = payload;
        }
    };

    return {
        close: () => {
            window.removeEventListener('wheel', onWheel, { capture: true });
            window.removeEventListener('mousedown', onMouseDown, { capture: true });
            window.removeEventListener('mousemove', onMouseMove, { capture: true });
            window.removeEventListener('mouseup', onMouseUp, { capture: true });
            window.removeEventListener('blur', onBlur);
            cameraSub?.unsubscribe();
            viewer?.dispose();
            ws.close();
        },
    };
}
