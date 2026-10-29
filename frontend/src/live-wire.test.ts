import {
    decodeAffineGrid,
    decodeClashPairs,
    decodeClipSlab,
    decodeHotspotAnchors,
    decodeHotspotVolume,
    decodeIndexSet,
    decodeInteractionContacts,
    decodeLiveAttribute,
    decodeLiveDeltaFrame,
    decodeLiveFullFrame,
    decodeLiveTag,
    decodeLocalresPayload,
    decodeMapBox,
    decodeMarkersMessage,
    decodeMarkupPrimitives,
    decodePerfPrefs,
    decodePrimitiveCommand,
    decodeProbeDots,
    decodeRepresentationSpecs,
    decodeVolumeRef,
} from './live';

let failures = 0;
const check = (ok: boolean, what: string) => {
    if (!ok) { failures++; console.error('FAIL:', what); }
};
const rejected = (what: string, value: unknown) => check(value === undefined, `${what} accepted`);

function concat(parts: ArrayBuffer[]): ArrayBuffer {
    const total = parts.reduce((n, p) => n + p.byteLength, 0);
    const out = new Uint8Array(total);
    let p = 0;
    for (const part of parts) { out.set(new Uint8Array(part), p); p += part.byteLength; }
    return out.buffer;
}

function u32s(...values: number[]): ArrayBuffer {
    const b = new ArrayBuffer(values.length * 4);
    const dv = new DataView(b);
    values.forEach((v, i) => dv.setUint32(i * 4, v, true));
    return b;
}

function i32s(...values: number[]): ArrayBuffer {
    const b = new ArrayBuffer(values.length * 4);
    const dv = new DataView(b);
    values.forEach((v, i) => dv.setInt32(i * 4, v, true));
    return b;
}

function f32s(...values: number[]): ArrayBuffer {
    const b = new ArrayBuffer(values.length * 4);
    const dv = new DataView(b);
    values.forEach((v, i) => dv.setFloat32(i * 4, v, true));
    return b;
}

function packet(tag: number, ...parts: ArrayBuffer[]): ArrayBuffer {
    return concat([u32s(tag), ...parts]);
}

function affineGrid(nx = 2, ny = 2, nz = 2, originX = 0): ArrayBuffer {
    const count = nx * ny * nz;
    const b = new ArrayBuffer(60 + Math.max(0, count) * 4);
    const dv = new DataView(b);
    dv.setInt32(0, nx, true); dv.setInt32(4, ny, true); dv.setInt32(8, nz, true);
    dv.setFloat32(12, originX, true);
    dv.setFloat32(24, 1, true); dv.setFloat32(40, 1, true); dv.setFloat32(56, 1, true);
    for (let i = 0; i < count; i++) dv.setFloat32(60 + i * 4, i + 1, true);
    return b;
}

// Envelope: short and unknown tags are dropped before any typed-array work.
rejected('empty envelope', decodeLiveTag(new ArrayBuffer(0)));
rejected('short envelope', decodeLiveTag(new ArrayBuffer(3)));
rejected('unknown tag', decodeLiveTag(u32s(99)));
check(decodeLiveTag(u32s(4)) === 4, 'known map tag rejected');

// Full frames: exact 12-byte atom records, finite coordinates.
{
    const valid = decodeLiveFullFrame(packet(1, u32s(0), f32s(1, 2, 3)));
    check(!!valid && valid.length === 3, 'valid full frame rejected');
    rejected('unaligned full frame', decodeLiveFullFrame(packet(1, u32s(0), new Uint8Array([1]).buffer)));
    rejected('non-finite full frame', decodeLiveFullFrame(packet(1, u32s(0), f32s(1, Number.NaN, 3))));
}

// Delta frames: count, index bytes, coordinate bytes and bounds all agree.
{
    const valid = decodeLiveDeltaFrame(
        packet(5, u32s(0), u32s(1), u32s(1), f32s(4, 5, 6)), 2);
    check(!!valid && valid.indices[0] === 1 && valid.xyz[2] === 6,
          'valid delta frame rejected');
    rejected('short delta', decodeLiveDeltaFrame(
        packet(5, u32s(0), u32s(2), u32s(1), f32s(4, 5, 6)), 2));
    rejected('out-of-range delta', decodeLiveDeltaFrame(
        packet(5, u32s(0), u32s(1), u32s(4), f32s(4, 5, 6)), 2));
    rejected('non-finite delta', decodeLiveDeltaFrame(
        packet(5, u32s(0), u32s(1), u32s(1), f32s(4, Number.POSITIVE_INFINITY, 6)), 2));
}

// Attributes: key length, four-byte padding/alignment and UTF-8 are all exact.
{
    const key = new Uint8Array([98]).buffer;
    const pad = new ArrayBuffer(3);
    const valid = decodeLiveAttribute(packet(2, u32s(1), key, pad, f32s(1, 2)));
    check(!!valid && valid.key === 'b' && valid.values.length === 2,
          'valid attribute rejected');
    rejected('oversized attribute key', decodeLiveAttribute(packet(2, u32s(99))));
    rejected('invalid attribute UTF-8', decodeLiveAttribute(
        packet(2, u32s(1), new Uint8Array([0xff]).buffer, pad, f32s(1))));
    rejected('unaligned attribute values', decodeLiveAttribute(
        packet(2, u32s(1), key, pad, new Uint8Array([1, 2]).buffer)));
}

// Probe dots: channel/count and every six-float color row must match the byte length.
{
    const row = concat([f32s(1, 2, 3, 1, 2, 3), u32s(0xff0000)]);
    const valid = decodeProbeDots(packet(3, u32s(2, 1), row), 4);
    check(!!valid && valid.channel === 2 && valid.locs.length === 3 && valid.rgb[0] === 0xff0000,
          'valid dots rejected');
    rejected('short dot payload', decodeProbeDots(packet(3, u32s(2, 1), row.slice(0, 24)), 4));
    rejected('non-finite dot', decodeProbeDots(
        packet(3, u32s(2, 1), concat([f32s(1, Number.NaN, 3, 1, 2, 3), u32s(0)])), 4));
    rejected('trailing dot bytes', decodeProbeDots(packet(3, u32s(2, 0), new ArrayBuffer(1)), 4));
}

// Shared affine grids: positive dimensions, finite nonzero steps and exact f32 payload.
{
    const valid = decodeAffineGrid(affineGrid(), 0);
    check(!!valid && valid.grid.nx === 2 && valid.grid.values.length === 8,
          'valid affine grid rejected');
    rejected('zero grid dimension', decodeAffineGrid(affineGrid(0), 0));
    rejected('short affine values', decodeAffineGrid(affineGrid().slice(0, 64), 0));
    const badStep = affineGrid();
    new DataView(badStep).setFloat32(24, Number.NaN, true);
    rejected('non-finite affine step', decodeAffineGrid(badStep, 0));
}

// Live map and hotspot payloads: their controls are checked before grid state mutates.
{
    const map = decodeMapBox(packet(4, u32s(1), f32s(3), affineGrid()), 4);
    check(!!map && map.level === 3 && map.values.length === 8, 'valid map box rejected');
    rejected('unknown map flags', decodeMapBox(packet(4, u32s(2), f32s(3), affineGrid()), 4));
    rejected('non-positive map level', decodeMapBox(packet(4, u32s(1), f32s(0), affineGrid()), 4));

    const hotspot = decodeHotspotVolume(packet(6, f32s(0.25, 6), affineGrid()), 4);
    check(!!hotspot && hotspot.cutFrac === 0.25, 'valid hotspot payload rejected');
    rejected('out-of-range hotspot cut', decodeHotspotVolume(
        packet(6, f32s(2, 6), affineGrid()), 4));
    rejected('zero hotspot steps', decodeHotspotVolume(
        packet(6, f32s(0.25, 0), affineGrid()), 4));
}

// Localres: palette bytes and two co-registered grids are exact before marching cubes.
{
    const valid = decodeLocalresPayload(
        packet(7, f32s(1, 2, 8), u32s(2, 0xff0000, 0x0000ff), affineGrid(), affineGrid()), 4);
    check(!!valid && valid.palette.length === 2 && valid.A.nx === 2,
          'valid localres payload rejected');
    rejected('bad localres domain', decodeLocalresPayload(
        packet(7, f32s(1, 8, 2), u32s(0), affineGrid(), affineGrid()), 4));
    rejected('out-of-range palette color', decodeLocalresPayload(
        packet(7, f32s(1, 2, 8), u32s(1, 0x1000000), affineGrid(), affineGrid()), 4));
    rejected('mismatched localres grids', decodeLocalresPayload(
        packet(7, f32s(1, 2, 8), u32s(0), affineGrid(), affineGrid(3)), 4));
    rejected('trailing localres bytes', decodeLocalresPayload(
        packet(7, f32s(1, 2, 8), u32s(0), affineGrid(), affineGrid(), new ArrayBuffer(4)), 4));
}

// Index sets: malformed shapes and ranges never enumerate, while a valid empty
// set remains distinct from an invalid payload.
check(decodeIndexSet({ list: [0, 2, 4] }, 4)?.join(',') === '0,2,4', 'index list rejected');
check(decodeIndexSet({ runs: [[1, 2], [4, 4]] }, 4)?.join(',') === '1,2,4',
      'index runs rejected');
check(decodeIndexSet({ list: [] }, 4)?.length === 0, 'valid empty index set rejected');
for (const bad of [
    'x', {}, { list: '12' }, { list: [true] }, { list: [-1] }, { list: [5] },
    { runs: 'x' }, { runs: [[2, 1]] }, { runs: [[0, 5]] },
    { runs: [[0, 4], [3, 4]] }, { list: [], runs: [] }, [0, 1],
]) {
    rejected(`malformed index set ${JSON.stringify(bad)}`,
             decodeIndexSet(bad as any, 4));
}

// JSON volume and clip controls: refs and slab fields stay literal, never coerced.
{
    check(decodeVolumeRef('map-1') === 'map-1', 'volume ref rejected');
    for (const ref of ['', 0, null, {}, []]) rejected('volume ref', decodeVolumeRef(ref));

    const slab = decodeClipSlab({
        front: 0.2, back: 0.8, radius: 5, center: [1, 2, 3], depth: 20,
    });
    check(!!slab && slab.front === 0.2 && slab.center?.[2] === 3,
          'valid clip slab rejected');
    for (const bad of [
        { front: -0.1 }, { back: 1.1 }, { front: 0.8, back: 0.2 },
        { radius: 0 }, { radius: '10' }, { center: [1, 2] },
        { center: [1, Number.NaN, 3] }, { depth: -1 },
    ]) rejected('clip slab', decodeClipSlab(bad));
}

// Overlay payloads: whole rows are valid before any hit-test or Mol* state changes.
{
    const markers = decodeMarkersMessage({
        type: 'markers', radius: 0.75,
        markers: [{ id: 'site', position: [1, 2, 3] }],
    });
    check(!!markers && markers.markers.length === 1, 'valid markers rejected');
    for (const bad of [
        { markers: [], radius: 0 },
        { markers: 'x', radius: 1 },
        { markers: [{ id: '', position: [0, 0, 0] }], radius: 1 },
        { markers: [{ id: 'm', position: [0, 0, 0] },
                    { id: 'm', position: [1, 0, 0] }], radius: 1 },
        { markers: [{ id: 'm', position: [0, 0, Infinity] }], radius: 1 },
    ]) rejected('markers', decodeMarkersMessage(bad));

    const contacts = decodeInteractionContacts(
        [{ kind: 'hydrogen-bond', a: 2, b: 0, description: 'backbone' }], 3);
    check(!!contacts && contacts[0].a === 0 && contacts[0].b === 2,
          'valid interactions rejected');
    for (const bad of [
        'x', [{ kind: 'salt', a: 0, b: 1 }], [{ kind: 'hydrogen-bond', a: 1, b: 1 }],
        [{ kind: 'hydrogen-bond', a: 0, b: 3 }],
        [{ kind: 'hydrogen-bond', a: 0, b: true }],
        [{ kind: 'hydrogen-bond', a: 0, b: 1, description: 2 }],
    ]) rejected('interaction contacts', decodeInteractionContacts(bad, 3));

    check(decodeClashPairs([{ a: 2, b: 0 }, { a: 0, b: 2 }], 3)?.length === 1,
          'valid clash pair rejected');
    for (const bad of [
        [{ a: 1, b: 1 }], [{ a: -1, b: 2 }], [{ a: '0', b: 2 }],
    ]) rejected('clash pairs', decodeClashPairs(bad, 3));

    const anchors = decodeHotspotAnchors({
        anchors: { yellow: 0.2, orange: 0.5, red: 0.9 },
        colors: [[0xff0000, 0.2], [0x00ff00, 0.8]],
    });
    check(!!anchors && anchors.anchors?.red === 0.9, 'valid hotspot anchors rejected');
    for (const bad of [
        { anchors: { yellow: 0.8, orange: 0.5, red: 0.9 } },
        { anchors: { yellow: 0.2, orange: 0.5, red: 1.1 } },
        { anchors: { yellow: 0.2, orange: 0.5, red: 0.9, blue: 0.1 } },
        { colors: [[0xff0000, 0.8], [0x00ff00, 0.2]] },
        { colors: [[0x1000000, 0.5]] },
        { colors: [['red', 0.5]] },
    ]) rejected('hotspot anchors', decodeHotspotAnchors(bad));
}

// Primitive commands and markup are decoded before existing nodes can be removed.
{
    const command = decodePrimitiveCommand({
        type: 'primitive', action: 'add', id: 'd1', kind: 'distance',
        groups: [[0], [2]], options: { label: false, opacity: 0.4 },
    }, 3);
    check(command?.action === 'add' && command.groups.length === 2,
          'valid primitive rejected');
    check(decodePrimitiveCommand({ type: 'primitive', action: 'clear' }, 3)?.action === 'clear',
          'valid primitive clear rejected');
    const label = decodePrimitiveCommand({
        type: 'primitive', action: 'add', id: 'l1', kind: 'label',
        groups: [[0]], options: { text: 'site', size: 0.6 },
    }, 3);
    check(label?.action === 'add' && label.options.size === 0.6,
          'label size option dropped');
    for (const bad of [
        { action: 'remove' },
        { action: 'add', id: '', kind: 'distance', groups: [[0], [1]] },
        { action: 'add', id: 'x', kind: 'bond', groups: [[0], [1]] },
        { action: 'add', id: 'x', kind: 'distance', groups: [[0]] },
        { action: 'add', id: 'x', kind: 'distance', groups: [[0], [3]] },
        { action: 'add', id: 'x', kind: 'distance', groups: [[0], [1]] },
        { action: 'add', id: 'x', kind: 'label', groups: [[0]], options: {} },
        { action: 'add', id: 'x', kind: 'distance', groups: [[0], [1]],
          options: { opacity: 2 } },
        { action: 'add', id: 'x', kind: 'label', groups: [[0]],
          options: { text: 't', size: 0 } },
        { action: 'add', id: 'x', kind: 'label', groups: [[0]],
          options: { text: 't', size: -1 } },
        { action: 'add', id: 'x', kind: 'label', groups: [[0]],
          options: { text: 't', size: 'big' } },
        { action: 'add', id: 'x', kind: 'label', groups: [[0]],
          options: { text: 't', size: Number.NaN } },
    ]) rejected('primitive command', decodePrimitiveCommand(bad, 3));

    const markup = decodeMarkupPrimitives([
        { kind: 'dots', color: [255, 0, 0], points: [[0, 1, 2]] },
        { kind: 'vectors', color: [0, 255, 0], width: 2,
          segments: [[[0, 0, 0], [1, 0, 0]]] },
        { kind: 'balls', color: [0, 0, 255], balls: [[[1, 2, 3], 0.5]] },
        { kind: 'triangles', color: [255, 255, 255], alpha: 0.5,
          triangles: [[[0, 0, 0], [1, 0, 0], [0, 1, 0]]] },
    ]);
    check(markup?.length === 4, 'valid markup rejected');
    for (const bad of [
        [{ kind: 'labels', color: [255, 255, 255], points: [] }],
        [{ kind: 'dots', color: [255, 0], points: [] }],
        [{ kind: 'dots', color: [255, 0, 300], points: [] }],
        [{ kind: 'dots', color: [255, 0, 0], points: [[0, 0]] }],
        [{ kind: 'vectors', color: [255, 0, 0], segments: [[[0, 0, 0]]] }],
        [{ kind: 'balls', color: [255, 0, 0], balls: [[[0, 0, 0], -1]] }],
        [{ kind: 'triangles', color: [255, 0, 0],
           triangles: [[[0, 0, 0], [1, 0, 0], [0, Number.NaN, 0]]] }],
        [{ kind: 'dots', color: [255, 0, 0], points: [], off: 'yes' }],
        [{ kind: 'dots', color: [255, 0, 0], points: [], alpha: 1.5 }],
    ]) rejected('markup primitives', decodeMarkupPrimitives(bad));
}

// Performance controls: only real Mol* pass names and finite JSON params apply.
{
    const prefs = decodePerfPrefs({
        type: 'perf_prefs', overlay: true, occlusionOff: false, pixelScale: 1.5,
        post: {
            occlusion: 'on',
            antialiasing: { name: 'smaa', params: { enabled: true } },
            background: { variant: { name: 'off', params: {} } },
        },
        illumination: { enabled: true, maxIterations: 2 },
    });
    check(!!prefs && prefs.pixelScale === 1.5 && prefs.post.occlusion === 'on',
          'valid perf prefs rejected');
    for (const bad of [
        { type: 'perf_prefs', overlay: 'yes' },
        { type: 'perf_prefs', pixelScale: 0 },
        { type: 'perf_prefs', pixelScale: Number.NaN },
        { type: 'perf_prefs', post: { nonsense: 'on' } },
        { type: 'perf_prefs', post: { occlusion: 'smaa' } },
        { type: 'perf_prefs', post: { antialiasing: 'on' } },
        { type: 'perf_prefs', post: { outline: { name: 'bogus' } } },
        { type: 'perf_prefs', post: { outline: { params: 'bad' } } },
        { type: 'perf_prefs', illumination: 'yes' },
        { type: 'perf_prefs', nonsense: true },
    ]) rejected('perf prefs', decodePerfPrefs(bad));
    rejected('prototype pollution params', decodePerfPrefs(JSON.parse(
        '{"type":"perf_prefs","post":{"occlusion":{"name":"on","params":{"__proto__":{"x":1}}}}}')) as any);
}

// Representation specs: the whole replacement list validates before existing
// representation nodes are deleted or rebuilt.
{
    const valid = decodeRepresentationSpecs([
        { id: 'r1', type: 'cartoon', color: 'element-symbol',
          on: { list: [0, 2] }, opacity: 0.8, params: { aspectRatio: 2 } },
        { id: 'r2', type: 'ball-and-stick', color: 'attribute', attribute: {
            name: 'bfactor', key: 'attr-1', domain: [0, 10], palette: 'turbo',
            resolved: new Float32Array(3),
        } },
    ], 3);
    check(!!valid && valid.length === 2 && valid[1].attribute.resolved.length === 3,
          'valid representation specs rejected');
    for (const bad of [
        'x', [{}], [{ id: 'r', type: 'isosurface' }],
        [{ id: '', type: 'cartoon' }],
        [{ id: 'r', type: 'cartoon', on: { list: [3] } }],
        [{ id: 'r', type: 'cartoon' }, { id: 'r', type: 'spacefill' }],
        [{ id: 'r', type: 'cartoon', colorValue: 'bogus' }],
        [{ id: 'r', type: 'cartoon', opacity: '0.5' }],
        [{ id: 'r', type: 'cartoon', params: { bad: Number.NaN } }],
        [{ id: 'r', type: 'cartoon', color: 'attribute' }],
        [{ id: 'r', type: 'cartoon', color: 'attribute', attribute: {
            name: 'bfactor', key: 'attr-1', domain: [10, 0], palette: 'turbo' } }],
        [{ id: 'r', type: 'cartoon', color: 'attribute', attribute: {
            name: 'bfactor', key: 'attr-1', domain: [0, 10], palette: ['bogus'] } }],
        [{ id: 'r', type: 'cartoon', color: 'attribute', attribute: {
            name: 'bfactor', key: 'attr-1', domain: [0, 10], palette: '' } }],
        [{ id: 'r', type: 'cartoon', color: 'attribute', attribute: {
            name: 'bfactor', key: 'attr-1', domain: [0, 10], palette: {} } }],
        [{ id: 'r', type: 'cartoon', color: 'attribute', attribute: {
            name: 'bfactor', key: 'attr-1', domain: [0, 10], palette: 'turbo',
            resolved: new Float32Array(2) } }],
    ]) rejected('representation specs', decodeRepresentationSpecs(bad, 3));
    rejected('prototype pollution repr params', decodeRepresentationSpecs([JSON.parse(
        '{"id":"r","type":"cartoon","params":{"__proto__":{"x":1}}}')], 3));
}

if (failures > 0) throw new Error(`${failures} live-wire decoder failures`);
console.log('OK (live wire boundaries)');
