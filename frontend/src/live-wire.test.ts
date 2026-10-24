import {
    decodeAffineGrid,
    decodeHotspotVolume,
    decodeIndexSet,
    decodeLiveAttribute,
    decodeLiveDeltaFrame,
    decodeLiveFullFrame,
    decodeLiveTag,
    decodeLocalresPayload,
    decodeMapBox,
    decodeProbeDots,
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

// Index sets: malformed shapes and ranges never enumerate.
check(decodeIndexSet({ list: [0, 2, 4] }, 4).join(',') === '0,2,4', 'index list rejected');
check(decodeIndexSet({ runs: [[1, 2], [4, 4]] }, 4).join(',') === '1,2,4',
      'index runs rejected');
for (const bad of [
    'x', {}, { list: '12' }, { list: [true] }, { list: [-1] }, { list: [5] },
    { runs: 'x' }, { runs: [[2, 1]] }, { runs: [[0, 5]] },
    { runs: [[0, 4], [3, 4]] }, { list: [], runs: [] }, [0, 1],
]) {
    check(decodeIndexSet(bad as any, 4).length === 0, `malformed index set accepted: ${JSON.stringify(bad)}`);
}

if (failures > 0) throw new Error(`${failures} live-wire decoder failures`);
console.log('OK (live wire boundaries)');
