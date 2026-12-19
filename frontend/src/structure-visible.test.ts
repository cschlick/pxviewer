import { modelOverlayRoots } from './live';

// Hiding a model takes its overlays with it, but never a loaded map: the
// resolution-colored surface is the map's own drawing, under the map's checkbox.
const node = (ref: string) => ({ ref });
const viewer: any = {
    interactionsNode: node('interactions'), clashesNode: node('clashes'),
    nonbondedNode: node('nonbonded'), mapVolume: node('map-window'),
    hotspotVolume: node('hotspot-volume'), hotspotRepr: node('hotspot-repr'),
    localresSurface: node('localres'),
    primitives: new Map([['p', node('primitive')]]),
    probeChannels: new Map([[0, [node('probe')]]]),
    markupChannels: new Map([[0, [node('markup')]]]),
};
const refs = modelOverlayRoots(viewer).map(n => (n as any)?.ref);
if (refs.includes('localres')) {
    throw new Error('the model checkbox must not drive the resolution-colored map');
}
for (const want of ['interactions', 'clashes', 'nonbonded', 'map-window', 'hotspot-volume',
                    'hotspot-repr', 'primitive', 'probe', 'markup']) {
    if (!refs.includes(want)) throw new Error(`model overlay ${want} no longer follows the model`);
}
console.log('OK (structure visibility)');
