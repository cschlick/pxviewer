import { useEffect } from 'react';
import { createRoot } from 'react-dom/client';
import { MolViewSpecBehavior } from 'molstar/lib/extensions/mvs/behavior';
import { useCreatePluginViewModel } from 'molstar/lib/extensions/plugin/hooks/use-view-model';
import { PluginCanvas } from 'molstar/lib/extensions/plugin/react';
import { loadMVSFromUrl, loadPdb } from 'molstar/lib/extensions/plugin/loaders';
import { PluginSpec } from 'molstar/lib/mol-plugin/spec';
import { DefaultFocusLociBindings } from 'molstar/lib/mol-plugin/behavior/dynamic/camera';
import { Binding } from 'molstar/lib/mol-util/binding';
import { connectLive, markVolumeReprsUnpickable } from './live';

const DEFAULT_WS = 'ws://127.0.0.1:8787';

function App() {
    const model = useCreatePluginViewModel({
        spec: (s) => {
            // Keep Mol*'s click-to-focus representation available, but start with all of its
            // visual components disabled. Settings can opt back into the native target +
            // 5 Å surroundings ball-and-stick view at runtime. Its interaction component is
            // deliberately governed separately by the model's Show menu.
            // Camera focus and focus state remain Mol* defaults independently of this.
            s.behaviors = s.behaviors.map((b: any) =>
                b?.transformer?.id === 'ms-plugin.create-structure-focus-representation'
                    ? { ...b, defaultParams: { ...(b.defaultParams || {}), components: [] } }
                    : b);
            // Mol*'s FocusLoci behavior owns two click gestures we do not want: reset
            // the camera on an empty click (a stray background click threw the view
            // away), and center-focus on an atom click (its framing — Python drives
            // the camera from pick events through pxviewer's own selection pipeline
            // instead, so a click and a typed selection frame identically). Blank all
            // of its bindings.
            s.behaviors = s.behaviors.map((b: any) =>
                b?.transformer?.id === 'ms-plugin.camera-focus-loci'
                    ? { ...b, defaultParams: { ...(b.defaultParams || {}), bindings: {
                          ...DefaultFocusLociBindings,
                          clickCenterFocus: Binding.Empty,
                          clickCenterFocusSelectMode: Binding.Empty,
                          clickResetCameraOnEmpty: Binding.Empty,
                          clickResetCameraOnEmptySelectMode: Binding.Empty,
                      } } }
                    : b);
            s.behaviors.push(MolViewSpecBehavior);
            // Mol*'s computed `Interactions` behavior is deliberately absent: it would
            // install the contact-inference custom prop, its 'interactions' repr, and
            // hover labels that report inferred contact types — content that does not
            // come out of a cctbx object. Python's `set_interactions` draws through the
            // `CustomInteractions`/`InteractionsShape` transforms instead, which render
            // only the pairs supplied.
            // No XYZ axes indicator — off from the start (in the default props, so it never
            // flashes on a fresh page), and there is no toggle for it. Mol*'s own
            // background is a warm off-white (#fcfbf9); pure white reads better in
            // screenshots and saved figures.
            // Mol*'s marker colors: pink for the hover highlight, green for the
            // selection — and a clicked atom is always hovered, so with the default
            // priority (highlight wins) a just-clicked atom renders pink even though
            // it is selected. Select wins instead: the selection is the meaningful
            // state; the hover edge still marks unselected atoms.
            s.canvas3d = { ...(s.canvas3d || {}),
                camera: { helper: { axes: { name: 'off', params: {} } } },
                renderer: { backgroundColor: 0xffffff, markerPriority: 2 } } as any;
            return s;
        },
    });

    useEffect(() => {
        const params = new URLSearchParams(window.location.search);
        // `?ws=ws://host:port` streams live coordinates from a Python LiveSession
        // and can also drive per-volume color/opacity commands. Several may be given
        // comma-separated — each becomes an independent structure in the one plugin
        // (multi-model). `?mvsj=path/to/scene.mvsj` loads a static MVSJ scene (e.g. a
        // volume demo). With no `ws`/`mvsj` we fall back to a static PDB so the page
        // is never blank.
        const mvsjParam = params.get('mvsj');
        const wsParam = params.get('ws');

        let liveHandles: ReturnType<typeof connectLive>[] = [];

        const setup = async () => {
            if (mvsjParam !== null) {
                const url = mvsjParam === '' ? 'volume.mvsj' : mvsjParam;
                await loadMVSFromUrl(model.plugin, url, 'mvsj');
                // Maps must not steal identify() hits from atoms (refine-drag's hit
                // test), and nothing in this app acts on a picked volume.
                markVolumeReprsUnpickable(model.plugin);
            }
            if (wsParam !== null) {
                const urls = wsParam.split(',').map((u) => u.trim()).filter(Boolean);
                liveHandles = (urls.length ? urls : [DEFAULT_WS]).map((url) => connectLive(model.plugin, url));
            }
            if (mvsjParam === null && wsParam === null) {
                loadPdb(model.plugin, '1tqn');
            }
        };

        // Expose the plugin for headless render/verification harnesses (opt-in via ?debug).
        if (params.has('debug')) (window as any).__pxviewer_plugin = model.plugin;
        setup();

        return () => {
            liveHandles.forEach((h) => h.close());
        };
    }, [model]);

    return (
        <div style={{ position: 'absolute', inset: 0 }}>
            <PluginCanvas model={model} />
        </div>
    );
}

createRoot(document.getElementById('app')!).render(<App />);
