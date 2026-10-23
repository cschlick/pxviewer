"""CLI entry point for pxviewer."""

import argparse
import math
import operator
import sys
import time

import numpy as np

from .api import create_example_view, create_volume_view_from_data
from .appserver import announce_viewer, stop_all, stop_frontend, _validated_endpoint
from .cctbx_io import _normalized_filesystem_path, _normalized_output_path
from .demos import DEMOS, list_demos, run_demo
from .live import LiveSession, oscillating_frames
from .volume import _positive_spacing
from .volume_demos import (
    _normalized_demo_name,
    _normalized_shape,
    create_volume_demo,
    list_volume_demos,
    run_live_volume_demo,
    run_volume_demo,
)
from .webapp import run_webapp


def _demo_sites(n: int) -> np.ndarray:
    """A simple linear chain of carbons, one per angstrom along +x."""
    return np.stack([np.arange(n, dtype=float), np.zeros(n), np.zeros(n)], axis=1)


def _positive_int(value, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a positive integer, got {value!r}")
    try:
        number = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a positive integer, got {value!r}") from exc
    if number <= 0:
        raise ValueError(f"{label} must be a positive integer, got {value!r}")
    return int(number)


def _positive_finite(value, label: str) -> float:
    if isinstance(value, (bool, str, bytes)):
        raise ValueError(f"{label} must be a positive number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a positive number, got {value!r}") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{label} must be a positive number, got {value!r}")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description="pxviewer Python API CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    view = subparsers.add_parser(
        "create-example-view",
        help="Create an example MVSJ scene from a structure URL",
    )
    view.add_argument(
        "--url",
        default="https://www.ebi.ac.uk/pdbe/entry-files/1cbs.bcif",
        help="URL to a BCIF structure file",
    )
    view.add_argument("--output", "-o", default="scene.mvsj", help="Output MVSJ file path")

    vol = subparsers.add_parser(
        "create-volume-view",
        help="Create an example MVSJ scene for a generated volume",
    )
    vol.add_argument("--output-mrc", default="volume.mrc", help="Output MRC file path")
    vol.add_argument("--output-mvsj", default="volume.mvsj", help="Output MVSJ file path")
    vol.add_argument("--voxel-size", type=float, default=1.0, help="Isotropic voxel size in Angstroms")
    vol.add_argument("--isovalue", type=float, default=2.0, help="Isovalue for the isosurface")
    vol.add_argument("--isovalue-kind", choices=["absolute", "relative"], default="relative", help="Whether the isovalue is absolute or relative (sigma)")

    demo = subparsers.add_parser(
        "serve-demo",
        help="Stream an oscillating demo structure over WebSocket for the live frontend",
    )
    demo.add_argument("--host", default="127.0.0.1", help="Host to bind")
    demo.add_argument("--port", type=int, default=8787, help="Port to bind")
    demo.add_argument("--atoms", type=int, default=24, help="Number of atoms in the demo chain")
    demo.add_argument("--fps", type=float, default=30.0, help="Frames per second to stream")
    demo.add_argument("--http-port", type=int, default=5173, help="Port for the bundled frontend server")
    demo.add_argument("--no-frontend", action="store_true", help="Do not serve the frontend (connect manually)")

    run = subparsers.add_parser(
        "demo",
        help="Run a narrated, slowed-down demo for the live frontend",
    )
    run.add_argument("name", nargs="?", help="Demo to run; omit to list available demos")
    run.add_argument("--host", default="127.0.0.1", help="Host to bind")
    run.add_argument("--port", type=int, default=8787, help="Port to bind")
    run.add_argument("--fps", type=float, default=30.0, help="Frames per second within each motion")
    run.add_argument("--http-port", type=int, default=5173, help="Port for the bundled frontend server")
    run.add_argument("--no-frontend", action="store_true", help="Do not serve the frontend (connect manually)")

    vol = subparsers.add_parser(
        "volume-demo",
        help="Generate and serve a static volume demo",
    )
    vol.add_argument("name", nargs="?", help="Demo to run; omit to list available demos")
    vol.add_argument("--host", default="127.0.0.1", help="Host to bind")
    vol.add_argument("--port", type=int, default=5173, help="Port for the bundled frontend server")
    vol.add_argument("--voxel-size", type=float, default=1.0, help="Isotropic voxel size in Angstroms")
    vol.add_argument("--shape", type=int, nargs=3, default=[32, 32, 32], help="Volume grid shape (x y z)")
    vol.add_argument("--output-dir", help="Write volume.mrc and volume.mvsj here and exit without serving")
    vol.add_argument("--no-serve", action="store_true", help="Write files and exit without serving")

    live_vol = subparsers.add_parser(
        "live-volume-demo",
        help="Serve a two-volume scene and live-cycle colors and opacities",
    )
    live_vol.add_argument("--host", default="127.0.0.1", help="Host to bind")
    live_vol.add_argument("--http-port", type=int, default=5173, help="Port for the bundled frontend server")
    live_vol.add_argument("--ws-port", type=int, default=0, help="Port for the WebSocket control channel (0 = ephemeral)")
    live_vol.add_argument("--voxel-size", type=float, default=1.0, help="Isotropic voxel size in Angstroms")
    live_vol.add_argument("--shape", type=int, nargs=3, default=[32, 32, 32], help="Volume grid shape (x y z)")
    live_vol.add_argument("--period", type=float, default=2.0, help="Seconds between color/opacity updates")

    model = subparsers.add_parser(
        "model",
        help="Read a model file with cctbx and stream it live to the frontend",
    )
    model.add_argument("path", help="Path to a model file (PDB or mmCIF)")
    model.add_argument("--host", default="127.0.0.1", help="Host to bind")
    model.add_argument("--port", type=int, default=8787, help="WebSocket port (0 = ephemeral)")
    model.add_argument("--http-port", type=int, default=5173, help="Port for the bundled frontend server")
    model.add_argument("--no-frontend", action="store_true", help="Do not serve the frontend (connect manually)")

    webapp = subparsers.add_parser(
        "webapp",
        help="Serve the pxviewer webapp in a browser",
    )
    webapp.add_argument("--host", default="127.0.0.1", help="Host to bind")
    webapp.add_argument("--port", type=int, default=5173, help="Port for the webapp server")
    webapp.add_argument("--no-browser", action="store_true", help="Do not open a browser automatically")

    desktop = subparsers.add_parser(
        "desktop",
        help="Open the pxviewer webapp in a PyQt webview",
    )
    desktop.add_argument("--host", default="127.0.0.1", help="Host to bind")
    desktop.add_argument("--port", type=int, default=5173, help="Port for the embedded webapp server")
    desktop.add_argument(
        "--mcp-port", type=int, default=None,
        help="Port for the MCP HTTP endpoint agents attach to "
             "(default 8753, PXVIEWER_MCP_PORT overrides; PXVIEWER_MCP=0 disables)")
    desktop.add_argument(
        "--gpu", choices=["auto", "hardware", "software"], default=None,
        help="WebGL backend: auto (detect, fall back to software), hardware (force GPU, "
             "show raw errors), software (force SwiftShader). Default auto; also "
             "settable with PXVIEWER_GPU.")

    subparsers.add_parser(
        "mcp",
        help="Run an MCP server that drives a live pxviewer session "
             "(opens the real desktop windows)")

    subparsers.add_parser(
        "install-desktop-entry",
        help="Install a Linux .desktop file so the launcher shows pxviewer's icon")

    args = parser.parse_args()

    if args.command == "create-example-view":
        output = _normalized_output_path(args.output, "MVSJ output path")
        mvsj = create_example_view(args.url)
        output.write_text(mvsj, encoding="utf-8")
        print(f"Wrote {output}")

    elif args.command == "create-volume-view":
        mrc_output = _normalized_output_path(args.output_mrc, "volume output path")
        mvsj_output = _normalized_output_path(args.output_mvsj, "MVSJ output path")
        _positive_spacing(args.voxel_size)
        shape = (32, 32, 32)
        x = np.linspace(-1.5, 1.5, shape[2])
        y = np.linspace(-1.5, 1.5, shape[1])
        z = np.linspace(-1.5, 1.5, shape[0])
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        data = np.exp(-(X**2 + Y**2 + Z**2)) * 5.0
        create_volume_view_from_data(
            data,
            mrc_path=mrc_output,
            mvsj_path=mvsj_output,
            write_kwargs={"voxel_size": args.voxel_size, "data_order": "xyz"},
            view_kwargs={"isosurface_value": args.isovalue, "isosurface_kind": args.isovalue_kind, "color": "gold"},
        )
        print(f"Wrote {mrc_output} and {mvsj_output}")

    elif args.command == "serve-demo":
        _validated_endpoint(args.host, args.port)
        _validated_endpoint(args.host, args.http_port)
        atoms = _positive_int(args.atoms, "atom count")
        fps = _positive_finite(args.fps, "frame rate")
        sites = _demo_sites(atoms)
        session = LiveSession.from_sites(sites)
        session.on_pick(lambda info: print(f"picked: {info}"))
        session.start(host=args.host, port=args.port)
        url = f"ws://{args.host}:{session.port}"
        print(f"pxviewer live demo streaming at {url}")
        httpd = announce_viewer(args.host, url, http_port=args.http_port, serve=not args.no_frontend)
        print("Press Ctrl-C to stop.")
        delay = 1.0 / fps
        try:
            for frame in oscillating_frames(sites):
                session.push(frame)
                time.sleep(delay)
        except KeyboardInterrupt:
            print("\nstopping...")
        finally:
            stop_all(session.stop, lambda: stop_frontend(httpd))

    elif args.command == "demo":
        if not args.name:
            print("Available demos:\n")
            for name, description in list_demos():
                print(f"  {name:10s} {description}")
            print("\nRun one with:  python -m pxviewer demo <name>")
            return
        run_demo(
            args.name,
            host=args.host,
            port=args.port,
            fps=args.fps,
            http_port=args.http_port,
            serve_frontend=not args.no_frontend,
        )

    elif args.command == "volume-demo":
        if not args.name:
            print("Available volume demos:\n")
            for name, description in list_volume_demos():
                print(f"  {name:10s} {description}")
            print("\nRun one with:  python -m pxviewer volume-demo <name>")
            return

        _normalized_demo_name(args.name, cli=True)
        shape = _normalized_shape(args.shape)
        _positive_spacing(args.voxel_size)
        if args.output_dir:
            out = _normalized_filesystem_path(
                args.output_dir, "volume demo output directory")
            if out.exists() and not out.is_dir():
                raise ValueError(
                    f"volume demo output directory is a file: {out}")
            out.mkdir(parents=True, exist_ok=True)
            create_volume_demo(
                args.name,
                mrc_path=out / "volume.mrc",
                mvsj_path=out / "volume.mvsj",
                voxel_size=args.voxel_size,
                shape=shape,
            )
            print(f"Wrote {out / 'volume.mrc'} and {out / 'volume.mvsj'}")
            return

        run_volume_demo(
            args.name,
            host=args.host,
            port=args.port,
            voxel_size=args.voxel_size,
            shape=shape,
            serve=not args.no_serve,
        )

    elif args.command == "live-volume-demo":
        run_live_volume_demo(
            host=args.host,
            http_port=args.http_port,
            ws_port=args.ws_port,
            voxel_size=args.voxel_size,
            shape=tuple(args.shape),
            period=args.period,
        )

    elif args.command == "model":
        from . import cctbx_io

        _validated_endpoint(args.host, args.port)
        _validated_endpoint(args.host, args.http_port)
        session = LiveSession.from_model_file(args.path)
        session.start(host=args.host, port=args.port)
        if cctbx_io.model_is_polymer(session.model):
            session.set_representation("cartoon", color="secondary-structure")
        url = f"ws://{args.host}:{session.port}"
        print(f"\n{args.path}: {session._n_atoms} atoms, streaming live at {url}")
        httpd = announce_viewer(args.host, url, http_port=args.http_port, serve=not args.no_frontend)
        print("Press Ctrl-C to stop.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nstopping...")
        finally:
            stop_all(session.stop, lambda: stop_frontend(httpd))

    elif args.command == "webapp":
        run_webapp(host=args.host, port=args.port, open_browser=not args.no_browser)

    elif args.command == "desktop":
        from .desktop import run_desktop
        sys.exit(run_desktop(host=args.host, port=args.port, gpu=args.gpu,
                             mcp_port=args.mcp_port))

    elif args.command == "mcp":
        from .mcp_server import run as run_mcp

        sys.exit(run_mcp())

    elif args.command == "install-desktop-entry":
        from .desktop import install_desktop_entry

        path = install_desktop_entry()
        print(f"wrote {path}")
        print("The launcher should pick up the icon; log out/in if it does not appear.")


if __name__ == "__main__":
    main()
