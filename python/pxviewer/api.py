"""High-level Python API for building pxviewer scenes and data."""

from collections.abc import Mapping
from typing import List, get_args
from urllib.parse import urlsplit

import molviewspec as mvs
from molviewspec.builder import RepresentationTypeParams
from molviewspec.nodes import ComponentSelectorT, ParseFormatT

from .data import AtomArrays, encode_bcif_arrays
from .volume import (
    Volume,
    VolumeStyle,
    _normalized_volume_color,
    create_volume_view,
    create_volume_view_from_data,
    read_volume,
    set_volume_color,
    set_volume_opacity,
    set_volume_style,
    write_volume,
)

__all__ = [
    "create_view",
    "create_example_view",
    "create_volume_view",
    "create_volume_view_from_data",
    "set_volume_color",
    "set_volume_opacity",
    "set_volume_style",
    "Volume",
    "VolumeStyle",
    "AtomArrays",
    "encode_bcif_arrays",
    "write_volume",
    "read_volume",
]

_FORMATS = frozenset(get_args(ParseFormatT))
_SELECTORS = frozenset(get_args(ComponentSelectorT))
_REPRESENTATIONS = frozenset(RepresentationTypeParams)
_COMPONENT_KEYS = frozenset({"selector", "representation", "color"})


def _nonempty_text(value, label: str) -> str:
    if (not isinstance(value, str) or not value.strip() or "\0" in value
            or any(c.isspace() for c in value)):
        raise ValueError(f"{label} must be non-empty text, got {value!r}")
    return value


def _normalized_structure_url(value, label: str = "structure_url") -> str:
    """A URL the browser can actually download: absolute http(s), not bare text."""
    text = _nonempty_text(value, label)
    try:
        parsed = urlsplit(text)
    except ValueError as exc:
        raise ValueError(f"{label} must be an http(s) URL, got {value!r}") from exc
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"{label} must be an http(s) URL, got {value!r}")
    return text


def _normalized_components(components) -> List[dict]:
    if components is None:
        return []
    if isinstance(components, (str, bytes, bytearray, Mapping)):
        raise ValueError("components must be a sequence of mappings")
    try:
        rows = list(components)
    except TypeError as exc:
        raise ValueError("components must be a sequence of mappings") from exc
    out = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError(f"component must be a mapping, got {row!r}")
        unknown = set(row) - _COMPONENT_KEYS
        if unknown:
            raise ValueError(f"unknown component keys: {sorted(unknown)!r}")
        selector = row.get("selector", "all")
        if selector not in _SELECTORS:
            raise ValueError(f"unknown component selector {selector!r}")
        representation = row.get("representation", "cartoon")
        if representation not in _REPRESENTATIONS:
            raise ValueError(f"unknown representation {representation!r}")
        color = _normalized_volume_color(row.get("color", "white"), "component color")
        out.append({"selector": selector, "representation": representation,
                    "color": color})
    return out


def create_view(
    structure_url: str,
    *,
    title: str | None = None,
    components: List[dict] | None = None,
    format: str = "bcif",
) -> str:
    """Build an MVSJ scene from a structure URL.

    Example:
        mvsj = create_view(
            "https://www.ebi.ac.uk/pdbe/entry-files/1cbs.bcif",
            components=[
                {"selector": "polymer", "representation": "cartoon", "color": "green"},
                {"selector": "ligand", "representation": "ball_and_stick", "color": "#cc3399"},
            ],
        )
    """
    structure_url = _normalized_structure_url(structure_url)
    if title is not None and (not isinstance(title, str) or "\0" in title):
        raise ValueError(f"title must be text, got {title!r}")
    if not isinstance(format, str) or format.lower() not in _FORMATS:
        raise ValueError(f"format must be a Mol* parse format, got {format!r}")
    normalized_format = format.lower()
    normalized_components = _normalized_components(components)

    builder = mvs.create_builder()
    structure = builder.download(url=structure_url).parse(
        format=normalized_format).model_structure()
    for comp in normalized_components:
        component = structure.component(selector=comp["selector"])
        repr = component.representation(type=comp["representation"])
        repr.color(color=comp["color"])
    return builder.get_state(title=title).model_dump_json(exclude_none=True)


def create_example_view(
    url: str = "https://www.ebi.ac.uk/pdbe/entry-files/1cbs.bcif",
) -> str:
    """Build an example MVSJ scene with polymer and ligand components."""
    return create_view(
        url,
        title="Example pxviewer scene",
        components=[
            {"selector": "polymer", "representation": "cartoon", "color": "green"},
            {"selector": "ligand", "representation": "ball_and_stick", "color": "#cc3399"},
        ],
    )


