"""Volumetric data helpers for writing MRC/MAP files and building MVS scenes."""

import dataclasses
import json
import math
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, List, Literal, get_args

import numpy as np

__all__ = [
    "Volume",
    "write_volume",
    "read_volume",
    "create_volume_view",
    "create_volume_view_from_data",
    "set_volume_color",
    "set_volume_opacity",
    "set_volume_style",
]


# Two isosurface looks: a filled 'surface', or a 'mesh' (chickenwire — edges only, what a
# crystallographer means by a map "mesh"). 'wireframe' is kept as a legacy alias for 'mesh'
# so older scenes/sessions still render; there is no longer a faces+edges combination.
VolumeStyle = Literal["surface", "mesh", "wireframe"]

VolumeFormatT = Literal["map", "dx", "dxbin", "bcif"]
VolumeRepresentationT = Literal["isosurface", "grid_slice"]


@dataclasses.dataclass
class Volume:
    """A single volume and how it should be rendered in an MVSJ scene.

    This maps onto the MVS ``volume``/``volume_representation`` tree nodes
    supported by MolViewSpec. Most fields are optional and omitted from the
    MVSJ JSON when not set.
    """

    url: str
    ref: str | None = None
    format: VolumeFormatT = "map"
    channel_id: str | None = None
    isosurface_value: float | None = None
    isosurface_kind: Literal["absolute", "relative"] = "relative"
    representation: VolumeRepresentationT = "isosurface"
    grid_slice_dimension: Literal["x", "y", "z"] | None = None
    grid_slice_index: float | None = None
    grid_slice_index_kind: Literal["absolute", "relative"] = "relative"
    color: str | None = "gold"
    #: A second isosurface at the negative of ``isosurface_value``, in its own color.
    #: A difference map is only readable as a pair — green where the density wants more
    #: than the model has, red where it wants less — so both contours are one object,
    #: sharing one download.
    negative_color: str | None = None
    #: The negative contour's own level when it should not mirror ``isosurface_value``:
    #: a positive magnitude for relative contours, a signed level for absolute ones.
    negative_isosurface_value: float | None = None
    #: The negative contour's own opacity and style. It is a row of its own in the object
    #: panel with a pane of its own, so these belong to the contour, not to the map; None
    #: falls back to the map's.
    negative_opacity: float | None = None
    negative_style: VolumeStyle | None = None
    opacity: float | None = 1.0
    style: VolumeStyle | None = "surface"
    position: tuple[float, float, float] | None = None
    rotation: tuple[float, ...] | None = None
    rotation_center: tuple[float, float, float] | str | None = None
    matrix: tuple[float, ...] | None = None
    instances: list[dict] | None = None
    clip: dict | None = None
    focus: bool = True

    def __post_init__(self) -> None:
        """Keep the declarative object honest before it reaches the MVS builder."""
        self.url = _nonempty_text(self.url, "volume URL")
        if self.ref is not None:
            self.ref = _nonempty_text(self.ref, "volume ref")
        if self.format not in ("map", "dx", "dxbin", "bcif"):
            raise ValueError(f"volume format must be map, dx, dxbin or bcif, got {self.format!r}")
        if self.channel_id is not None:
            self.channel_id = _nonempty_text(self.channel_id, "volume channel id")
        if self.isosurface_value is not None:
            self.isosurface_value = _normalized_finite(
                self.isosurface_value, "volume isosurface value")
        if self.isosurface_kind not in ("absolute", "relative"):
            raise ValueError("isosurface_kind must be 'absolute' or 'relative', "
                             f"got {self.isosurface_kind!r}")
        if self.representation not in ("isosurface", "grid_slice"):
            raise ValueError("volume representation must be isosurface or grid_slice, "
                             f"got {self.representation!r}")
        if self.grid_slice_dimension is not None and self.grid_slice_dimension not in ("x", "y", "z"):
            raise ValueError("grid_slice_dimension must be x, y or z, "
                             f"got {self.grid_slice_dimension!r}")
        if self.grid_slice_index is not None:
            self.grid_slice_index = _normalized_finite(
                self.grid_slice_index, "grid slice index")
            if (self.grid_slice_index_kind == "absolute" and
                    not float(self.grid_slice_index).is_integer()):
                raise ValueError("absolute grid slice indices must be integers")
        if self.grid_slice_index_kind not in ("absolute", "relative"):
            raise ValueError("grid_slice_index_kind must be 'absolute' or 'relative', "
                             f"got {self.grid_slice_index_kind!r}")
        if self.color is not None:
            self.color = _normalized_volume_color(self.color, "volume color")
        if self.negative_color is not None:
            self.negative_color = _normalized_volume_color(
                self.negative_color, "negative volume color")
        if self.negative_isosurface_value is not None:
            self.negative_isosurface_value = _normalized_finite(
                self.negative_isosurface_value, "negative isosurface value")
            if (self.isosurface_kind == "relative" and
                    self.negative_isosurface_value < 0):
                raise ValueError("relative negative isosurface magnitude must be "
                                 "non-negative")
        if self.negative_opacity is not None:
            self.negative_opacity = _normalized_volume_opacity(self.negative_opacity)
        if self.negative_style is not None:
            self.negative_style = _normalized_volume_style(self.negative_style)
        if self.opacity is not None:
            self.opacity = _normalized_volume_opacity(self.opacity)
        if self.style is not None:
            self.style = _normalized_volume_style(self.style)
        if self.position is not None:
            self.position = _finite_vector(self.position, 3, "volume position")
        if self.rotation is not None:
            self.rotation = _finite_vector(self.rotation, 9, "volume rotation")
        if self.rotation_center is not None and not isinstance(self.rotation_center, str):
            self.rotation_center = _finite_vector(
                self.rotation_center, 3, "volume rotation center")
        elif isinstance(self.rotation_center, str):
            self.rotation_center = _nonempty_text(
                self.rotation_center, "volume rotation center")
        if self.matrix is not None:
            self.matrix = _finite_vector(self.matrix, 16, "volume matrix")
        if self.instances is not None:
            self.instances = _sequence(self.instances, "volume instances")
            for instance in self.instances:
                if not isinstance(instance, Mapping):
                    raise ValueError("volume instances must be mappings")
        if self.clip is not None and not isinstance(self.clip, Mapping):
            raise ValueError("volume clip must be a mapping")
        self.focus = _strict_bool(self.focus, "volume focus")


#: Ref suffix for a volume's negative isosurface. The live commands address the pair by
#: it: a difference map's two contours are one object and move together.
NEGATIVE_REF_SUFFIX = "-repr-neg"


_VOLUME_STYLES = ("surface", "mesh", "wireframe")


def _nonempty_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or "\0" in value:
        raise ValueError(f"{label} must be a non-empty string, got {value!r}")
    return value


def _normalized_volume_color(value: Any, label: str) -> str:
    """Validate against the same color grammar the live viewport accepts."""
    from molviewspec.nodes import ColorNamesT

    if not isinstance(value, str):
        raise ValueError(f"{label} must be a color string, got {value!r}")
    text = value.strip()
    lowered = text.lower()
    if (lowered in get_args(ColorNamesT)
            or re.fullmatch(r"#[0-9a-f]{3}(?:[0-9a-f]{3})?", lowered)):
        return text
    match = re.fullmatch(r"rgb\((\d{1,3}),(\d{1,3}),(\d{1,3})\)", lowered)
    if match is not None and all(int(c) <= 255 for c in match.groups()):
        return text
    raise ValueError(f"{label} must be an X11 color name, #rgb/#rrggbb or rgb(), "
                     f"got {value!r}")


def _strict_bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a bool, got {value!r}")
    return value


def _sequence(value: Any, label: str) -> list:
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise ValueError(f"{label} must be a sequence")
    try:
        return list(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a sequence") from exc


def _finite_vector(value: Any, length: int, label: str) -> tuple:
    if isinstance(value, (str, bytes, Mapping)):
        raise ValueError(f"{label} must be {length} finite numbers, got {value!r}")
    values = _sequence(value, label)
    if len(values) != length:
        raise ValueError(f"{label} must have {length} values, got {value!r}")
    return tuple(_normalized_finite(v, label) for v in values)


def _positive_spacing(value: Any) -> tuple:
    if isinstance(value, (str, bytes, Mapping)):
        raise ValueError(f"voxel size must be a positive number or 3-vector, got {value!r}")
    if np.isscalar(value):
        values = (value,) * 3
    else:
        values = _sequence(value, "voxel size")
        if len(values) != 3:
            raise ValueError(f"voxel size must have three values, got {value!r}")
    spacing = tuple(_normalized_finite(v, "voxel size") for v in values)
    if any(v <= 0 for v in spacing):
        raise ValueError(f"voxel size must be positive, got {value!r}")
    return spacing


def _normalized_volume_style(style) -> str:
    """Return a supported live volume style, lower-cased, or fail loudly."""
    if not isinstance(style, str):
        raise ValueError("volume style must be 'surface' or 'mesh', "
                         f"got {style!r}")
    text = style.lower()
    if text not in _VOLUME_STYLES:
        raise ValueError("volume style must be 'surface' or 'mesh', "
                         f"got {style!r}")
    return text


def _normalized_volume_opacity(value) -> float:
    """Return a drawable alpha value, or fail before state records a lie."""
    if isinstance(value, (bool, np.bool_, str, bytes, Mapping)):
        raise ValueError(f"volume opacity must be a number in [0, 1], got {value!r}")
    try:
        opacity = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"volume opacity must be a number in [0, 1], got {value!r}") from exc
    if not math.isfinite(opacity) or not 0.0 <= opacity <= 1.0:
        raise ValueError(f"volume opacity must be in [0, 1], got {value!r}")
    return opacity


def _normalized_finite(value, label: str) -> float:
    """Return a finite float for a numeric field, or raise ValueError."""
    if isinstance(value, (bool, np.bool_, str, bytes, Mapping)):
        raise ValueError(f"{label} must be finite, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be finite, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return number


def _normalize_volume_data(data: np.ndarray) -> np.ndarray:
    """Coerce input to a finite 3D float32 grid (cctbx maps are floating point)."""
    if isinstance(data, (str, bytes, Mapping)):
        raise ValueError("Volume data must be a numeric 3D array")
    try:
        array = np.asarray(data)
        object_array = np.asarray(data, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError("Volume data must be a numeric 3D array") from exc
    if (array.ndim != 3 or 0 in array.shape or array.dtype == bool
            or array.dtype.kind not in "iuf"
            or any(isinstance(v, (bool, np.bool_)) for v in object_array.flat)):
        raise ValueError(f"Volume data must be a numeric 3D array, got shape {array.shape}")
    array = array.astype(np.float32, copy=False)
    if not np.isfinite(array).all():
        raise ValueError("Volume data must contain finite values")
    return array


def write_volume(
    data: np.ndarray,
    path: str | os.PathLike,
    *,
    voxel_size: float | tuple[float, float, float] | None = None,
    origin: tuple[float, float, float] | None = None,
    origin_units: Literal["angstrom", "grid"] = "angstrom",
    data_order: Literal["mrc", "xyz"] = "mrc",
    overwrite: bool = True,
) -> None:
    """Write a 3D numpy array to an MRC/MAP file that Mol* can load.

    Parameters
    ----------
    data
        3D array of density values. With ``data_order='mrc'`` (default) the
        array is indexed ``data[z, y, x]`` and has shape ``(nz, ny, nx)``,
        matching the MRC2014 convention. With ``data_order='xyz'`` the array
        is indexed ``data[x, y, z]`` and will be transposed before writing.
    path
        Output file path. Mol* recognizes ``.mrc``, ``.map`` and ``.ccp4``
        extensions.
    voxel_size
        Voxel size in Angstroms. A single float for isotropic, or a 3-tuple
        ``(x, y, z)`` for anisotropic data.
    origin
        Origin of the volume. If ``origin_units='angstrom'`` (default) this is
        the physical origin in Angstroms. If ``origin_units='grid'`` this is
        the grid offset and is written to ``nxstart/nystart/nzstart``.
    origin_units
        Units for the ``origin`` argument.
    data_order
        Ordering of the input array axes.
    overwrite
        Whether to overwrite an existing file.
    """
    from .cctbx_io import _normalized_output_path
    from .volume_io import VolumeData

    target = _normalized_output_path(path, "volume output path")
    data = _normalize_volume_data(data)
    overwrite = _strict_bool(overwrite, "overwrite")

    # cctbx grids are indexed [x, y, z]; MRC/mrcfile order is [z, y, x].
    if data_order == "mrc":
        data = np.transpose(data, (2, 1, 0))  # [z, y, x] -> [x, y, z]
    elif data_order != "xyz":
        raise ValueError(f"data_order must be 'mrc' or 'xyz', got {data_order!r}")

    if not overwrite and target.exists():
        raise FileExistsError(f"{target} exists (pass overwrite=True)")

    sx, sy, sz = _positive_spacing(1.0 if voxel_size is None else voxel_size)
    if origin_units not in ("angstrom", "grid"):
        raise ValueError(f"origin_units must be 'angstrom' or 'grid', got {origin_units!r}")

    # cctbx models the origin as an integer grid shift, so an Angstrom origin is
    # snapped to the nearest voxel (a physical origin that is not a grid multiple
    # cannot be represented exactly).
    grid_origin = (0, 0, 0)
    if origin is not None:
        origin = _finite_vector(origin, 3, "volume origin")
        if origin_units == "grid":
            if any(not float(v).is_integer() for v in origin):
                raise ValueError("grid origins must be integer grid offsets")
            grid_origin = tuple(int(v) for v in origin)
        else:
            grid_origin = tuple(int(round(o / s)) for o, s in zip(origin, (sx, sy, sz)))

    VolumeData.from_numpy(data, spacing=(sx, sy, sz), origin=grid_origin).write_map(str(target))


def read_volume(path: str | os.PathLike) -> dict:
    """Read a map file (via cctbx) and return its data plus key metadata.

    Returns
    -------
    dict with keys ``data`` (``[z, y, x]`` float32, MRC order), ``voxel_size``
    (tuple), ``origin`` (physical, in Angstrom) and ``shape`` (``(nz, ny, nx)``).
    """
    from .cctbx_io import _normalized_input_path
    from .volume_io import VolumeData

    vol = VolumeData.from_map_file(_normalized_input_path(path, "map path"))
    map_data = vol.map_manager.map_data()
    # as_numpy_array is [x, y, z]; transpose back to MRC's [z, y, x] convention.
    data = np.ascontiguousarray(np.transpose(map_data.as_numpy_array(), (2, 1, 0)).astype(np.float32))
    pixel = tuple(float(p) for p in vol.pixel_sizes)
    origin_phys = tuple(float(o * s) for o, s in zip(map_data.origin(), pixel))
    return {"data": data, "voxel_size": pixel, "origin": origin_phys, "shape": data.shape}


def _normalize_volume(v: str | Volume | dict) -> Volume:
    """Convert a string URL or dict into a Volume object."""
    if isinstance(v, Volume):
        return v
    if isinstance(v, str):
        return Volume(url=v)
    if isinstance(v, Mapping):
        try:
            return Volume(**dict(v))
        except TypeError as exc:
            raise ValueError(f"invalid volume mapping: {exc}") from exc
    raise ValueError("volumes must contain URLs, Volume objects or mappings")


def _build_volume(builder: Any, volume: Volume, ref: str) -> str:
    """Add one volume branch to the MVS builder and return the volume ref."""
    import molviewspec as mvs

    if builder is None or not callable(getattr(builder, "download", None)):
        raise ValueError("MVS builder must provide download()")
    if not isinstance(volume, Volume):
        raise ValueError("volume must be a Volume instance")
    ref = _nonempty_text(ref, "volume ref")
    mvs_volume = builder.download(url=volume.url).parse(format=volume.format).volume(
        ref=ref, channel_id=volume.channel_id
    )

    # MVS transform node (rotation, translation, matrix)
    transform_args = _make_transform_args(volume)
    if transform_args:
        mvs_volume = mvs_volume.transform(**transform_args)

    # MVS instance nodes
    if volume.instances:
        for inst in volume.instances:
            mvs_volume = mvs_volume.instance(**inst)

    # Build volume_representation kwargs
    repr_kwargs: dict = {"type": volume.representation}
    if volume.isosurface_value is not None:
        if volume.isosurface_kind == "absolute":
            repr_kwargs["absolute_isovalue"] = volume.isosurface_value
        elif volume.isosurface_kind == "relative":
            repr_kwargs["relative_isovalue"] = volume.isosurface_value
        else:
            raise ValueError(f"isosurface_kind must be 'absolute' or 'relative', got {volume.isosurface_kind!r}")

    if volume.representation == "isosurface" and volume.style is not None:
        if volume.style == "surface":
            repr_kwargs["show_wireframe"] = False
            repr_kwargs["show_faces"] = True
        elif volume.style in ("mesh", "wireframe"):  # 'wireframe' is a legacy alias for 'mesh'
            repr_kwargs["show_wireframe"] = True
            repr_kwargs["show_faces"] = False
        else:
            raise ValueError(f"style must be 'surface' or 'mesh', got {volume.style!r}")

    if volume.representation == "grid_slice":
        if volume.grid_slice_dimension is not None:
            repr_kwargs["dimension"] = volume.grid_slice_dimension
        if volume.grid_slice_index is not None:
            if volume.grid_slice_index_kind == "absolute":
                repr_kwargs["absolute_index"] = int(volume.grid_slice_index)
            elif volume.grid_slice_index_kind == "relative":
                repr_kwargs["relative_index"] = float(volume.grid_slice_index)
            else:
                raise ValueError(f"grid_slice_index_kind must be 'absolute' or 'relative', got {volume.grid_slice_index_kind!r}")

    repr = mvs_volume.representation(**repr_kwargs, ref=f"{ref}-repr")

    if volume.color is not None:
        repr = repr.color(color=volume.color)
    if volume.opacity is not None:
        repr = repr.opacity(opacity=volume.opacity)
    if volume.clip is not None:
        repr = repr.clip(**volume.clip)

    if volume.negative_color is not None and volume.isosurface_value is not None:
        # A sibling of the first, so the map is downloaded and parsed once.
        negative_kwargs = dict(repr_kwargs)
        key = "absolute_isovalue" if volume.isosurface_kind == "absolute" else "relative_isovalue"
        negative = (volume.isosurface_value if volume.negative_isosurface_value is None
                    else volume.negative_isosurface_value)
        negative_kwargs[key] = (-negative if volume.isosurface_kind == "relative"
                                else negative)
        style = volume.negative_style or volume.style
        if volume.representation == "isosurface" and style is not None:
            negative_kwargs["show_wireframe"] = style in ("mesh", "wireframe")
            negative_kwargs["show_faces"] = style == "surface"
        negative = mvs_volume.representation(**negative_kwargs, ref=f"{ref}{NEGATIVE_REF_SUFFIX}")
        negative = negative.color(color=volume.negative_color)
        opacity = (volume.opacity if volume.negative_opacity is None
                   else volume.negative_opacity)
        if opacity is not None:
            negative = negative.opacity(opacity=opacity)
        if volume.clip is not None:
            negative = negative.clip(**volume.clip)

    if volume.focus:
        mvs_volume.focus()

    return ref


def _make_transform_args(volume: Volume) -> dict:
    """Build MVS transform/instance kwargs from Volume fields."""
    args: dict = {}
    if volume.matrix is not None:
        if volume.rotation is not None or volume.position is not None or volume.rotation_center is not None:
            raise ValueError("matrix cannot be used together with rotation, position or rotation_center")
        args["matrix"] = volume.matrix
    else:
        if volume.rotation is not None:
            args["rotation"] = volume.rotation
        if volume.position is not None:
            args["translation"] = volume.position
        if volume.rotation_center is not None:
            args["rotation_center"] = volume.rotation_center
    return args


def create_volume_view(
    volume_url: str | None = None,
    *,
    volumes: List[str | Volume | dict] | None = None,
    format: VolumeFormatT = "map",
    channel_id: str | None = None,
    isosurface_value: float | None = None,
    isosurface_kind: Literal["absolute", "relative"] = "relative",
    representation: VolumeRepresentationT = "isosurface",
    grid_slice_dimension: Literal["x", "y", "z"] | None = None,
    grid_slice_index: float | None = None,
    grid_slice_index_kind: Literal["absolute", "relative"] = "relative",
    color: str | None = "gold",
    opacity: float | None = 1.0,
    style: VolumeStyle | None = "surface",
    position: tuple[float, float, float] | None = None,
    rotation: tuple[float, ...] | None = None,
    rotation_center: tuple[float, float, float] | str | None = None,
    matrix: tuple[float, ...] | None = None,
    instances: list[dict] | None = None,
    clip: dict | None = None,
    focus: bool = True,
    title: str | None = None,
) -> str:
    """Build an MVSJ scene that loads one or more MRC/MAP volumes from URLs.

    A single volume may be passed as ``volume_url`` (or with the convenience
    keyword arguments). For multiple volumes, pass ``volumes`` as a list of
    strings, dicts, or :class:`Volume` objects.

    Each volume may be addressed by its ``ref`` (auto-generated if not given)
    so that color, opacity and style can be changed later with
    :func:`set_volume_color`, :func:`set_volume_opacity` and
    :func:`set_volume_style`.
    """
    import molviewspec as mvs

    if volumes is not None and volume_url is not None:
        raise ValueError("pass either volume_url or volumes, not both")
    if title is not None:
        title = _nonempty_text(title, "MVSJ title")
    builder = mvs.create_builder()

    if volumes is not None:
        volume_list = [_normalize_volume(v) for v in _sequence(volumes, "volumes")]
    elif volume_url is not None:
        volume_list = [
            Volume(
                url=volume_url,
                format=format,
                channel_id=channel_id,
                isosurface_value=isosurface_value,
                isosurface_kind=isosurface_kind,
                representation=representation,
                grid_slice_dimension=grid_slice_dimension,
                grid_slice_index=grid_slice_index,
                grid_slice_index_kind=grid_slice_index_kind,
                color=color,
                opacity=opacity,
                style=style,
                position=position,
                rotation=rotation,
                rotation_center=rotation_center,
                matrix=matrix,
                instances=instances,
                clip=clip,
                focus=focus,
            )
        ]
    else:
        raise ValueError("create_volume_view requires volume_url or volumes")

    for i, volume in enumerate(volume_list):
        ref = volume.ref or f"volume-{i}"
        _build_volume(builder, volume, ref)

    return builder.get_state(title=title).model_dump_json(exclude_none=True)


def create_volume_view_from_data(
    data: np.ndarray,
    *,
    mrc_path: str | os.PathLike,
    mvsj_path: str | os.PathLike | None = None,
    title: str | None = None,
    write_kwargs: dict | None = None,
    view_kwargs: dict | None = None,
    voxel_size: float | tuple[float, float, float] | None = None,
    origin: tuple[float, float, float] | None = None,
    origin_units: Literal["angstrom", "grid"] = "angstrom",
    position: tuple[float, float, float] | None = None,
) -> str:
    """Write a volume to MRC and return an MVSJ scene that loads it.

    The MVSJ uses the MRC filename as a relative URL, so both files should be
    served from the same directory.

    ``voxel_size`` and ``origin`` set the MRC header coordinate system (in
    Angstroms by default). ``position`` applies an MVS transform translation to
    the volume after loading.

    Any additional ``create_volume_view`` keyword arguments (``rotation``,
    ``matrix``, ``clip``, ``grid_slice_dimension``, etc.) can be passed via
    ``view_kwargs``.
    """
    from .cctbx_io import _normalized_output_path

    map_target = _normalized_output_path(mrc_path, "map output path")
    mvsj_target = (None if mvsj_path is None else
                   _normalized_output_path(mvsj_path, "MVSJ output path"))
    if title is not None:
        title = _nonempty_text(title, "MVSJ title")
    data = _normalize_volume_data(data)
    if write_kwargs is not None and not isinstance(write_kwargs, Mapping):
        raise ValueError("write_kwargs must be a mapping")
    if view_kwargs is not None and not isinstance(view_kwargs, Mapping):
        raise ValueError("view_kwargs must be a mapping")
    write_kwargs = dict(write_kwargs or {})
    view_kwargs = dict(view_kwargs or {})
    if any(not isinstance(key, str) for key in write_kwargs):
        raise ValueError("write_kwargs keys must be strings")
    if any(not isinstance(key, str) for key in view_kwargs):
        raise ValueError("view_kwargs keys must be strings")

    if voxel_size is not None:
        _positive_spacing(voxel_size)
        if "voxel_size" not in write_kwargs:
            write_kwargs["voxel_size"] = voxel_size
    if origin is not None:
        _finite_vector(origin, 3, "volume origin")
        if "origin" not in write_kwargs:
            write_kwargs["origin"] = origin
            write_kwargs["origin_units"] = origin_units
    elif origin_units not in ("angstrom", "grid"):
        raise ValueError("origin_units must be 'angstrom' or 'grid', "
                         f"got {origin_units!r}")
    if position is not None:
        _finite_vector(position, 3, "volume position")
        if "position" not in view_kwargs:
            view_kwargs["position"] = position

    # create_volume_view_from_data always writes MRC/MAP, so parsing must be map.
    view_kwargs["format"] = "map"
    view_kwargs.pop("channel_id", None)

    write_volume(data, map_target, **write_kwargs)
    mvsj = create_volume_view(map_target.name, title=title, **view_kwargs)

    if mvsj_target is not None:
        mvsj_target.write_text(mvsj, encoding="utf-8")

    return mvsj


def _mvsj_state(mvsj: str) -> tuple[dict, dict]:
    """Parse an MVSJ document and return ``(state, root)``."""
    if not isinstance(mvsj, str) or not mvsj.strip():
        raise ValueError("MVSJ must be a non-empty string")
    try:
        state = json.loads(mvsj)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("MVSJ must be valid JSON") from exc
    if not isinstance(state, Mapping) or not isinstance(state.get("root"), Mapping):
        raise ValueError("MVSJ must contain a root object")
    return state, state["root"]


def _node_children(node: Mapping, label: str) -> list:
    children = node.get("children", [])
    if (isinstance(children, (str, bytes, Mapping)) or
            not isinstance(children, Sequence)):
        raise ValueError(f"{label} children must be a list")
    for child in children:
        if not isinstance(child, Mapping):
            raise ValueError(f"{label} children must be objects")
    return children


def _find_volume_node(root: dict, ref: str) -> dict | None:
    """Locate a volume node with the given ref in an MVS tree."""
    if not isinstance(root, Mapping):
        raise ValueError("MVSJ root must be a mapping")
    ref = _nonempty_text(ref, "volume ref")
    for download in _node_children(root, "MVSJ root"):
        if download.get("kind") != "download":
            continue
        for parse in _node_children(download, "download"):
            if parse.get("kind") != "parse":
                continue
            for volume in _node_children(parse, "parse"):
                if volume.get("kind") == "volume" and volume.get("ref") == ref:
                    return volume
    return None


def _upsert_child_node(parent: dict, kind: str, params: dict) -> None:
    """Replace a child node of ``kind`` with ``params`` or append a new one."""
    if not isinstance(parent, Mapping):
        raise ValueError("MVSJ parent must be an object")
    if not isinstance(kind, str) or not kind:
        raise ValueError("MVSJ node kind must be a non-empty string")
    if not isinstance(params, Mapping):
        raise ValueError("MVSJ node params must be an object")
    if "children" not in parent:
        if not isinstance(parent, dict):
            raise ValueError("MVSJ parent must be mutable")
        parent["children"] = []
    children = _node_children(parent, "MVSJ parent")
    for child in children:
        if child.get("kind") == kind:
            child["params"] = dict(params)
            return
    children.append({"kind": kind, "params": dict(params)})


def _volume_representation_nodes(volume: Mapping, ref: str) -> list:
    """Collect a volume's representations after checking every mutable child list."""
    reprs = []
    for repr_node in _node_children(volume, "volume"):
        if repr_node.get("kind") != "volume_representation":
            continue
        if not isinstance(repr_node, dict):
            raise ValueError(f"volume {ref!r} representations must be mutable objects")
        _node_children(repr_node, "volume representation")
        reprs.append(repr_node)
    return reprs


def set_volume_color(mvsj: str, ref: str, color: str) -> str:
    """Set the color of a specific volume in an MVSJ string.

    ``ref`` is the volume reference used when the scene was built (e.g.
    ``volume-0`` or a custom value passed to :class:`Volume`).
    """
    color = _normalized_volume_color(color, "volume color")
    state, root = _mvsj_state(mvsj)
    volume = _find_volume_node(root, ref)
    if volume is None:
        raise ValueError(f"volume with ref '{ref}' not found in MVSJ")
    for repr_node in _volume_representation_nodes(volume, ref):
        _upsert_child_node(repr_node, "color", {"color": color})
    return json.dumps(state, separators=(",", ":"))


def set_volume_opacity(mvsj: str, ref: str, opacity: float) -> str:
    """Set the opacity of a specific volume in an MVSJ string.

    ``ref`` is the volume reference used when the scene was built.
    """
    opacity = _normalized_volume_opacity(opacity)
    state, root = _mvsj_state(mvsj)
    volume = _find_volume_node(root, ref)
    if volume is None:
        raise ValueError(f"volume with ref '{ref}' not found in MVSJ")
    for repr_node in _volume_representation_nodes(volume, ref):
        _upsert_child_node(repr_node, "opacity", {"opacity": opacity})
    return json.dumps(state, separators=(",", ":"))


def _style_to_show_flags(style: VolumeStyle) -> tuple[bool, bool]:
    """Return (show_wireframe, show_faces) for a given volume style. 'wireframe' is a
    legacy alias for 'mesh' (edges only)."""
    style = _normalized_volume_style(style)
    if style == "surface":
        return False, True
    return True, False


def set_volume_style(mvsj: str, ref: str, style: VolumeStyle) -> str:
    """Set the isosurface style of a specific volume in an MVSJ string.

    ``style`` is ``'surface'`` (filled triangles) or ``'mesh'`` (chickenwire — edges only).
    ``'wireframe'`` is accepted as a legacy alias for ``'mesh'``.
    """
    show_wireframe, show_faces = _style_to_show_flags(style)
    state, root = _mvsj_state(mvsj)
    volume = _find_volume_node(root, ref)
    if volume is None:
        raise ValueError(f"volume with ref '{ref}' not found in MVSJ")
    reprs = _volume_representation_nodes(volume, ref)
    for repr_node in reprs:
        params = repr_node.get("params", {})
        if not isinstance(params, dict):
            raise ValueError("volume representation params must be mutable objects")
    for repr_node in reprs:
        params = repr_node.setdefault("params", {})
        params["show_wireframe"] = show_wireframe
        params["show_faces"] = show_faces
    return json.dumps(state, separators=(",", ":"))
