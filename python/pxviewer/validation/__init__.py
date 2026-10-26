"""MolProbity validation: a registry of validators over a cctbx model.

Each validator lives in its own submodule and defines a ``run(model)`` that
returns a :class:`ValidationResult` — a table (columns + rows) plus MolProbity
markup primitives (see :mod:`pxviewer.kinemage`) to draw in the viewport.
Validators announce themselves with the :func:`register` decorator, so adding a
validator is just dropping a new submodule in this package; the desktop's
Validation tab is data-driven from the registry and picks it up with no tab-code
changes.

Each validator gets its own stable markup channel via :func:`channel_for` so
overlays toggle independently.

See :mod:`pxviewer.validation.ramachandran` for the reference validator; mirror
its structure when writing a new one.
"""

from __future__ import annotations

import importlib
import math
import pkgutil
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable, List, NamedTuple


@dataclass
class ValidationResult:
    """One validator's output: a labeled table plus 3-D markup.

    ``key``      stable id of the validator (matches its :func:`register` key).
    ``title``    human-readable name, shown as the section/group-box title.
    ``columns``  table column headers.
    ``rows``     one ``list`` of cell values per row (len == len(columns)).
    ``markup``   MolProbity markup primitives (see :mod:`pxviewer.kinemage`): each is
                 a dict with ``kind`` (vectors/dots/balls/triangles), ``color`` and
                 the geometry for that kind. Empty for whole-model metrics.
    ``summary``  a one-line summary string (counts / percentages).
    ``tab``      a short label for the results tab; falls back to ``title``. Eight
                 sub-tabs across a panel is not much per label, and an elided
                 "Cbeta devi..." names nothing.
    ``notes``    one sentence saying what the columns *are* -- the units and the
                 threshold. A table of bare numbers ("0.041", "26.39") cannot be read
                 without knowing whether they are Angstrom, degrees, percentages of a
                 reference distribution or standard deviations, and the tab is where
                 the reader is when the question arises.
    ``error``    the validator's own exception text when it raised — ``run_all``
                 isolates failures into a result that carries the error rather
                 than dropping the whole run. Empty when it succeeded.
    """

    key: str
    title: str
    columns: List[str]
    rows: List[list]
    markup: List[dict]
    summary: str
    tab: str = ""
    notes: str = ""
    error: str = ""

    def __post_init__(self):
        self.key = _text(self.key, "validator key")
        self.title = _text(self.title, "validator title")
        if not self.key or not self.title:
            raise ValueError("validator key and title must be non-empty")
        self.summary = _text(self.summary, "validator summary")
        self.tab = _text(self.tab, "validator tab")
        self.notes = _text(self.notes, "validator notes")
        self.error = _text(self.error, "validator error")
        self.columns = [_text(column, "validator column")
                        for column in _sequence(self.columns, "validator columns")]
        self.rows = [_sequence(row, "validator row")
                     for row in _sequence(self.rows, "validator rows")]
        for i, row in enumerate(self.rows):
            if len(row) != len(self.columns):
                raise ValueError(
                    f"validator row {i} has {len(row)} cells for "
                    f"{len(self.columns)} columns")
        self.markup = _markup(self.markup)


class ValidatorSpec(NamedTuple):
    """A registered validator: its id, display title, and ``run(model)`` callable."""

    key: str
    title: str
    run: Callable[[Any], ValidationResult]


# Registry keyed by validator key; iteration is stabilized by sorting on the key
# (see :func:`validators`), so channel/ordering is independent of import order.
_REGISTRY: dict[str, ValidatorSpec] = {}

# Validator marker channels start here, clear of the probe2 contact/clash
# channels (0 and 1) that share the same probe-dot wire.
CHANNEL_BASE = 10


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or "\0" in value:
        raise ValueError(f"{label} must be text, got {value!r}")
    return value


def _bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a bool, got {value!r}")
    return value


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer, got {value!r}")
    return value


def _number(value: Any, label: str, *, none: bool = True) -> float:
    if value is None and none:
        return None
    if isinstance(value, (bool, str, bytes, bytearray, complex)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    return number


def _fmt(value: Any, ndigits: int, label: str) -> str:
    if isinstance(ndigits, bool) or not isinstance(ndigits, int) or ndigits < 0:
        raise ValueError(f"{label} precision must be a non-negative integer")
    number = _number(value, label)
    return "" if number is None else f"{number:.{ndigits}f}"


def _sequence(value: Any, label: str) -> list:
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{label} must be a sequence")
    try:
        return list(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a sequence") from exc


def _point(value: Any, label: str) -> list:
    point = _sequence(value, label)
    if len(point) != 3:
        raise ValueError(f"{label} must be a 3-vector")
    return [_number(item, label, none=False) for item in point]


def _markup(value: Any) -> list:
    geometry_keys = {
        "vectors": "segments",
        "dots": "points",
        "balls": "balls",
        "triangles": "triangles",
    }
    primitives = []
    for i, primitive in enumerate(_sequence(value, "validator markup")):
        label = f"validator markup {i}"
        if not isinstance(primitive, Mapping):
            raise ValueError(f"{label} must be a mapping")
        for name in primitive:
            _text(name, f"{label} key")
        kind = _text(primitive.get("kind"), f"{label}.kind")
        if kind not in geometry_keys:
            raise ValueError(f"{label}.kind must be one of "
                             f"{sorted(geometry_keys)!r}")
        geometry_key = geometry_keys[kind]
        if geometry_key not in primitive:
            raise ValueError(f"{label} must provide {geometry_key}")

        normalized = dict(primitive)
        geometry = []
        if kind == "vectors":
            for j, segment in enumerate(_sequence(
                    primitive[geometry_key], f"{label}.segments")):
                ends = _sequence(segment, f"{label}.segments[{j}]")
                if len(ends) != 2:
                    raise ValueError(f"{label}.segments[{j}] must have two points")
                geometry.append([_point(point, f"{label}.segments[{j}]")
                                 for point in ends])
        elif kind == "dots":
            geometry = [_point(point, f"{label}.points[{j}]")
                        for j, point in enumerate(_sequence(
                            primitive[geometry_key], f"{label}.points"))]
        elif kind == "triangles":
            for j, triangle in enumerate(_sequence(
                    primitive[geometry_key], f"{label}.triangles")):
                corners = _sequence(triangle, f"{label}.triangles[{j}]")
                if len(corners) != 3:
                    raise ValueError(f"{label}.triangles[{j}] must have three points")
                geometry.append([_point(point, f"{label}.triangles[{j}]")
                                 for point in corners])
        else:
            for j, ball in enumerate(_sequence(
                    primitive[geometry_key], f"{label}.balls")):
                ball = _sequence(ball, f"{label}.balls[{j}]")
                if len(ball) != 2:
                    raise ValueError(f"{label}.balls[{j}] must be a point/radius pair")
                radius = _number(ball[1], f"{label}.balls[{j}].radius", none=False)
                if radius <= 0:
                    raise ValueError(f"{label}.balls[{j}].radius must be positive")
                geometry.append([_point(ball[0], f"{label}.balls[{j}]"), radius])
        normalized[geometry_key] = geometry

        if "name" in normalized:
            normalized["name"] = _text(normalized["name"], f"{label}.name")
        if "color" in normalized:
            color = _sequence(normalized["color"], f"{label}.color")
            if len(color) != 3:
                raise ValueError(f"{label}.color must have three components")
            channels = [_number(component, f"{label}.color",
                                none=False) for component in color]
            if not all(0 <= component <= 255 for component in channels):
                raise ValueError(f"{label}.color components must be in [0, 255]")
            # The wire contract is integer RGB (show_markup uses operator.index):
            # a validator that interpolates a channel still emits an int.
            normalized["color"] = [min(255, max(0, int(round(c))))
                                   for c in channels]
        if "alpha" in normalized and normalized["alpha"] is not None:
            alpha = _number(normalized["alpha"], f"{label}.alpha", none=False)
            if not 0 <= alpha <= 1:
                raise ValueError(f"{label}.alpha must be in [0, 1]")
            normalized["alpha"] = alpha
        if "width" in normalized and normalized["width"] is not None:
            normalized["width"] = _nonnegative_int(normalized["width"],
                                                   f"{label}.width")
            if normalized["width"] <= 0:
                raise ValueError(f"{label}.width must be positive")
        if "off" in normalized:
            normalized["off"] = _bool(normalized["off"], f"{label}.off")
        primitives.append(normalized)
    return primitives


def _model(model: Any) -> Any:
    if model is None or not callable(getattr(model, "get_hierarchy", None)):
        raise ValueError("model must provide get_hierarchy()")
    return model


def _hierarchy(model: Any) -> Any:
    model = _model(model)
    hierarchy = model.get_hierarchy()
    if hierarchy is None:
        raise ValueError("model must return a hierarchy")
    return hierarchy


def _result_rows(result: Any, label: str = "validator result") -> list:
    rows = _sequence(getattr(result, "results", None), f"{label}.results")
    return rows


def _kinemage_text(result: Any) -> str:
    as_kinemage = getattr(result, "as_kinemage", None)
    if not callable(as_kinemage):
        raise ValueError("validator result must provide as_kinemage()")
    return _text(as_kinemage(), "validator kinemage")


def _count(result: Any, name: str) -> int:
    method = getattr(result, name, None)
    if not callable(method):
        raise ValueError(f"validator result must provide {name}()")
    return _nonnegative_int(method(), f"validator {name}")


def register(key: str, title: str) -> Callable[[Callable[[Any], ValidationResult]], Callable[[Any], ValidationResult]]:
    """Decorator: register a ``run(model) -> ValidationResult`` under ``key``/``title``."""
    if not isinstance(key, str) or not key or "\0" in key:
        raise ValueError(f"validator key must be non-empty text, got {key!r}")
    if not isinstance(title, str) or not title or "\0" in title:
        raise ValueError(f"validator title must be non-empty text, got {title!r}")

    def deco(run_fn: Callable[[Any], ValidationResult]) -> Callable[[Any], ValidationResult]:
        if not callable(run_fn):
            raise ValueError(f"validator {key!r} must be callable")
        _REGISTRY[key] = ValidatorSpec(key, title, run_fn)
        return run_fn

    return deco


def _discover() -> None:
    """Import every submodule so its :func:`register` runs. Idempotent — repeated
    imports are served from ``sys.modules``, so this is cheap to call anywhere."""
    for info in pkgutil.iter_modules(__path__):
        if info.name.startswith("_"):
            continue
        importlib.import_module(f"{__name__}.{info.name}")


def validators() -> List[ValidatorSpec]:
    """All registered validators, in a stable order (sorted by key)."""
    _discover()
    return [_REGISTRY[key] for key in sorted(_REGISTRY)]


def channel_for(key: str) -> int:
    """The probe-dot channel for a validator's markers: ``CHANNEL_BASE`` + its
    index in the stable validator order, so every validator owns a distinct one."""
    if not isinstance(key, str) or not key or "\0" in key:
        raise ValueError(f"validator key must be non-empty text, got {key!r}")
    order = [spec.key for spec in validators()]
    if key not in order:
        raise ValueError(f"no validator {key!r} — registered: "
                         f"{', '.join(order)}")
    return CHANNEL_BASE + order.index(key)


def run_all(model: Any, analysis: Any = None, keys=None) -> List[ValidationResult]:
    """Run registered validators on ``model``, in stable order.

    ``keys`` selects a subset by validator key; ``None`` means every one (an empty
    list therefore runs nothing — the caller gates on that, not this function).

    ``analysis`` is an optional :class:`pxviewer.analysis.ModelAnalysis` shared with the
    hotspot score, so validators that lean on the same mmtbx analyzers (Ramachandran,
    rotamers) reuse a single run instead of each paying for their own. Validators that do not
    need it simply ignore the argument.
    """
    specs = validators()
    if keys is not None:
        wanted = set(_sequence(keys, "validator keys"))
        if not all(isinstance(key, str) and key and "\0" not in key
                   for key in wanted):
            raise ValueError("validator keys must be non-empty text")
        known = {spec.key for spec in specs}
        unknown = wanted - known
        if unknown:
            raise ValueError(f"unknown validator keys: {sorted(unknown)!r}")
        specs = [spec for spec in specs if spec.key in wanted]
    if analysis is not None:
        from ..analysis import ModelAnalysis
        if not isinstance(analysis, ModelAnalysis):
            raise ValueError("analysis must be a ModelAnalysis or None")
    out = []
    for spec in specs:
        try:
            result = _run_validator(spec.run, model, analysis)
            if not isinstance(result, ValidationResult):
                raise ValueError(
                    f"validator {spec.key!r} returned {type(result).__name__}, "
                    "not ValidationResult")
            out.append(result)
        except Exception as exc:
            # One validator's crash must not take every other result with it —
            # the old comprehension dropped the whole run and left a "successful"
            # job with an empty Validation tab (figfuzz m06). Keep the row: the
            # tab shows the failure where the user looks for the result, and
            # callers watching job_errors see which key died.
            text = (str(exc).strip() or type(exc).__name__).replace("\0", "\\0")
            out.append(ValidationResult(
                key=spec.key,
                title=spec.title,
                columns=["error"],
                rows=[[text]],
                markup=[],
                summary=f"failed: {text.splitlines()[0]}",
                tab=spec.title,
                notes="the validator itself raised — this cell is the error, "
                      "not a score",
                error=text,
            ))
    return out


def _run_validator(run: Callable, model: Any, analysis: Any) -> ValidationResult:
    """Call a validator, passing ``analysis`` only to those that accept it (the shared ones);
    the rest keep their plain ``run(model)`` signature."""
    import inspect

    if not callable(run):
        raise ValueError("validator must be callable")
    try:
        accepts_analysis = "analysis" in inspect.signature(run).parameters
    except (TypeError, ValueError) as exc:
        raise ValueError("validator signature must be inspectable") from exc
    return run(model, analysis) if accepts_analysis else run(model)
