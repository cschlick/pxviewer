"""Native voxel and per-atom local map-model Pearson correlation fields."""
from __future__ import annotations

import math
import operator
from numbers import Real

import numpy as np
from scipy.ndimage import convolve
from cctbx import maptbx
from scitbx.array_family import flex
from mmtbx.maps import correlation


_MAX_GRID_VOXELS = 16 * 1024 * 1024


def _finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    return number


def _positive_finite(value, label):
    number = _finite_number(value, label)
    if number <= 0:
        raise ValueError(f"{label} must be positive, got {value!r}")
    return number


def _checked_shape(value, label="grid shape"):
    try:
        values = tuple(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be three positive dimensions") from exc
    if len(values) != 3:
        raise ValueError(f"{label} must be three positive dimensions, got {value!r}")
    normalized = []
    for dim in values:
        if isinstance(dim, bool):
            raise ValueError(f"{label} must be three positive dimensions")
        try:
            dim = operator.index(dim)
        except TypeError as exc:
            raise ValueError(f"{label} must be three positive dimensions") from exc
        if dim <= 0:
            raise ValueError(f"{label} must be three positive dimensions")
        normalized.append(dim)
    if math.prod(normalized) > _MAX_GRID_VOXELS:
        raise ValueError(f"{label} exceeds the {_MAX_GRID_VOXELS} voxel limit")
    return tuple(normalized)


def _unit_cell(unit_cell):
    if not callable(getattr(unit_cell, "orthogonalize", None)):
        raise ValueError("unit_cell must provide orthogonalize()")
    return unit_cell


def _orthogonalize(unit_cell, frac):
    try:
        cart = np.asarray(unit_cell.orthogonalize(frac), dtype=float)
    except Exception as exc:
        raise ValueError("unit_cell could not orthogonalize a fractional point") from exc
    if cart.shape != (3,) or not np.isfinite(cart).all():
        raise ValueError("unit_cell returned an invalid Cartesian point")
    return cart


def _map_array(map_grid, label):
    method = getattr(map_grid, "as_numpy_array", None)
    if not callable(method):
        raise ValueError(f"{label} must expose as_numpy_array()")
    try:
        data = np.asarray(method(), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain numeric map values") from exc
    if data.ndim != 3 or not all(data.shape) or not np.isfinite(data).all():
        raise ValueError(f"{label} must be a finite nonempty 3-D map")
    return data


def _sites_array(sites_cart, label="sites_cart"):
    try:
        sites = np.asarray(sites_cart, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite (N, 3) array") from exc
    if sites.ndim != 2 or sites.shape[1] != 3 or not np.isfinite(sites).all():
        raise ValueError(f"{label} must be a finite (N, 3) array")
    return sites


def correlation_radius(resolution):
    """Smallest defensible local support: one resolution element, floor 2.5 A."""
    resolution = _positive_finite(resolution, "resolution")
    return max(2.5, resolution)


def sphere_kernel(unit_cell, n_real, radius):
    """Discrete spherical kernel matching map grid points within radius."""
    unit_cell = _unit_cell(unit_cell)
    n_real = np.asarray(_checked_shape(n_real), dtype=int)
    radius = _positive_finite(radius, "local CC radius")
    # Conservative bounds from the grid-step vector lengths. Orthogonal boxed
    # maps are usual, but Cartesian distance below handles non-orthogonal cells.
    steps = []
    for axis in range(3):
        f = np.zeros(3)
        f[axis] = 1.0 / n_real[axis]
        step = np.linalg.norm(_orthogonalize(unit_cell, tuple(f)))
        if step <= 0:
            raise ValueError("unit_cell produced a zero grid step")
        steps.append(step)
    half = np.ceil(radius / np.asarray(steps)).astype(int)
    shape = _checked_shape(2 * half + 1, "kernel shape")
    kernel = np.zeros(shape, dtype=float)
    center = half
    for index in np.ndindex(shape):
        delta = np.asarray(index, dtype=float) - center
        frac = tuple(delta / n_real)
        cart = _orthogonalize(unit_cell, frac)
        if np.dot(cart, cart) <= radius * radius + 1e-10:
            kernel[index] = 1.0
    if kernel.sum() < 2:
        raise ValueError("sphere contains fewer than two grid points")
    return kernel


def rolling_local_cc(exp_map, model_map, unit_cell, radius, valid_mask=None):
    """Whole-grid sphere Pearson CC from five local sum convolutions.

    Correlations use the same discrete spherical support as the pointwise cctbx
    primitive at grid-point centers. `valid_mask` controls output only; it does
    not alter a voxel's correlation support.
    """
    a = _map_array(exp_map, "experimental map")
    b = _map_array(model_map, "model map")
    if a.shape != b.shape:
        raise ValueError("experimental and model maps must share a grid")
    if valid_mask is not None:
        valid_mask = np.asarray(valid_mask)
        if valid_mask.dtype != np.dtype(bool):
            raise ValueError("valid_mask must be a boolean array")
        if valid_mask.shape != a.shape:
            raise ValueError("valid_mask must match the map grid")
    kernel = sphere_kernel(unit_cell, a.shape, radius)
    n = float(kernel.sum())
    conv = lambda x: convolve(x, kernel, mode="constant", cval=0.0)
    sa, sb = conv(a), conv(b)
    saa, sbb, sab = conv(a * a), conv(b * b), conv(a * b)
    cov = sab - sa * sb / n
    va = np.maximum(saa - sa * sa / n, 0.0)
    vb = np.maximum(sbb - sb * sb / n, 0.0)
    denom = np.sqrt(va * vb)
    cc = np.full(a.shape, np.nan, dtype=float)
    good = denom > np.finfo(float).eps * n
    if valid_mask is not None:
        good &= valid_mask
    cc[good] = np.clip(cov[good] / denom[good], -1.0, 1.0)
    return cc, kernel


def model_envelope_mask(unit_cell, n_real, sites_cart, env_radius):
    """Boolean grid mask within env_radius of any model atom."""
    unit_cell = _unit_cell(unit_cell)
    n_real = _checked_shape(n_real)
    sites = _sites_array(sites_cart)
    env_radius = _positive_finite(env_radius, "model envelope radius")
    sites_cart = flex.vec3_double(sites)
    indices = maptbx.grid_indices_around_sites(
        unit_cell=unit_cell,
        fft_n_real=n_real,
        fft_m_real=n_real,
        sites_cart=sites_cart,
        site_radii=flex.double(sites_cart.size(), env_radius))
    mask = np.zeros(n_real, dtype=bool)
    mask.flat[np.asarray(indices, dtype=np.int64)] = True
    return mask


def per_atom_local_cc(exp_map, model_map, unit_cell, sites_cart, radius):
    """Reference cctbx local CC evaluated independently at each atom."""
    _map_array(exp_map, "experimental map")
    _map_array(model_map, "model map")
    unit_cell = _unit_cell(unit_cell)
    sites = _sites_array(sites_cart)
    radius = _positive_finite(radius, "local CC radius")
    values = []
    for site in flex.vec3_double(sites):
        cc = correlation.from_map_map_atom(
            map_1=exp_map, map_2=model_map, site_cart=site,
            unit_cell=unit_cell, radius=radius)
        values.append(float(cc) if cc is not None else float("nan"))
    return np.asarray(values, dtype=float)


def cc_to_concern(cc):
    """Parameter-free affine reversal of Pearson's native [-1,1] range."""
    try:
        cc = np.asarray(cc, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("local CC values must be numeric") from exc
    if np.isinf(cc).any():
        raise ValueError("local CC values must be finite or NaN")
    concern = np.zeros(cc.shape, dtype=float)
    finite = np.isfinite(cc)
    concern[finite] = np.clip((1.0 - cc[finite]) / 2.0, 0.0, 1.0)
    return concern
