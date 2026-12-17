"""Unified math operator layer dispatching cleanly to NumPy or CasADi.

All constitutive laws in :mod:`pemfrost.physics` use functions from this module
so a single implementation serves both symbolic automatic differentiation in
:mod:`pemfrost.macro` (CasADi ``SX``/``MX``/``DM``) and array execution in
:mod:`pemfrost.micro` or diagnostics (NumPy / Python floats).

CasADi is never imported eagerly: dispatch checks ``sys.modules.get("casadi")``
so NumPy-only users can import and use ``pemfrost`` without CasADi installed.
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np

ScalarOrExpr = Any


def _get_casadi_if_loaded() -> Any | None:
    """Return the loaded ``casadi`` module if already imported, else ``None``."""
    return sys.modules.get("casadi")


def is_casadi(*args: Any) -> bool:
    """Return ``True`` if any argument is a CasADi symbolic/matrix expression."""
    ca = _get_casadi_if_loaded()
    if ca is None:
        return False
    casadi_types = (ca.SX, ca.MX, ca.DM)
    return any(isinstance(a, casadi_types) for a in args)


def _ca() -> Any:
    ca = _get_casadi_if_loaded()
    if ca is None:
        raise RuntimeError("Internal dispatch error: casadi module not loaded.")
    return ca


def exp(x: ScalarOrExpr) -> ScalarOrExpr:
    """Exponential function :math:`e^x`."""
    if is_casadi(x):
        return _ca().exp(x)
    return np.exp(x)


def log(x: ScalarOrExpr) -> ScalarOrExpr:
    """Natural logarithm :math:`\\ln(x)`."""
    if is_casadi(x):
        return _ca().log(x)
    return np.log(x)


def log10(x: ScalarOrExpr) -> ScalarOrExpr:
    """Base-10 logarithm :math:`\\log_{10}(x)`."""
    if is_casadi(x):
        return _ca().log10(x)
    return np.log10(x)


def sqrt(x: ScalarOrExpr) -> ScalarOrExpr:
    """Square root :math:`\\sqrt{x}`."""
    if is_casadi(x):
        return _ca().sqrt(x)
    return np.sqrt(x)


def sinh(x: ScalarOrExpr) -> ScalarOrExpr:
    """Hyperbolic sine."""
    if is_casadi(x):
        return _ca().sinh(x)
    return np.sinh(x)


def cosh(x: ScalarOrExpr) -> ScalarOrExpr:
    """Hyperbolic cosine."""
    if is_casadi(x):
        return _ca().cosh(x)
    return np.cosh(x)


def tanh(x: ScalarOrExpr) -> ScalarOrExpr:
    """Hyperbolic tangent."""
    if is_casadi(x):
        return _ca().tanh(x)
    return np.tanh(x)


def cos(x: ScalarOrExpr) -> ScalarOrExpr:
    """Cosine (argument in radians)."""
    if is_casadi(x):
        return _ca().cos(x)
    return np.cos(x)


def sin(x: ScalarOrExpr) -> ScalarOrExpr:
    """Sine (argument in radians)."""
    if is_casadi(x):
        return _ca().sin(x)
    return np.sin(x)


def abs(x: ScalarOrExpr) -> ScalarOrExpr:  # noqa: A001
    """Absolute value :math:`|x|`."""
    if is_casadi(x):
        return _ca().fabs(x)
    return np.abs(x)


def maximum(a: ScalarOrExpr, b: ScalarOrExpr) -> ScalarOrExpr:
    """Elementwise maximum of ``a`` and ``b``."""
    if is_casadi(a, b):
        return _ca().fmax(a, b)
    return np.maximum(a, b)


def minimum(a: ScalarOrExpr, b: ScalarOrExpr) -> ScalarOrExpr:
    """Elementwise minimum of ``a`` and ``b``."""
    if is_casadi(a, b):
        return _ca().fmin(a, b)
    return np.minimum(a, b)


def clip(x: ScalarOrExpr, low: ScalarOrExpr, high: ScalarOrExpr) -> ScalarOrExpr:
    """Elementwise clamp of ``x`` to ``[low, high]``."""
    return minimum(maximum(x, low), high)


def where(cond: ScalarOrExpr, x_true: ScalarOrExpr, x_false: ScalarOrExpr) -> ScalarOrExpr:
    """Elementwise conditional selection without Python branching."""
    if is_casadi(cond, x_true, x_false):
        return _ca().if_else(cond, x_true, x_false)
    return np.where(cond, x_true, x_false)


def power(base: ScalarOrExpr, exponent: ScalarOrExpr) -> ScalarOrExpr:
    """Elementwise power :math:`\\text{base}^{\\text{exponent}}`."""
    if is_casadi(base, exponent):
        return _ca().power(base, exponent)
    return np.power(base, exponent)


def smooth_pos(x: ScalarOrExpr, eps: float = 1e-12) -> ScalarOrExpr:
    """C-infinity positive-part approximation.

    .. math::
        \\mathrm{smooth\\_pos}(x, \\varepsilon) = \\frac{1}{2}\\left(x + \\sqrt{x^2 + \\varepsilon^2}\\right)

    Parameters
    ----------
    x : float, ndarray, or CasADi expression
        Input value.
    eps : float, optional
        Regularization scale (must be ``>= 0``). Defaults to ``1e-12``.
    """
    return 0.5 * (x + sqrt(x * x + eps * eps))


def smooth_step(x: ScalarOrExpr, width: float) -> ScalarOrExpr:
    """C2 quintic smootherstep transitioning from 0 to 1 over ``[0, width]``.

    .. math::
        S(u) = 6u^5 - 15u^4 + 10u^3, \\quad u = \\mathrm{clip}(x / w, 0, 1)

    Satisfies :math:`S(0)=0, S(1)=1, S'(0)=S'(1)=S''(0)=S''(1)=0`.
    """
    if width <= 0.0:
        raise ValueError(f"smooth_step width must be positive, got {width}.")
    u = clip(x / width, 0.0, 1.0)
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def smooth_relu(x: ScalarOrExpr, width: float = 1e-6) -> ScalarOrExpr:
    """C2 zero-exact smooth positive ramp: ``0`` for ``x <= 0``, ``x`` for ``x >= width``.

    .. math::
        \\mathrm{smooth\\_relu}(x, w) = x \\, S(\\mathrm{clip}(x / w, 0, 1))

    where :math:`S` is the C2 quintic smootherstep. Because :math:`S(0) = S'(0) = 0`
    and :math:`S(1) = 1, S'(1) = S''(1) = 0`, the ramp vanishes identically for
    :math:`x \\le 0`, equals :math:`x` identically for :math:`x \\ge w`, is strictly
    non-negative and monotone increasing, and is C2 continuous everywhere (avoiding
    the derivative kink of ``maximum(x, 0)`` in stiff DAE Jacobians).

    Parameters
    ----------
    x : float, ndarray, or CasADi expression
        Input driving force.
    width : float, optional
        Positive transition width over ``[0, width]`` (default ``1e-6``).
    """
    if width <= 0.0:
        raise ValueError(f"smooth_relu width must be positive, got {width}.")
    return x * smooth_step(x, width)


def smooth_blend(
    x: ScalarOrExpr,
    x0: ScalarOrExpr,
    half_width: float,
    left: ScalarOrExpr,
    right: ScalarOrExpr,
) -> ScalarOrExpr:
    """C2 local transition from ``left`` to ``right`` across ``[x0 - half_width, x0 + half_width]``."""
    if half_width <= 0.0:
        raise ValueError(f"smooth_blend half_width must be positive, got {half_width}.")
    w = smooth_step(x - (x0 - half_width), 2.0 * half_width)
    return left + w * (right - left)


def smooth_donor(
    rate: ScalarOrExpr,
    donor_fwd: ScalarOrExpr,
    donor_rev: ScalarOrExpr,
    ref: float,
    rel_eps: float = 1e-8,
) -> ScalarOrExpr:
    """Bounded C2 donor-limiting factor for bidirectional phase-change rates.

    Prevents negative inventories without post-step clipping:
    - When ``donor_fwd <= 0``, any positive (forward) rate is throttled to
      exactly zero while reverse transfer into ``donor_fwd`` remains active.
    - When ``donor_rev <= 0``, any negative (reverse) rate is throttled to
      exactly zero while forward transfer into ``donor_rev`` remains active.
    - When both donors exceed ``ref * rel_eps``, returns ``rate`` identically
      with unit Jacobian even across ``rate == 0``.

    Parameters
    ----------
    rate : float, ndarray, or CasADi expression
        Unconstrained signed transfer rate [mol/(m^3*s)], positive from
        ``donor_fwd`` to ``donor_rev``.
    donor_fwd : float, ndarray, or CasADi expression
        Forward donor inventory [mol/m^3].
    donor_rev : float, ndarray, or CasADi expression
        Reverse donor inventory [mol/m^3].
    ref : float
        Reference inventory scale [mol/m^3] (must be positive).
    rel_eps : float, optional
        Relative smoothing band width. Defaults to ``1e-8``.
    """
    if ref <= 0.0 or rel_eps <= 0.0:
        raise ValueError(f"ref and rel_eps must be positive, got ref={ref}, rel_eps={rel_eps}.")
    width = ref * rel_eps
    a_fwd = smooth_step(donor_fwd, width)
    a_rev = smooth_step(donor_rev, width)
    a_min = minimum(a_fwd, a_rev)
    return (
        a_min * rate + (a_fwd - a_min) * maximum(rate, 0.0) - (a_rev - a_min) * maximum(-rate, 0.0)
    )


def hermite_availability(sat: ScalarOrExpr, onset: float = 0.95) -> ScalarOrExpr:
    """Bounded C1 Hermite pore-availability ramp vanishing with zero slope at ``sat = 1``.

    Returns ``1`` for ``sat <= onset``, smoothly decreases via the cubic Hermite
    polynomial :math:`1 - (3u^2 - 2u^3)` over ``[onset, 1]``, and equals ``0``
    for ``sat >= 1``.
    """
    if not (0.0 <= onset < 1.0):
        raise ValueError(f"onset must be in [0, 1), got {onset}.")
    u = clip((sat - onset) / (1.0 - onset), 0.0, 1.0)
    return 1.0 - u * u * (3.0 - 2.0 * u)
