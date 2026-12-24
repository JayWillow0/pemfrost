"""Tabulated 1D and 2D curves usable in both NumPy and CasADi backends.

Provides monotonicity- and C2-preserving ``Tabulated1D`` (PCHIP, cubic spline,
or linear) and ``Tabulated2D`` (bicubic or bilinear) interpolants.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator, RectBivariateSpline

from pemfrost.core import ops
from pemfrost.core.exceptions import ParameterError

Interp1D = Literal["pchip", "cubic", "linear"]
Interp2D = Literal["bicubic", "linear"]
ExtrapolateMode = Literal["clamp", "linear"]


@dataclass
class Tabulated1D:
    """Monotonicity- or C2-preserving 1D tabulated curve.

    Evaluates via SciPy on NumPy/float inputs and via exact piecewise cubic
    Hermite polynomials (for ``"pchip"`` / ``"cubic"``) or piecewise linear
    interpolation on CasADi symbolic inputs, guaranteeing identical values
    and smooth derivatives across ``SX``, ``MX``, and NumPy.
    """

    x: np.ndarray
    y: np.ndarray
    interp: Interp1D = "pchip"
    extrapolate: ExtrapolateMode = "clamp"
    name: str = "tabulated_1d"
    _scipy_fn: Any = field(init=False, repr=False)
    _slopes: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=float)
        self.y = np.asarray(self.y, dtype=float)
        if self.x.ndim != 1 or self.y.ndim != 1:
            raise ParameterError("Tabulated1D requires 1D arrays for x and y.")
        if self.x.size < 2 or self.x.size != self.y.size:
            raise ParameterError("Tabulated1D requires equal-length x and y with >= 2 points.")
        if not (np.all(np.isfinite(self.x)) and np.all(np.isfinite(self.y))):
            raise ParameterError("Tabulated1D x and y must contain only finite values.")
        if np.any(np.diff(self.x) <= 0.0):
            raise ParameterError("Tabulated1D x grid must be strictly increasing.")

        if self.interp == "pchip":
            self._scipy_fn = PchipInterpolator(self.x, self.y, extrapolate=False)
            self._slopes = np.asarray(self._scipy_fn.derivative()(self.x), dtype=float)
        elif self.interp == "cubic":
            self._scipy_fn = CubicSpline(self.x, self.y, bc_type="not-a-knot", extrapolate=False)
            self._slopes = np.asarray(self._scipy_fn.derivative()(self.x), dtype=float)
        elif self.interp == "linear":
            self._scipy_fn = None
            dx = np.diff(self.x)
            dy = np.diff(self.y)
            self._slopes = dy / dx
        else:
            raise ParameterError(f"Unsupported Tabulated1D interp '{self.interp}'.")

    def __call__(self, x_eval: Any) -> Any:
        """Evaluate the tabulated curve at scalar, NumPy array, or CasADi expression."""
        x_min = float(self.x[0])
        x_max = float(self.x[-1])
        xq = ops.clip(x_eval, x_min, x_max) if self.extrapolate == "clamp" else x_eval

        if ops.is_casadi(xq):
            return self._eval_casadi(xq)

        xq_arr = np.asarray(xq, dtype=float)
        if self.interp == "linear":
            if self.extrapolate == "clamp":
                out = np.interp(xq_arr, self.x, self.y)
            else:
                out = self._linear_extrapolate_np(xq_arr)
        else:
            clamped = np.clip(xq_arr, x_min, x_max)
            out = np.asarray(self._scipy_fn(clamped), dtype=float)
            if self.extrapolate == "linear":
                left = xq_arr < x_min
                right = xq_arr > x_max
                out = np.where(left, self.y[0] + self._slopes[0] * (xq_arr - x_min), out)
                out = np.where(right, self.y[-1] + self._slopes[-1] * (xq_arr - x_max), out)
        if np.ndim(x_eval) == 0:
            return float(out)
        return np.asarray(out, dtype=float)

    def _linear_extrapolate_np(self, xq: np.ndarray) -> np.ndarray:
        out = np.interp(xq, self.x, self.y)
        left = xq < self.x[0]
        right = xq > self.x[-1]
        out = np.where(left, self.y[0] + self._slopes[0] * (xq - self.x[0]), out)
        out = np.where(right, self.y[-1] + self._slopes[-1] * (xq - self.x[-1]), out)
        return np.asarray(out, dtype=float)

    def _eval_casadi(self, xq: Any) -> Any:
        """Exact piecewise Hermite/linear evaluation in CasADi SX or MX."""
        n_seg = self.x.size - 1
        # Build from right-most segment to left-most via nested if_else
        if self.interp == "linear":
            expr: Any = float(self.y[-1]) + float(self._slopes[-1]) * (xq - float(self.x[-1]))
            for i in range(n_seg - 1, -1, -1):
                x0 = float(self.x[i])
                y0 = float(self.y[i])
                s0 = float(self._slopes[i])
                seg = y0 + s0 * (xq - x0)
                if i == 0:
                    expr = ops.where(xq <= float(self.x[1]), seg, expr)
                else:
                    expr = ops.where(xq <= float(self.x[i + 1]), seg, expr)
            return expr

        # Cubic Hermite on each interval [x_i, x_{i+1}]
        def _seg_poly(i: int, x_val: Any) -> Any:
            x0 = float(self.x[i])
            x1 = float(self.x[i + 1])
            h = x1 - x0
            t = (x_val - x0) / h
            t2 = t * t
            t3 = t2 * t
            h00 = 2.0 * t3 - 3.0 * t2 + 1.0
            h10 = t3 - 2.0 * t2 + t
            h01 = -2.0 * t3 + 3.0 * t2
            h11 = t3 - t2
            return (
                h00 * float(self.y[i])
                + h10 * h * float(self._slopes[i])
                + h01 * float(self.y[i + 1])
                + h11 * h * float(self._slopes[i + 1])
            )

        expr = _seg_poly(n_seg - 1, xq)
        if self.extrapolate == "linear":
            expr = ops.where(
                xq > float(self.x[-1]),
                float(self.y[-1]) + float(self._slopes[-1]) * (xq - float(self.x[-1])),
                expr,
            )
        for i in range(n_seg - 2, -1, -1):
            expr = ops.where(xq <= float(self.x[i + 1]), _seg_poly(i, xq), expr)
        if self.extrapolate == "linear":
            expr = ops.where(
                xq < float(self.x[0]),
                float(self.y[0]) + float(self._slopes[0]) * (xq - float(self.x[0])),
                expr,
            )
        return expr

    def is_monotone(self, direction: Literal["increasing", "decreasing"] = "increasing") -> bool:
        """Check whether the tabulated data (and spline) is monotone."""
        diffs = np.diff(self.y)
        if direction == "increasing":
            return bool(np.all(diffs >= -1e-15))
        return bool(np.all(diffs <= 1e-15))

    def content_hash(self) -> str:
        """Return a deterministic 16-character SHA-256 digest of the 1D table."""
        h = hashlib.sha256()
        h.update(self.interp.encode("utf-8"))
        h.update(self.extrapolate.encode("utf-8"))
        h.update(self.x.tobytes())
        h.update(self.y.tobytes())
        return h.hexdigest()[:16]


@dataclass
class Tabulated2D:
    """2D tabulated surface (bicubic or bilinear) over a rectilinear grid."""

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    interp: Interp2D = "bicubic"
    extrapolate: ExtrapolateMode = "clamp"
    name: str = "tabulated_2d"
    _scipy_spline: Any = field(init=False, repr=False)
    _ca_interp: Any = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=float)
        self.y = np.asarray(self.y, dtype=float)
        self.z = np.asarray(self.z, dtype=float)
        if self.x.ndim != 1 or self.y.ndim != 1 or self.z.ndim != 2:
            raise ParameterError("Tabulated2D requires 1D x, 1D y, and 2D z.")
        if self.z.shape != (self.x.size, self.y.size):
            raise ParameterError(
                f"Tabulated2D z shape {self.z.shape} must match ({self.x.size}, {self.y.size})."
            )
        if np.any(np.diff(self.x) <= 0.0) or np.any(np.diff(self.y) <= 0.0):
            raise ParameterError("Tabulated2D x and y grids must be strictly increasing.")
        if not (
            np.all(np.isfinite(self.x))
            and np.all(np.isfinite(self.y))
            and np.all(np.isfinite(self.z))
        ):
            raise ParameterError("Tabulated2D arrays must be finite.")

        kx = 1 if self.interp == "linear" else min(3, self.x.size - 1)
        ky = 1 if self.interp == "linear" else min(3, self.y.size - 1)
        self._scipy_spline = RectBivariateSpline(self.x, self.y, self.z, kx=kx, ky=ky)

    def __call__(self, x_eval: Any, y_eval: Any) -> Any:
        xq = ops.clip(x_eval, float(self.x[0]), float(self.x[-1]))
        yq = ops.clip(y_eval, float(self.y[0]), float(self.y[-1]))
        if ops.is_casadi(xq, yq):
            return self._eval_casadi(xq, yq)
        out = self._scipy_spline.ev(xq, yq)
        if np.ndim(x_eval) == 0 and np.ndim(y_eval) == 0:
            return float(out)
        return np.asarray(out, dtype=float)

    def _eval_casadi(self, xq: Any, yq: Any) -> Any:
        ca = ops._ca()
        if self._ca_interp is None:
            method = "linear" if self.interp == "linear" else "bspline"
            # CasADi interpolant expects Fortran-ordered flattened grid values
            data_flat = np.ravel(self.z, order="F").tolist()
            self._ca_interp = ca.interpolant(
                self.name,
                method,
                [self.x.tolist(), self.y.tolist()],
                data_flat,
            )
        return self._ca_interp(ca.vertcat(xq, yq))

    def content_hash(self) -> str:
        """Return a deterministic 16-character SHA-256 digest of the 2D table."""
        h = hashlib.sha256()
        h.update(self.interp.encode("utf-8"))
        h.update(self.x.tobytes())
        h.update(self.y.tobytes())
        h.update(self.z.tobytes())
        return h.hexdigest()[:16]
