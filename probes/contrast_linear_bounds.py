"""Conditional support bounds for small, explicitly bounded linear polytopes.

HiGHS supplies numerical feasibility reports and candidate inequality duals.
Every outer bound is independently proved using exact float-as-rational
arithmetic and a box support function. Solver success does not prove that the
supplied set is nonempty, nor that any application noise assumptions are true.
This deliberately uses Fraction arithmetic for small analytic programs only.
"""
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog


def outward_float(value: Fraction, direction='upper'):
    """Round a rational outward to float64, including overflow/subnormal cases.

An overflowed finite rational can produce an infinite outer endpoint. The
opposite endpoint uses the largest finite float; no unjustified finite margin
or numerical epsilon is introduced.
"""
    if not isinstance(value, Fraction) or direction not in ('upper', 'lower'):
        raise ValueError('a Fraction and upper/lower rounding direction are required')
    maximum = float(np.finfo(np.float64).max)
    try:
        rounded = float(value)
    except OverflowError:
        if value > 0:
            return float('inf') if direction == 'upper' else maximum
        return -maximum if direction == 'upper' else -float('inf')
    exact = Fraction.from_float(rounded)
    if direction == 'upper' and exact < value:
        with np.errstate(over='ignore', under='ignore'):
            return float(np.nextafter(rounded, np.inf))
    if direction == 'lower' and exact > value:
        with np.errstate(over='ignore', under='ignore'):
            return float(np.nextafter(rounded, -np.inf))
    return rounded


def _finite_array(value, name):
    array = np.asarray(value)
    if array.dtype.kind not in 'fiu':
        raise ValueError(name+' must contain real numeric coefficients')
    with np.errstate(over='ignore', invalid='ignore'):
        array = np.array(array, dtype=np.float64, copy=True)
    if not np.isfinite(array).all():
        raise ValueError(name+' must contain finite float64 coefficients')
    # A bytes-backed copy cannot be made writable again, so cached rational
    # coefficients and the numerical solver cannot silently diverge.
    return np.frombuffer(array.tobytes(), dtype=np.float64).reshape(array.shape)


def _rationals(values):
    return tuple(Fraction.from_float(float(value)) for value in values)


@dataclass(frozen=True, eq=False)
class BoundedPolytope:
    """The set {x: matrix @ x <= rhs, lower <= x <= upper}.

Input arrays are copied to finite float64; exact operations refer to those
stored binary values. Contradictory box endpoints are invalid construction,
while inconsistent linear constraints are reported by ``bounds`` without an
interval. Equalities can be supplied as opposite inequality rows.
"""

    matrix: np.ndarray
    rhs: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    _matrix_exact: tuple = field(init=False, repr=False)
    _rhs_exact: tuple = field(init=False, repr=False)
    _lower_exact: tuple = field(init=False, repr=False)
    _upper_exact: tuple = field(init=False, repr=False)

    def __post_init__(self):
        for name in ('matrix', 'rhs', 'lower', 'upper'):
            object.__setattr__(self, name, _finite_array(getattr(self, name), name))
        if (self.matrix.ndim != 2 or self.matrix.shape[1] < 1
                or self.rhs.shape != (self.matrix.shape[0],)
                or self.lower.shape != (self.matrix.shape[1],)
                or self.upper.shape != self.lower.shape):
            raise ValueError('matrix m,n, rhs m and nonempty lower/upper n shapes are required')
        if np.any(self.lower > self.upper):
            raise ValueError('every lower box endpoint must be <= its upper endpoint')
        object.__setattr__(self, '_matrix_exact', tuple(_rationals(row) for row in self.matrix))
        for name in ('rhs', 'lower', 'upper'):
            object.__setattr__(self, '_'+name+'_exact', _rationals(getattr(self, name)))

    def contains(self, witness):
        """Check one float64 witness against every constraint exactly, no slack."""
        point = _finite_array(witness, 'witness')
        if point.shape != self.lower.shape:
            raise ValueError('witness must have one coordinate per variable')
        exact = _rationals(point)
        if any(x < low or x > high for x, low, high in
               zip(exact, self._lower_exact, self._upper_exact)):
            return False
        return all(sum((a*x for a, x in zip(row, exact)), Fraction()) <= rhs
                   for row, rhs in zip(self._matrix_exact, self._rhs_exact))

    def _upper_certificate(self, objective, offset, marginals):
        # Nonnegative multipliers alone suffice: any dual stationarity mismatch
        # is bounded exactly over the finite box, rather than silently discarded.
        weights = np.maximum(0., -marginals)
        y = _rationals(weights)
        residual = tuple(c-sum((row[j]*weight for row, weight in
            zip(self._matrix_exact, y)), Fraction()) for j, c in enumerate(_rationals(objective)))
        support = sum((r*(high if r >= 0 else low) for r, low, high in
            zip(residual, self._lower_exact, self._upper_exact)), Fraction())
        bound = Fraction.from_float(float(offset))+support+sum(
            (weight*rhs for weight, rhs in zip(y, self._rhs_exact)), Fraction())
        return bound, dict(dual_weights=weights.tolist(),
            negative_candidate_weights_clipped=int(np.count_nonzero(marginals > 0)),
            exact_stationarity_residual=[str(value) for value in residual],
            exact_support_upper=str(bound))

    def bounds(self, objectives, offsets=None):
        """Return conditional outer intervals for rows of objectives @ x + offsets.

On success ``status='bounded'``, ``lower`` and ``upper`` are float64 arrays.
``numerically_feasible`` only reports the numerical solver outcome;
``verified_nonempty`` is always false. An exact ``contains`` witness can be
checked separately. LP failure or malformed numerical output returns
``status='solver_failure'`` and both endpoints None, never a partial interval.
Numerically reported infeasibility is not an exact emptiness certificate.

The upper proof is y*rhs + support_box(c - matrix.T*y), with y >= 0;
minimizing uses the same proof for -c. Numerical optimality only influences
tightness. An infinite outward endpoint can occur on float64 overflow, even
though the rationally specified box is bounded.
"""
        objectives = _finite_array(objectives, 'objectives')
        if (objectives.ndim != 2 or objectives.shape[0] < 1
                or objectives.shape[1] != len(self.lower)):
            raise ValueError('objectives must have nonempty shape k,n')
        offsets = np.zeros(len(objectives)) if offsets is None else _finite_array(offsets, 'offsets')
        if offsets.shape != (len(objectives),):
            raise ValueError('offsets must have one value per objective')
        endpoints = dict(lower=np.empty(len(objectives)), upper=np.empty(len(objectives)))
        solves, certificates = [], []
        base = dict(verified_nonempty=False, conditional_on_supplied_set=True,
            exact_float_as_rational_outer_proof=True, solver='scipy.optimize.linprog/highs')

        def failure(message, numerically_feasible=None):
            return dict(**base, status='solver_failure', lower=None, upper=None,
                numerically_feasible=numerically_feasible, finite_interval=False,
                failure=message, solves=solves, certificates=[])

        for index, objective in enumerate(objectives):
            exact_endpoints = {}
            for direction in ('lower', 'upper'):
                sign = -1. if direction == 'lower' else 1.
                candidate = sign*objective
                try:
                    result = linprog(-candidate,
                        A_ub=self.matrix if len(self.rhs) else None,
                        b_ub=self.rhs if len(self.rhs) else None,
                        bounds=np.column_stack((self.lower, self.upper)), method='highs')
                except Exception as error:
                    return failure('solver exception: '+type(error).__name__+': '+str(error))
                try:
                    row = dict(objective_index=index, direction=direction,
                        solver_status=int(result.status), solver_message=str(result.message),
                        solver_success=bool(result.success))
                except (AttributeError, TypeError, ValueError, OverflowError) as error:
                    return failure('invalid solver status: '+str(error))
                solves.append(row)
                if not row['solver_success'] or row['solver_status'] != 0:
                    return failure('solver did not report success', False if row['solver_status'] == 2 else None)
                try:
                    marginals = _finite_array(result.ineqlin.marginals, 'solver inequality marginals')
                    point = _finite_array(result.x, 'solver point')
                    finite_objective = bool(np.isfinite(float(result.fun)))
                except (AttributeError, TypeError, ValueError, OverflowError) as error:
                    return failure('invalid solver output: '+str(error))
                if marginals.shape != self.rhs.shape or point.shape != self.lower.shape or not finite_objective:
                    return failure('invalid solver output dimensions or objective')
                bound, certificate = self._upper_certificate(candidate, sign*offsets[index], marginals)
                endpoint = -bound if direction == 'lower' else bound
                exact_endpoints[direction] = endpoint
                endpoints[direction][index] = outward_float(endpoint, direction)
                certificates.append(dict(objective_index=index, direction=direction,
                    exact_interval_endpoint=str(endpoint), **certificate))
            if exact_endpoints['lower'] > exact_endpoints['upper']:
                return failure('contradictory exact bound certificates despite numerical solver success', True)
        return dict(**base, status='bounded', numerically_feasible=True,
            finite_interval=bool(np.isfinite(endpoints['lower']).all() and np.isfinite(endpoints['upper']).all()),
            **endpoints, solves=solves, certificates=certificates)
