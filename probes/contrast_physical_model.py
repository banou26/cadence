"""Small joint physical contrast families with explicitly supplied error bounds.

This is an analytic research adapter, not a noise estimator or renderer. All
input floats denote exact dyadic numbers. LP compilation forms an outer family
and propagates coefficient roundoff outward using finite variable boxes.
"""
from dataclasses import dataclass
from fractions import Fraction
from collections.abc import Mapping

import numpy as np

from probes.contrast_linear_bounds import BoundedPolytope, outward_float


def _fraction(value):
    return Fraction.from_float(float(value))


def _bgr(value, name, *, color=False, nonnegative=False):
    array = np.asarray(value)
    if array.shape != (3,) or array.dtype.kind not in 'fiu':
        raise ValueError(name + ' must be a finite real BGR triple')
    array = array.astype(np.float64)
    if not np.isfinite(array).all():
        raise ValueError(name + ' must be a finite BGR triple')
    if (color and ((array < 0) | (array > 255)).any()
            or nonnegative and (array < 0).any()):
        raise ValueError(name + ' has values outside its allowed range')
    return array


@dataclass(frozen=True)
class AffineColor:
    """Three exact affine expressions in one model's registered variable order."""

    owner: object
    coefficients: tuple
    offsets: tuple


class PhysicalContrastModel:
    """Joint P/alpha and bounded nuisance variables for supplied analytic data.

    Texel keys are (artwork identity, canonical texel identity) string pairs.
    Nuisance bounds map names to (lower BGR, upper BGR). A nuisance variable can
    recur across observations, preserving a declared correlation exactly.
    ``bound_provenance`` documents an assumption; its text cannot certify it.
    """

    def __init__(self, texels, *, bound_provenance, nuisance_bounds=None):
        keys = tuple(texels)
        if (not keys or any(not isinstance(key, tuple) or len(key) != 2
                or any(not isinstance(part, str) or not part.strip() for part in key)
                for key in keys) or len(set(keys)) != len(keys)):
            raise ValueError('distinct (artwork, texel) nonempty string pairs required')
        if not isinstance(bound_provenance, str) or not bound_provenance.strip():
            raise ValueError('explicit bound provenance required')
        self.bound_provenance = bound_provenance
        self.texels = {key: 4*i for i, key in enumerate(keys)}
        lower, upper = [0.]*4*len(keys), [255., 255., 255., 1.]*len(keys)
        self.nuisances = {}
        if nuisance_bounds is not None and not isinstance(nuisance_bounds, Mapping):
            raise ValueError('nuisance bounds must be a mapping')
        for name, limits in (nuisance_bounds or {}).items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError('nonempty nuisance names required')
            if (not isinstance(limits, (list, tuple, np.ndarray))
                    or isinstance(limits, np.ndarray) and limits.ndim == 0 or len(limits) != 2):
                raise ValueError('nuisance bounds must contain lower and upper BGR triples')
            lo, hi = (_bgr(limits[0], 'nuisance lower'), _bgr(limits[1], 'nuisance upper'))
            if np.any(lo > hi):
                raise ValueError('nuisance bounds are reversed')
            self.nuisances[name] = len(lower)
            lower.extend(lo.tolist())
            upper.extend(hi.tolist())
        self.lower, self.upper = tuple(map(_fraction, lower)), tuple(map(_fraction, upper))
        self._constraints = []
        self.observation_count = 0
        for start in self.texels.values():
            for channel in range(3):
                row = self._zero()
                row[start+channel], row[start+3] = Fraction(1), Fraction(-255)
                self._constraints.append((tuple(row), Fraction(0)))

    def _zero(self):
        return [Fraction(0)]*len(self.lower)

    def _support_box(self, coefficients):
        return sum((c*(hi if c >= 0 else lo)
                    for c, lo, hi in zip(coefficients, self.lower, self.upper)), Fraction(0))

    def _check_expression(self, expression):
        if not isinstance(expression, AffineColor) or expression.owner is not self:
            raise ValueError('expression must belong to this model')
        if (not isinstance(expression.coefficients, tuple) or len(expression.coefficients) != 3
                or any(not isinstance(row, tuple) or len(row) != len(self.lower)
                       or any(not isinstance(c, Fraction) for c in row)
                       for row in expression.coefficients)
                or not isinstance(expression.offsets, tuple) or len(expression.offsets) != 3
                or any(not isinstance(c, Fraction) for c in expression.offsets)):
            raise ValueError('expression must have three complete exact rational affine rows')

    def composite(self, key, background):
        """Return P + (1-alpha)*B; this adds no observation or visibility claim."""
        start = self.texels[key]
        bg = tuple(map(_fraction, _bgr(background, 'background', color=True)))
        rows = []
        for channel in range(3):
            row = self._zero()
            row[start+channel], row[start+3] = Fraction(1), -bg[channel]
            rows.append(tuple(row))
        return AffineColor(self, tuple(rows), bg)

    def contrast(self, query, donor):
        """Subtract two composite expressions jointly, retaining shared variables."""
        self._check_expression(query)
        self._check_expression(donor)
        return AffineColor(self, tuple(tuple(a-b for a, b in zip(q, d))
            for q, d in zip(query.coefficients, donor.coefficients)),
            tuple(q-d for q, d in zip(query.offsets, donor.offsets)))

    def constrain(self, expression, measured, *, error_bound, nuisance_loadings=None):
        """Add explicit inclusive observation bounds, not independent evidence scores.

        Missing observations must not call this method. A difference observation
        can be supplied analytically, but subtracting existing noisy observations
        does not make their difference an additional independent measurement.
        """
        self._check_expression(expression)
        measured = tuple(map(_fraction, _bgr(measured, 'measurement')))
        error = tuple(map(_fraction, _bgr(error_bound, 'error bound', nonnegative=True)))
        loadings = []
        if nuisance_loadings is not None and not isinstance(nuisance_loadings, Mapping):
            raise ValueError('nuisance loadings must be a mapping')
        for name, coefficient in (nuisance_loadings or {}).items():
            scalar = np.asarray(coefficient)
            if (name not in self.nuisances or scalar.shape != () or scalar.dtype.kind not in 'fiu'
                    or not np.isfinite(scalar)):
                raise ValueError('known nuisance and finite scalar loading required')
            loadings.append((self.nuisances[name], _fraction(coefficient)))
        for channel, (coefficients, offset) in enumerate(zip(expression.coefficients, expression.offsets)):
            row = list(coefficients)
            for start, coefficient in loadings:
                row[start+channel] += coefficient
            self._constraints.append((tuple(row), measured[channel]-offset+error[channel]))
            self._constraints.append((tuple(-c for c in row), -measured[channel]+offset+error[channel]))
        self.observation_count += 1

    def observe(self, key, background, image, *, error_bound, nuisance_loadings=None):
        """Add one supplied visible same-art source observation."""
        image = _bgr(image, 'image', color=True)
        self.constrain(self.composite(key, background), image,
            error_bound=error_bound, nuisance_loadings=nuisance_loadings)

    def polytope(self):
        """Compile a float64 outer family, relaxing exact coefficient roundoff."""
        rows, rhs = [], []
        for exact, bound in self._constraints:
            row = [float(c) for c in exact]
            error = tuple(_fraction(c)-e for c, e in zip(row, exact))
            rows.append(row)
            rhs.append(outward_float(bound+self._support_box(error), 'upper'))
        return BoundedPolytope(np.asarray(rows), np.asarray(rhs),
            np.asarray(list(map(float, self.lower))), np.asarray(list(map(float, self.upper))))

    def bounds(self, expression):
        """Bound every channel over the same family; success is conditional only.

        Per-channel intervals enclose the joint family. They retain cancellation
        inside each contrast but discard remaining inter-channel correlation.
        """
        self._check_expression(expression)
        objectives = np.asarray([[float(c) for c in row] for row in expression.coefficients])
        offsets = np.asarray(list(map(float, expression.offsets)))
        result = self.polytope().bounds(objectives, offsets)
        result.update(certificate_scope='compiled_float64_outer_polytope_and_objectives',
                      compiled_lower=result['lower'], compiled_upper=result['upper'],
                      objective_roundoff_certificates=[])
        if result['lower'] is not None and not result['finite_interval']:
            result.update(status='solver_failure', lower=None, upper=None,
                          failure='nonfinite compiled interval cannot be used by this physical adapter')
        if result['lower'] is not None:
            low, high, corrections = [], [], []
            for channel, (exact, offset) in enumerate(zip(expression.coefficients, expression.offsets)):
                residual = tuple(e-_fraction(c) for e, c in zip(exact, objectives[channel]))
                offset_error = offset-_fraction(offsets[channel])
                lower_correction = offset_error-self._support_box(tuple(-c for c in residual))
                upper_correction = offset_error+self._support_box(residual)
                exact_lower = _fraction(result['lower'][channel])+lower_correction
                exact_upper = _fraction(result['upper'][channel])+upper_correction
                low.append(outward_float(exact_lower, 'lower'))
                high.append(outward_float(exact_upper, 'upper'))
                corrections.append(dict(channel=channel,
                    exact_coefficient_residual=[str(c) for c in residual],
                    exact_offset_residual=str(offset_error),
                    exact_lower_correction=str(lower_correction),
                    exact_upper_correction=str(upper_correction),
                    exact_original_expression_lower=str(exact_lower),
                    exact_original_expression_upper=str(exact_upper)))
            result.update(lower=np.asarray(low), upper=np.asarray(high),
                          objective_roundoff_certificates=corrections,
                          finite_interval=bool(np.isfinite(low).all() and np.isfinite(high).all()))
            if not result['finite_interval']:
                result.update(status='solver_failure', lower=None, upper=None,
                              failure='nonfinite original-expression interval')
        result.update(bound_provenance=self.bound_provenance, bound_justification_verified=False,
                      outer_interval_scope='original_exact_physical_expression',
                      observation_count=self.observation_count)
        return result

    def witness(self, texel_values, nuisance_values=None):
        """Encode an explicitly supplied witness; this never estimates a latent truth."""
        if (not isinstance(texel_values, Mapping)
                or nuisance_values is not None and not isinstance(nuisance_values, Mapping)
                or set(texel_values) != set(self.texels)
                or set(nuisance_values or {}) != set(self.nuisances)):
            raise ValueError('witness must supply every texel and nuisance exactly once')
        values = np.zeros(len(self.lower))
        for key, start in self.texels.items():
            value = np.asarray(texel_values[key])
            if value.shape != (4,) or value.dtype.kind not in 'fiu' or not np.isfinite(value).all():
                raise ValueError('finite P_BGR/alpha quadruples required')
            values[start:start+4] = value
        for name, start in self.nuisances.items():
            values[start:start+3] = _bgr(nuisance_values[name], 'nuisance witness')
        return values

    def audit_snapshot(self, expression, witness=None):
        """Export exact and compiled equations for an independent arithmetic replay."""
        self._check_expression(expression)
        if witness is not None:
            self.contains(witness)
        compiled = self.polytope()
        return dict(matrix=compiled.matrix.tolist(), rhs=compiled.rhs.tolist(),
            lower=compiled.lower.tolist(), upper=compiled.upper.tolist(),
            exact_matrix=[[str(c) for c in row] for row, _ in self._constraints],
            exact_rhs=[str(rhs) for _, rhs in self._constraints],
            expression_coefficients=[[str(c) for c in row] for row in expression.coefficients],
            expression_offsets=[str(c) for c in expression.offsets],
            witness=np.asarray(witness).tolist() if witness is not None else None)

    def contains(self, witness):
        """Check exact original constraints, not the relaxed LP or solver tolerance."""
        array = np.asarray(witness)
        if (array.shape != (len(self.lower),) or array.dtype.kind not in 'fiu'
                or not np.isfinite(array).all()):
            raise ValueError('finite witness vector of the registered dimension required')
        exact = tuple(map(_fraction, array))
        return (all(lo <= v <= hi for lo, v, hi in zip(self.lower, exact, self.upper))
                and all(sum((c*v for c, v in zip(row, exact)), Fraction(0)) <= rhs
                        for row, rhs in self._constraints))
