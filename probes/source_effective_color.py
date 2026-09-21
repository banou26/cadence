"""Conditional ideal foreground-color intervals from complete clean source rows.

No fitted opacity, neighboring color, query background, or renderer is used.
The bounded float32 paint recurrence remains an independently supplied contract.
"""
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from probes.clean_display_envelope import _colors, _error, _exact, _readonly
from probes.contrast_linear_bounds import BoundedPolytope, outward_float
from probes.painted_display_envelope import outer_witness


MAX_DEPTH = 4096


def ideal_errors(depth):
    if type(depth) is not int or not 1 <= depth <= MAX_DEPTH:
        raise ValueError('explicit integer paint depth in [1,4096] required')
    return 5*depth*Fraction(1, 2**17), (3*depth+1)*Fraction(1, 2**25)


def contains_exact(polytope, point):
    """Check rational witnesses against the actual stored inequality/box rows."""
    if len(point) != len(polytope.lower) or any(not isinstance(value, Fraction) for value in point):
        raise ValueError('one exact rational coordinate per variable required')
    return (all(_exact(lo) <= value <= _exact(hi) for lo, value, hi in zip(polytope.lower, point, polytope.upper))
        and all(sum((_exact(c)*value for c, value in zip(row, point)), Fraction()) <= _exact(rhs)
            for row, rhs in zip(polytope.matrix, polytope.rhs)))


def color_transform(polytope, beta_upper, witness):
    """Transform using a beta upper bound already proved for every family point.

    The caller supplies that bound; a matching witness alone cannot prove it.
    ``effective_color`` obtains it from the source family's exact dual bounds.
    """
    if (polytope.matrix.shape[1] != 4 or type(beta_upper) is not float
            or not np.isfinite(beta_upper) or not 0 <= beta_upper < 1
            or not contains_exact(polytope, witness) or witness[3] > _exact(beta_upper)):
        raise ValueError('four-coordinate source family, verified witness and beta upper below1 required')
    if (not np.array_equal(polytope.lower, np.zeros(4))
            or not np.array_equal(polytope.upper, [255., 255., 255., 1.])):
        raise ValueError('physical ideal-source box required for effective-color transform')
    # The source family must explicitly contain all three physical coupling rows.
    for channel in range(3):
        row = np.array([0., 0., 0., 255.]); row[channel] = 1.
        if not np.any(np.all(polytope.matrix == row, axis=1) & (polytope.rhs == 255)):
            raise ValueError('exact ideal P+255*beta<=255 coupling required')
    rows = polytope.matrix.copy()
    coefficients = [_exact(row[3])-_exact(rhs) for row, rhs in zip(polytope.matrix, polytope.rhs)]
    rows[:, 3] = [outward_float(value, 'lower') for value in coefficients]
    maximum_t = outward_float(1/(1-_exact(beta_upper)), 'upper')
    family = BoundedPolytope(rows, polytope.matrix[:, 3], np.array([0., 0., 0., 1.]),
        np.array([255., 255., 255., maximum_t]))
    t = 1/(1-witness[3])
    point = tuple(value*t for value in witness[:3])+(t,)
    if not contains_exact(family, point):
        raise ArithmeticError('mapped exact effective-color witness failed compiled inequalities')
    return family, point


@dataclass(frozen=True)
class SourceEffectiveColor:
    """Outer family for ideal P*, beta*=1-A* of a declared native paint history.

    Complete same-art visibility, source membership, clean input, backgrounds,
    integer registration and paint depth/provenance are caller contracts.
    Effective color is an interval for P*/A*, not identified native paint.
    """
    background: np.ndarray
    image: np.ndarray
    clean_confirmed: bool
    clean_provenance: str
    paint_depth: int
    paint_recurrence_confirmed: bool = False
    paint_provenance: str = None
    polytope: BoundedPolytope = field(init=False, repr=False)

    def __post_init__(self):
        eps_p, eps_beta = ideal_errors(self.paint_depth)
        background = np.asarray(self.background)
        if background.ndim != 2 or not 1 <= len(background) <= 64:
            raise ValueError('one to64 complete visible source samples required')
        background = _colors(background, (len(background), 3))
        image = _colors(self.image, background.shape)
        if (self.clean_confirmed is not True or not isinstance(self.clean_provenance, str)
                or not self.clean_provenance.strip() or self.paint_recurrence_confirmed is not True
                or not isinstance(self.paint_provenance, str) or not self.paint_provenance.strip()):
            raise ValueError('independent clean and bounded-paint provenance required')
        rows, bounds = [], []
        for bg, observed in zip(background, image):
            for channel, (b, value) in enumerate(zip(bg, observed)):
                row = [0., 0., 0., float(b)]; row[channel] = 1.
                slack = eps_p+_exact(b)*eps_beta+_error(b)
                if value < 255:
                    rows.append(row); bounds.append(outward_float(_exact(value)+slack, 'upper'))
                if value > 0:
                    rows.append([-v for v in row]); bounds.append(outward_float(-_exact(value)+slack, 'upper'))
        rows.extend(np.column_stack((np.eye(3), np.full(3, 255.))))
        bounds.extend([255.]*3)
        family = BoundedPolytope(np.asarray(rows), np.asarray(bounds), np.zeros(4), np.array([255., 255., 255., 1.]))
        object.__setattr__(self, 'background', _readonly(background))
        object.__setattr__(self, 'image', _readonly(image))
        object.__setattr__(self, 'polytope', family)

    def effective_color(self):
        eps_p, eps_beta = ideal_errors(self.paint_depth)
        witness = outer_witness(self.polytope)
        report = dict(schema='source_ideal_effective_color_interval_v1', source_count=len(self.background),
            clean_provenance=self.clean_provenance, paint_depth=self.paint_depth, paint_provenance=self.paint_provenance,
            ideal_model='exact-real alpha-over with original stored coverage/color operands',
            ideal_p_error_exact=str(eps_p), ideal_beta_error_exact=str(eps_beta),
            source_contract_verified=False, paint_contract_verified=False, stored_native_feasibility_verified=False,
            coefficients_identified=False, opacity_identified=False, palette_completeness_verified=False,
            native_admission=False, effective_color_is_native_query_rgb=False,
            continuous_outer_nonempty_verified=witness is not None,
            source_witness_exact=None if witness is None else [str(value) for value in witness],
            beta_bounds=None, beta_upper=None, color_family=None, color_witness_exact=None, color_bounds=None,
            lower=None, upper=None, rgb8=None, effective_color_rgb8_singleton=False)
        if witness is None:
            return dict(report, status='empty_outer_family')
        beta = self.polytope.bounds(np.array([[0., 0., 0., 1.]]))
        report['beta_bounds'] = beta
        if beta['status'] != 'bounded' or not beta['finite_interval']:
            return dict(report, status='beta_solver_failure')
        upper = min(1., float(beta['upper'][0]))
        if upper < 0 or witness[3] > _exact(upper):
            raise ArithmeticError('certified transmission bound excludes exact source witness')
        report['beta_upper'] = upper
        if upper >= 1:
            return dict(report, status='effective_color_undefined')
        family, point = color_transform(self.polytope, upper, witness)
        report.update(color_family={key: getattr(family, key) for key in ('matrix', 'rhs', 'lower', 'upper')},
            color_witness_exact=[str(value) for value in point])
        bounds = family.bounds(np.column_stack((np.eye(3), np.zeros(3))))
        report['color_bounds'] = bounds
        if bounds['status'] != 'bounded' or not bounds['finite_interval']:
            return dict(report, status='color_solver_failure')
        lower, upper = np.clip(bounds['lower'], 0, 255), np.clip(bounds['upper'], 0, 255)
        lower8, upper8 = np.rint(lower).astype(np.uint8), np.rint(upper).astype(np.uint8)
        singleton = bool(np.array_equal(lower8, upper8))
        report.update(status='bounded_effective_color', lower=_readonly(lower), upper=_readonly(upper),
            rgb8=_readonly(lower8) if singleton else None, effective_color_rgb8_singleton=singleton)
        return report
