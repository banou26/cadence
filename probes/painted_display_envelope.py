"""Conditional clean envelopes for bounded-depth float32 alpha-over painting.

The painter recurrence is a caller contract, not inferred from source colors.
This helper is not connected to any renderer or frozen demand scorer.
"""
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from probes.clean_display_envelope import (ADDITION_ERROR, PRODUCT_ERROR, CleanDisplayFamily,
    _colors, _error, _exact, _readonly)
from probes.contrast_linear_bounds import BoundedPolytope, outward_float


MAX_PAINT_DEPTH = 4096
BETA_ERROR = Fraction(1, 2**25)
PAINT_STEP_ERROR = 2*PRODUCT_ERROR+ADDITION_ERROR+255*Fraction(1, 2**24)


def paint_slack(depth):
    if type(depth) is not int or not 0 <= depth <= MAX_PAINT_DEPTH:
        raise ValueError('explicit integer paint depth in [0,4096] required')
    return depth*PAINT_STEP_ERROR


def outer_witness(polytope):
    """Exact elimination of three P coordinates, using this family's actual box."""
    if polytope.matrix.shape[1] != 4:
        raise ValueError('three colors and one shared stored transmission required')
    lower = [[(_exact(value), Fraction())] for value in polytope.lower[:3]]
    upper = [[(_exact(value), Fraction())] for value in polytope.upper[:3]]
    for row, rhs in zip(polytope.matrix, polytope.rhs):
        channels = np.flatnonzero(row[:3])
        if len(channels) != 1 or row[channels[0]] not in (-1, 1):
            raise ValueError('signed unit P coefficients required for exact elimination')
        channel = int(channels[0])
        if row[channel] == 1:
            upper[channel].append((_exact(rhs), -_exact(row[3])))
        else:
            lower[channel].append((-_exact(rhs), _exact(row[3])))
    beta_low, beta_high = _exact(polytope.lower[3]), _exact(polytope.upper[3])
    for lows, highs in zip(lower, upper):
        for c, d in lows:
            for a, b in highs:
                coefficient, rhs = d-b, a-c
                if coefficient > 0:
                    beta_high = min(beta_high, rhs/coefficient)
                elif coefficient < 0:
                    beta_low = max(beta_low, rhs/coefficient)
                elif rhs < 0:
                    return None
    if beta_low > beta_high:
        return None
    beta = (beta_low+beta_high)/2
    point = tuple((max(c+d*beta for c, d in lows)+min(a+b*beta for a, b in highs))/2
        for lows, highs in zip(lower, upper))+(beta,)
    if (any(not _exact(lo) <= value <= _exact(hi)
            for lo, value, hi in zip(polytope.lower, point, polytope.upper))
            or any(sum((_exact(c)*value for c, value in zip(row, point)), Fraction()) > _exact(rhs)
                for row, rhs in zip(polytope.matrix, polytope.rhs))):
        raise ArithmeticError('exact painted outer witness failed its inequalities')
    return point


@dataclass(frozen=True)
class PaintedCleanDisplayFamily:
    background: np.ndarray
    image: np.ndarray
    clean_confirmed: bool
    clean_provenance: str
    paint_depth: int
    paint_recurrence_confirmed: bool = False
    paint_provenance: str = None
    polytope: BoundedPolytope = field(init=False, repr=False)

    def __post_init__(self):
        slack = paint_slack(self.paint_depth)
        if (self.paint_recurrence_confirmed is not True or not isinstance(self.paint_provenance, str)
                or not self.paint_provenance.strip()):
            raise ValueError('independent bounded-paint recurrence provenance required')
        source = CleanDisplayFamily(self.background, self.image, self.clean_confirmed, self.clean_provenance)
        matrix, rhs = source.polytope.matrix, source.polytope.rhs
        # The old P<=255 box made B=0,I=255 exact. The wider box requires
        # one-sided clipping there, just as it does at other clipped sources.
        clipped_zero_background_upper = ((matrix[:, 3] == 0) & (matrix[:, :3].sum(axis=1) == 1) & (rhs == 255))
        rows = np.column_stack((np.eye(3), np.full(3, 255.)))
        coupling = Fraction(255)+slack+255*BETA_ERROR
        family = BoundedPolytope(np.vstack((matrix[~clipped_zero_background_upper], rows)),
            np.concatenate((rhs[~clipped_zero_background_upper], np.full(3, outward_float(coupling, 'upper')))),
            np.zeros(4), np.array([outward_float(Fraction(255)+slack, 'upper')]*3+[1.]))
        object.__setattr__(self, 'background', source.background)
        object.__setattr__(self, 'image', source.image)
        object.__setattr__(self, 'polytope', family)

    def query(self, background):
        background = _colors(background, (3,))
        objectives = np.column_stack((np.eye(3), background.astype(np.float64)))
        witness = outer_witness(self.polytope)
        bound = (dict(status='empty_outer_family', finite_interval=False, lower=None, upper=None)
            if witness is None else self.polytope.bounds(objectives))
        slack = paint_slack(self.paint_depth)
        report = dict(schema='bounded_paint_recurrence_display_envelope_v1',
            source_count=len(self.background), clean_provenance=self.clean_provenance,
            paint_depth=self.paint_depth, paint_provenance=self.paint_provenance,
            paint_step_error_exact=str(PAINT_STEP_ERROR), accumulated_paint_error_exact=str(slack),
            beta_error_exact=str(BETA_ERROR), coupling_rhs_exact=str(Fraction(255)+slack+255*BETA_ERROR),
            premultiplied_upper_exact=str(Fraction(255)+slack),
            paint_model='P0=A0=0; t=RN32(1-a); P=RN32(RN32(a*F)+RN32(t*P)); A=RN32(a+RN32(t*A))',
            native_model='clip(RN32(P + RN32(beta*B)),0,255); beta=RN32(1-A)',
            coefficients_identified=False, source_contract_verified=False,
            paint_contract_verified=False, physical_p_alpha_coupling_assumed=True,
            exact_unrounded_premultiplication_assumed=False, palette_prior_assumed=False, native_candidate=False,
            continuous_outer_nonempty_verified=witness is not None,
            continuous_outer_witness_exact=None if witness is None else [str(v) for v in witness],
            stored_native_feasibility_verified=False,
            product_error_exact=str(PRODUCT_ERROR), addition_error_exact=str(ADDITION_ERROR),
            family_bounds=bound, lower=None, upper=None, rgb8=None,
            display_singleton=False, maximum_native_width=None)
        if bound['status'] != 'bounded' or not bound['finite_interval']:
            return report
        low = [outward_float(_exact(value)-_error(b), 'lower') for b, value in zip(background, bound['lower'])]
        high = [outward_float(_exact(value)+_error(b), 'upper') for b, value in zip(background, bound['upper'])]
        lower, upper = np.clip(low, 0, 255).astype(np.float32), np.clip(high, 0, 255).astype(np.float32)
        lower8, upper8 = (np.rint(value).astype(np.uint8) for value in (lower, upper))
        singleton = bool(np.array_equal(lower8, upper8))
        report.update(lower=_readonly(lower), upper=_readonly(upper), display_singleton=singleton,
            rgb8=_readonly(lower8) if singleton else None,
            maximum_native_width=float(np.max(upper.astype(np.float64)-lower)))
        return report
