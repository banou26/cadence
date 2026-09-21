"""Small clean-source output envelopes, without material or opacity priors.

The unknowns are stored float32 P and beta=RN32(1-alpha). Their continuous
range relaxation includes independently rounded coefficients, even when
P<=255*alpha no longer holds exactly. No renderer uses this analytic helper.
"""
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from probes.contrast_linear_bounds import BoundedPolytope, outward_float


PRODUCT_ERROR = Fraction(1, 2**17)
ADDITION_ERROR = Fraction(1, 2**16)


def _exact(value):
    return Fraction.from_float(float(value))


def _readonly(value):
    value = np.ascontiguousarray(value)
    return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)


def _colors(value, shape):
    value = np.asarray(value)
    if (value.dtype != np.float32 or value.shape != shape
            or not np.isfinite(value).all() or np.any((value < 0) | (value > 255))):
        raise ValueError('finite float32 colors in [0,255] with the declared shape required')
    return value


def _error(background):
    # beta*B<=255 and P+RN32(beta*B)<=510. At B=0 both operations are exact.
    return Fraction() if background == 0 else PRODUCT_ERROR+ADDITION_ERROR


def _outer_witness(polytope):
    """Eliminate P exactly to prove nonemptiness of this continuous outer box."""
    lower = [[(Fraction(), Fraction())] for _ in range(3)]
    upper = [[(Fraction(255), Fraction())] for _ in range(3)]
    for row, rhs in zip(polytope.matrix, polytope.rhs):
        channel, = np.flatnonzero(row[:3])
        if row[channel] == 1:
            upper[channel].append((_exact(rhs), -_exact(row[3])))
        elif row[channel] == -1:
            lower[channel].append((-_exact(rhs), _exact(row[3])))
        else:
            raise ValueError('source family must have signed unit P coefficients')
    beta_low, beta_high = Fraction(), Fraction(1)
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
        raise ArithmeticError('exact continuous source witness failed its own inequalities')
    return point


@dataclass(frozen=True)
class CleanDisplayFamily:
    """Outer source family for one visible, registered, unchanged artwork texel.

    Caller contracts: complete source samples, exact registration/backgrounds,
    no foreground occlusion, declared zero noise, and the stated native model.
    The constructor does not establish those contracts from an RGB array.
    """
    background: np.ndarray
    image: np.ndarray
    clean_confirmed: bool
    clean_provenance: str
    polytope: BoundedPolytope = None

    def __post_init__(self):
        background = np.asarray(self.background)
        if background.ndim != 2 or not 1 <= len(background) <= 64:
            raise ValueError('one to64 complete visible original samples required')
        background = _colors(background, (len(background), 3))
        image = _colors(self.image, background.shape)
        if (self.clean_confirmed is not True or not isinstance(self.clean_provenance, str)
                or not self.clean_provenance.strip() or self.polytope is not None):
            raise ValueError('explicit independent clean contract and no supplied family required')
        rows, bounds = [], []
        for bg, observed in zip(background, image):
            for channel, (b, value) in enumerate(zip(bg, observed)):
                row = [0., 0., 0., float(b)]
                row[channel] = 1.
                error = _error(b)
                # Clipped255 gives only a lower bound on the unclipped sum.
                # Clipped0 needs no lower constraint beyond nonnegative P/beta.
                if value < 255 or b == 0:
                    rows.append(row)
                    bounds.append(outward_float(_exact(value)+error, 'upper'))
                if value > 0 or b == 0:
                    rows.append([-v for v in row])
                    bounds.append(outward_float(-_exact(value)+error, 'upper'))
        family = BoundedPolytope(np.asarray(rows).reshape(-1, 4), np.asarray(bounds),
            np.zeros(4), np.array([255., 255., 255., 1.]))
        object.__setattr__(self, 'background', _readonly(background))
        object.__setattr__(self, 'image', _readonly(image))
        object.__setattr__(self, 'polytope', family)

    def query(self, background):
        """Bound clipped native query color; equality refers to pre-encode RGB8.

        A rational witness first proves the continuous outer family nonempty,
        not that a stored native model exists. Source/model correctness remains
        a caller contract. Solver failure returns no display certificate.
        """
        background = _colors(background, (3,))
        objectives = np.column_stack((np.eye(3), background.astype(np.float64)))
        witness = _outer_witness(self.polytope)
        bound = (dict(status='empty_outer_family', finite_interval=False, lower=None, upper=None)
            if witness is None else self.polytope.bounds(objectives))
        report = dict(schema='clean_stored_transmission_display_envelope_v1',
            source_count=len(self.background), clean_provenance=self.clean_provenance,
            native_model='clip(RN32(P + RN32(beta*B)),0,255); beta=RN32(1-alpha)',
            coefficients_identified=False, source_contract_verified=False,
            physical_p_alpha_coupling_assumed=False, native_candidate=False,
            continuous_outer_nonempty_verified=witness is not None,
            continuous_outer_witness_exact=None if witness is None else [str(v) for v in witness],
            stored_native_feasibility_verified=False,
            product_error_exact=str(PRODUCT_ERROR), addition_error_exact=str(ADDITION_ERROR),
            family_bounds=bound, lower=None, upper=None, rgb8=None,
            display_singleton=False, maximum_native_width=None)
        if bound['status'] != 'bounded' or not bound['finite_interval']:
            return report
        low, high = [], []
        for b, lower, upper in zip(background, bound['lower'], bound['upper']):
            low.append(outward_float(_exact(lower)-_error(b), 'lower'))
            high.append(outward_float(_exact(upper)+_error(b), 'upper'))
        lower = np.clip(low, 0, 255).astype(np.float32)
        upper = np.clip(high, 0, 255).astype(np.float32)
        lower8, upper8 = (np.rint(value).astype(np.uint8) for value in (lower, upper))
        singleton = bool(np.array_equal(lower8, upper8))
        report.update(lower=_readonly(lower), upper=_readonly(upper),
            display_singleton=singleton, rgb8=_readonly(lower8) if singleton else None,
            maximum_native_width=float(np.max(upper.astype(np.float64)-lower)))
        return report
