"""Conditional local color-box mixtures, not source-only material recovery."""
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

from probes.clean_display_envelope import _colors, _error, _exact, _readonly
from probes.contrast_linear_bounds import BoundedPolytope, outward_float
from probes.painted_display_envelope import PaintedCleanDisplayFamily
from probes.source_effective_color import contains_exact, ideal_errors


PAINT_DEPTH = 128
NEIGHBOR_OFFSETS = frozenset(((-1, 0), (1, 0), (0, -1), (0, 1)))
PROPOSAL_OPTIONS = dict(maxiter=1000, time_limit=1.)


def _provenance(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(name+' requires explicit nonempty provenance')
    return value


def _boxes(lower, upper, offsets, provenance):
    if (not isinstance(lower, np.ndarray) or lower.dtype != np.float64 or lower.ndim != 2
            or lower.shape[1:] != (3,) or not 1 <= len(lower) <= 4
            or not isinstance(upper, np.ndarray) or upper.dtype != np.float64 or upper.shape != lower.shape
            or not np.isfinite(lower).all() or not np.isfinite(upper).all()
            or np.any(lower < 0) or np.any(upper > 255) or np.any(lower > upper)):
        raise ValueError('one to four complete finite float64 RGB interval boxes in [0,255] required')
    count = len(lower)
    if (not isinstance(offsets, np.ndarray) or offsets.dtype != np.int64 or offsets.shape != (count, 2)
            or len(set(map(tuple, offsets))) != count
            or any(tuple(row) not in NEIGHBOR_OFFSETS for row in offsets)):
        raise ValueError('distinct immediate cardinal-neighbor int64 offsets required')
    if (not isinstance(provenance, tuple) or len(provenance) != count
            or any(not isinstance(value, str) or not value.strip() for value in provenance)):
        raise ValueError('one independent full-interval provenance per original neighbor required')
    # Only exact bitwise duplicate boxes share a variable. Original offsets,
    # intervals and provenance remain intact; no midpoint or RGB8 is substituted.
    words = np.column_stack((lower.view(np.uint64), upper.view(np.uint64)))
    keys = [tuple(map(int, row)) for row in words]
    unique = sorted(set(keys))
    first = [keys.index(key) for key in unique]
    assignment = np.array([unique.index(key) for key in keys], np.int64)
    return lower[first], upper[first], assignment


def _propose_witness(polytope):
    """One bounded numerical proposal, independently checked as exact rationals.

    Numerical infeasibility, timeout, malformed output and an inexact feasible
    point all remain unknown. This function never proves an empty polytope.
    """
    try:
        result = linprog(np.zeros(len(polytope.lower)), A_ub=polytope.matrix,
            b_ub=polytope.rhs, bounds=np.column_stack((polytope.lower, polytope.upper)),
            method='highs', options=dict(PROPOSAL_OPTIONS))
    except Exception as error:
        return None, dict(status='proposal_solver_exception', detail=type(error).__name__+': '+str(error))
    try:
        info = dict(status='proposal_not_verified', solver_status=int(result.status),
            solver_success=bool(result.success), solver_message=str(result.message))
        if info['solver_status'] != 0 or not info['solver_success']:
            return None, info
        value = np.asarray(result.x)
        if (value.dtype != np.float64 or value.shape != polytope.lower.shape
                or not np.isfinite(value).all()):
            return None, dict(info, status='malformed_proposal')
        point = tuple(_exact(v) for v in value)
        if not contains_exact(polytope, point):
            return None, dict(info, status='proposal_failed_exact_check')
        return point, dict(info, status='proposal_exactly_verified')
    except (AttributeError, TypeError, ValueError, OverflowError) as error:
        return None, dict(status='malformed_proposal', detail=str(error))


@dataclass(frozen=True, kw_only=True, eq=False)
class ConditionalLocalColorMixture:
    """Outer native (P,beta,lambda) family under an unverified local spatial prior.

    Each basis box encloses a neighbor's ideal effective foreground color.
    Caller contracts include complete visible same-art source rows, supplied
    integer registration/background, independently clean originals, at most128
    separate float32 paints, independently proved basis intervals and at least
    two joint visible source IDs per neighbor. No such contract is inferred here.

    The added, unverified assumption is that target ideal effective color lies
    in the convex hull of these neighbor colors. No exact opacity or color is
    imposed. Empty bases, unseen targets, grain and non-cardinal stencils refuse.
    """
    background: np.ndarray
    image: np.ndarray
    basis_lower: np.ndarray
    basis_upper: np.ndarray
    neighbor_offsets: np.ndarray
    basis_provenance: tuple
    source_provenance: str
    clean_provenance: str
    paint_provenance: str
    clean_confirmed: bool = False
    complete_sources_confirmed: bool = False
    paint_recurrence_confirmed: bool = False
    basis_intervals_confirmed: bool = False
    local_basis_prior_assumed: bool = False
    polytope: BoundedPolytope = field(init=False, repr=False)
    source_family: PaintedCleanDisplayFamily = field(init=False, repr=False)
    unique_lower: np.ndarray = field(init=False, repr=False)
    unique_upper: np.ndarray = field(init=False, repr=False)
    basis_group_ids: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        if any(value is not True for value in (self.clean_confirmed, self.complete_sources_confirmed,
                self.paint_recurrence_confirmed, self.basis_intervals_confirmed, self.local_basis_prior_assumed)):
            raise ValueError('explicit clean/source/paint/interval contracts and conditional spatial prior required')
        for name in ('source_provenance', 'clean_provenance', 'paint_provenance'):
            _provenance(getattr(self, name), name)
        low, high, assignment = _boxes(self.basis_lower, self.basis_upper,
            self.neighbor_offsets, self.basis_provenance)
        source = PaintedCleanDisplayFamily(self.background, self.image, True,
            self.clean_provenance, PAINT_DEPTH, True, self.paint_provenance)
        count = len(low)
        rows = [row for row in np.pad(source.polytope.matrix, ((0, 0), (0, count)))]
        rhs = list(source.polytope.rhs)
        eps_p, eps_beta = ideal_errors(PAINT_DEPTH)
        row = np.r_[np.zeros(4), np.ones(count)]
        rows.append(row); rhs.append(1.)
        for channel in range(3):
            row = np.zeros(4+count); row[channel] = -1.; row[4:] = low[:, channel]
            rows.append(row); rhs.append(outward_float(eps_p, 'upper'))
            row = np.zeros(4+count); row[channel] = 1.; row[4:] = -high[:, channel]
            rows.append(row); rhs.append(outward_float(eps_p, 'upper'))
        row = np.r_[np.zeros(3), 1., np.ones(count)]
        rows.extend((row, -row))
        rhs.extend((outward_float(1+eps_beta, 'upper'), outward_float(-1+eps_beta, 'upper')))
        family = BoundedPolytope(np.asarray(rows), np.asarray(rhs),
            np.r_[source.polytope.lower, np.zeros(count)], np.r_[source.polytope.upper, np.ones(count)])
        object.__setattr__(self, 'source_family', source)
        object.__setattr__(self, 'polytope', family)
        object.__setattr__(self, 'background', source.background)
        object.__setattr__(self, 'image', source.image)
        for name, value in (('basis_lower', self.basis_lower), ('basis_upper', self.basis_upper),
                ('neighbor_offsets', self.neighbor_offsets), ('unique_lower', low), ('unique_upper', high),
                ('basis_group_ids', assignment)):
            object.__setattr__(self, name, _readonly(value))

    def compatibility(self, *, witness=None, propose=True):
        """Prove only continuous outer nonemptiness with a checked rational point.

        A supplied witness must use Fraction coordinates in canonical unique-box
        order, after native P_RGB and beta. Invalid supplied points do not trigger
        fallback selection; proposal failure and absence remain explicit unknown.
        No exact emptiness, stored paint feasibility or prior completeness claim.
        """
        if type(propose) is not bool:
            raise ValueError('explicit Python boolean witness-proposal policy required')
        eps_p, eps_beta = ideal_errors(PAINT_DEPTH)
        point = None
        if witness is not None:
            point = tuple(witness)
            if not contains_exact(self.polytope, point):
                point = None
                search = dict(status='supplied_witness_failed_exact_check')
            else:
                search = dict(status='supplied_witness_exactly_verified')
        elif propose:
            point, search = _propose_witness(self.polytope)
        else:
            search = dict(status='no_witness_supplied_or_proposed')
        return dict(schema='conditional_local_color_mixture_v1',
            status='conditional_outer_nonempty' if point is not None else 'conditional_nonemptiness_unknown',
            source_count=len(self.background), neighbor_count=len(self.basis_lower),
            unique_box_count=len(self.unique_lower), paint_depth=PAINT_DEPTH,
            source_provenance=self.source_provenance, clean_provenance=self.clean_provenance,
            paint_provenance=self.paint_provenance, basis_provenance=self.basis_provenance,
            neighbor_offsets=self.neighbor_offsets, basis_lower=self.basis_lower, basis_upper=self.basis_upper,
            unique_lower=self.unique_lower, unique_upper=self.unique_upper, basis_group_ids=self.basis_group_ids,
            ideal_p_error_exact=str(eps_p), ideal_beta_error_exact=str(eps_beta),
            source_inequality_rows=len(self.source_family.polytope.rhs),
            native_premultiplied_upper=self.source_family.polytope.upper[:3],
            continuous_outer_nonempty_verified=point is not None,
            witness_exact=None if point is None else [str(v) for v in point], witness_search=search,
            exact_emptiness_proved=False, stored_native_feasibility_verified=False,
            conditional_spatial_prior=True, local_basis_completeness_verified=False,
            source_contract_verified=False, basis_interval_proofs_verified=False, paint_contract_verified=False,
            opacity_identified=False, coefficients_identified=False, source_only_recovery=False,
            native_admission=False, resampling_covered=False)

    def query(self, background, *, witness=None, propose=True):
        """Conditional clipped native RGB8 envelope for one supplied float32 B.

        Compatibility is source/prior-only; the proposal objective does not use
        query B. No output interval or singleton is published without an exactly
        verified rational witness and exact outer-bound certificates.
        """
        background = _colors(background, (3,))
        report = self.compatibility(witness=witness, propose=propose)
        report.update(query_background=_readonly(background), family_bounds=None,
            lower=None, upper=None, rgb8=None, conditional_display_singleton=False,
            maximum_native_width=None)
        if not report['continuous_outer_nonempty_verified']:
            return report
        objectives = np.column_stack((np.eye(3), background.astype(np.float64),
            np.zeros((3, len(self.unique_lower)))))
        bounds = self.polytope.bounds(objectives)
        report['family_bounds'] = bounds
        if bounds['status'] != 'bounded' or not bounds['finite_interval']:
            return dict(report, status='conditional_query_solver_failure')
        low = [outward_float(_exact(v)-_error(b), 'lower') for b, v in zip(background, bounds['lower'])]
        high = [outward_float(_exact(v)+_error(b), 'upper') for b, v in zip(background, bounds['upper'])]
        lower, upper = np.clip(low, 0, 255).astype(np.float32), np.clip(high, 0, 255).astype(np.float32)
        low8, high8 = np.rint(lower).astype(np.uint8), np.rint(upper).astype(np.uint8)
        singleton = bool(np.array_equal(low8, high8))
        return dict(report, status='conditional_query_bounded', lower=_readonly(lower), upper=_readonly(upper),
            rgb8=_readonly(low8) if singleton else None, conditional_display_singleton=singleton,
            maximum_native_width=float(np.max(upper.astype(np.float64)-lower)))
