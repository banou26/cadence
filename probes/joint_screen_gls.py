"""Bounded source-only controls for a joint fixed-screen artwork quadratic.

This is not a native candidate. A supplied SPD source-time/channel covariance
defines a composite likelihood; its correctness or spatial independence is not
certified here. No covered source residual is used as a known grain donor.
"""
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np


def _real(value, name):
    array = np.asarray(value)
    if array.dtype.kind not in 'fiu':
        raise ValueError(name+' must contain real numbers')
    with np.errstate(over='ignore', invalid='ignore'):
        array = np.array(array, dtype=np.float64, copy=True)
    if not np.isfinite(array).all():
        raise ValueError(name+' must contain finite float64 values')
    return np.frombuffer(array.tobytes(), dtype=np.float64).reshape(array.shape)


def _immutable_float_array(value):
    if not isinstance(value, np.ndarray) or value.dtype != np.dtype(np.float64) or not value.flags.c_contiguous:
        return False
    base = value
    while isinstance(base, np.ndarray):
        if base.flags.writeable:
            return False
        base = base.base
    return isinstance(base, bytes)


def _integers(value, name):
    array = np.asarray(value)
    if array.dtype.kind not in 'iu' or (array.dtype.kind == 'u' and
            np.any(array > np.iinfo(np.int64).max)):
        raise ValueError(name+' must contain signed-int64 representable integers')
    array = np.array(array, dtype=np.int64, copy=True)
    return np.frombuffer(array.tobytes(), dtype=np.int64).reshape(array.shape)


def _mask(value, shape, name):
    array = np.asarray(value)
    if array.dtype != np.dtype(bool) or array.shape != shape:
        raise ValueError(name+' must be a boolean array of the required shape')
    return np.frombuffer(array.tobytes(), dtype=bool).reshape(shape)


def _spd(value, name):
    # Pattern precisions are shared by many screen locations. A bytes-backed
    # float64 matrix is already immutable; do not duplicate its quadratic size.
    matrix = value if _immutable_float_array(value) else _real(value, name)
    if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]
            or matrix.shape[0] == 0 or not np.isfinite(matrix).all()
            or not np.array_equal(matrix, matrix.T)):
        raise ValueError(name+' must be nonempty and exactly symmetric')
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as error:
        raise ValueError(name+' must be positive definite') from error
    return matrix


def project_physical(values):
    """Euclidean projection of [..., P/255 (three channels), alpha]."""
    values = _real(values, 'physical coordinates')
    if values.ndim < 1 or values.shape[-1] != 4:
        raise ValueError('physical coordinates require a final dimension of four')
    rgb, alpha = values[..., :3], values[..., 3]
    descending = np.sort(rgb, axis=-1)[..., ::-1]
    candidates = []
    for count in range(4):
        # Division before summing also avoids an unnecessary large sum.
        a = alpha/(count+1)+np.sum(descending[..., :count]/(count+1), axis=-1)
        a = np.clip(a, 0., 1.)
        candidates.append(np.concatenate((np.clip(rgb, 0., a[..., None]), a[..., None]), axis=-1))
    candidates = np.stack(candidates, axis=-2)
    with np.errstate(over='ignore', invalid='ignore'):
        costs = np.sum((candidates-values[..., None, :])**2, axis=-1)
    if not np.isfinite(costs).all():
        raise ValueError('projection costs exceed finite float64 range')
    chosen = np.argmin(costs, axis=-1)
    return np.take_along_axis(candidates, chosen[..., None, None], axis=-2)[..., 0, :]


def physical_linear_minimizer(gradient):
    """Deterministic vertex minimizing a linear form on the physical set."""
    gradient = _real(gradient, 'gradient')
    if gradient.ndim < 1 or gradient.shape[-1] != 4:
        raise ValueError('gradient requires a final dimension of four')
    cost = gradient[..., 3]+np.sum(np.minimum(gradient[..., :3], 0.), axis=-1)
    occupied = cost < 0
    result = np.zeros_like(gradient)
    result[..., 3] = occupied
    result[..., :3] = occupied[..., None] & (gradient[..., :3] < 0)
    return result


@dataclass(frozen=True, eq=False)
class ScreenBlock:
    """One screen location, with all visible covered source RGB equations.

Rows are source-major, then channel-major. Variables are normalized P/255 and
alpha, while predictions, observations and the covariance remain in code units.
"""

    variable_ids: np.ndarray
    background: np.ndarray
    data: np.ndarray
    precision: np.ndarray
    source_ids: np.ndarray

    def __post_init__(self):
        for name in ('variable_ids', 'source_ids'):
            object.__setattr__(self, name, _integers(getattr(self, name), name))
        for name in ('background', 'data'):
            object.__setattr__(self, name, _real(getattr(self, name), name))
        object.__setattr__(self, 'precision', _spd(self.precision, 'precision'))
        count = len(self.variable_ids) if self.variable_ids.ndim == 1 else 0
        if (count == 0 or self.background.shape != (count, 3)
                or self.data.shape != (count, 3) or self.precision.shape != (3*count, 3*count)
                or self.source_ids.shape != (count,) or len(np.unique(self.source_ids)) != count
                or np.any(self.variable_ids < 0) or np.any(self.source_ids < 0)
                or np.any(self.background < 0) or np.any(self.background > 255)):
            raise ValueError('nonempty unique source rows, valid variable IDs and code-unit backgrounds required')


class ScreenNoiseModel:
    """Coherent Gaussian conditioning under one already-regularized SPD matrix.

No ridge is silently introduced. In particular this class must not be given a
ridge predictor paired with a different unregularized residual covariance.
"""

    __slots__ = ('_mean', '_covariance', '_source_count', '_patterns')

    def __init__(self, mean, covariance):
        self._mean = _real(mean, 'mean')
        self._covariance = _spd(covariance, 'covariance')
        if (self.mean.ndim != 1 or len(self.mean) % 3
                or self.covariance.shape != (len(self.mean), len(self.mean))):
            raise ValueError('source-major mean 3T and covariance 3T by 3T required')
        self._source_count = len(self.mean)//3
        self._patterns = {}

    @property
    def mean(self):
        return self._mean

    @property
    def covariance(self):
        return self._covariance

    @property
    def source_count(self):
        return self._source_count

    def pattern(self, null_times, query_times):
        null_times = _integers(null_times, 'null times')
        query_times = _integers(query_times, 'query times')
        if (null_times.ndim != 1 or query_times.ndim != 1 or not len(query_times)
                or len(np.unique(null_times)) != len(null_times)
                or len(np.unique(query_times)) != len(query_times)
                or np.intersect1d(null_times, query_times).size
                or np.any(null_times < 0) or np.any(query_times < 0)
                or np.any(null_times >= self.source_count) or np.any(query_times >= self.source_count)):
            raise ValueError('distinct disjoint in-range null/query time vectors required')
        key = (tuple(null_times), tuple(query_times))
        if key not in self._patterns:
            observed = (3*null_times[:, None]+np.arange(3)).ravel()
            query = (3*query_times[:, None]+np.arange(3)).ravel()
            cross = self.covariance[np.ix_(query, observed)]
            oo = self.covariance[np.ix_(observed, observed)]
            gain = np.linalg.solve(oo, cross.T).T
            covariance = self.covariance[np.ix_(query, query)]-gain@cross.T
            covariance = _spd((covariance+covariance.T)/2, 'conditional covariance')
            precision = np.linalg.solve(covariance, np.eye(len(query)))
            precision = _spd((precision+precision.T)/2, 'conditional precision')
            self._patterns[key] = MappingProxyType(dict(
                observed=_integers(observed, 'observed coordinates'),
                query=_integers(query, 'query coordinates'), gain=_real(gain, 'gain'),
                covariance=covariance, precision=precision))
        return self._patterns[key]

    @property
    def cached_pattern_count(self):
        return len(self._patterns)


class JointScreenGLS:
    """Matrix-free convex quadratic with independent physical artwork variables."""

    def __init__(self, variable_keys, blocks):
        keys = tuple(tuple(key) for key in variable_keys)
        if (not keys or any(len(key) != 3 or not isinstance(key[0], str) or not key[0]
                or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
                       or v < 0 for v in key[1:]) for key in keys)
                or len(set(keys)) != len(keys)):
            raise ValueError('unique nonempty (drawing ID, canonical y, canonical x) keys required')
        blocks = tuple(blocks)
        if not blocks or any(not isinstance(block, ScreenBlock) or
                np.any(block.variable_ids >= len(keys)) for block in blocks):
            raise ValueError('nonempty ScreenBlocks with in-range artwork variable IDs required')
        self.variable_keys = keys
        self.blocks = blocks
        self.shape = (len(keys), 4)
        self.scalar_rows = sum(block.data.size for block in blocks)
        self.source_report = None

    @classmethod
    def from_sources(cls, *, variable_keys, source_ids, drawing_ids, screen_xy, variable_ids,
                     original, background, visible, known_null, noise):
        """Build from supplied source-only screen trajectories; never infer geometry.

        Arrays are [screen location, source, channel] or [location, source].
        Every visible row is either certified null or a canonical artwork row;
        missing rows are marginalized, not conditioned on. Distinct drawing IDs
        may correlate through noise but can never share one artwork variable.
        """
        if not isinstance(noise, ScreenNoiseModel):
            raise ValueError('an explicit ScreenNoiseModel is required')
        source_ids = _integers(source_ids, 'source IDs')
        screen_xy = _integers(screen_xy, 'screen coordinates')
        drawing_ids = tuple(drawing_ids)
        keys = tuple(tuple(key) for key in variable_keys)
        variable_ids = _integers(variable_ids, 'variable IDs')
        original = _real(original, 'original')
        background = _real(background, 'background')
        if (variable_ids.ndim != 2 or variable_ids.shape[0] == 0
                or variable_ids.shape[1] != noise.source_count
                or source_ids.shape != (noise.source_count,)
                or np.any(source_ids < 0) or len(np.unique(source_ids)) != noise.source_count
                or len(drawing_ids) != noise.source_count
                or screen_xy.shape != (variable_ids.shape[0], 2) or np.any(screen_xy < 0)
                or len(np.unique(screen_xy, axis=0)) != len(screen_xy)
                or any(not isinstance(value, str) or not value for value in drawing_ids)
                or original.shape != (*variable_ids.shape, 3) or background.shape != original.shape
                or np.any(original < 0) or np.any(original > 255)
                or np.any(background < 0) or np.any(background > 255)
                or np.any(variable_ids < -1) or np.any(variable_ids >= len(keys))):
            raise ValueError('bounded original/background source stacks and source identity maps required')
        visible = _mask(visible, variable_ids.shape, 'visible')
        known_null = _mask(known_null, variable_ids.shape, 'known null')
        if np.any(known_null & ~visible) or np.any(known_null & (variable_ids >= 0)):
            raise ValueError('certified null rows must be visible and have no artwork variable')
        covered = visible & ~known_null
        if np.any(covered & (variable_ids < 0)):
            raise ValueError('every visible non-null row requires its artwork variable')
        if any(len(key) != 3 for key in keys):
            raise ValueError('canonical variable keys require three entries')
        for location, t in zip(*np.nonzero(covered)):
            if keys[variable_ids[location, t]][0] != drawing_ids[t]:
                raise ValueError('a source redraw cannot reference another artwork identity')
        blocks, reports = [], []
        for location in range(len(variable_ids)):
            null_times = np.flatnonzero(known_null[location])
            query_times = np.flatnonzero(covered[location])
            if not len(query_times):
                continue
            pattern = noise.pattern(null_times, query_times)
            # Read ONLY certified-null residuals for conditioning, not covered
            # recipient RGB or missing source observations.
            null_values = (original[location, null_times]-background[location, null_times]).ravel()
            mean = noise.mean[pattern['query']]+pattern['gain']@(
                null_values-noise.mean[pattern['observed']])
            data = original[location, query_times]-background[location, query_times]-mean.reshape(-1, 3)
            blocks.append(ScreenBlock(variable_ids[location, query_times],
                background[location, query_times], data, pattern['precision'], source_ids[query_times]))
            reports.append(dict(screen_index=location, screen_xy=screen_xy[location].tolist(),
                null_source_ids=source_ids[null_times].tolist(),
                covered_source_ids=source_ids[query_times].tolist(), conditional_mean=mean.reshape(-1, 3).tolist()))
        result = cls(keys, blocks)
        result.source_report = dict(blocks=reports, visible_covered_rows=int(np.count_nonzero(covered)),
            certified_null_rows=int(np.count_nonzero(known_null)), unavailable_rows=int(np.count_nonzero(~visible)),
            covariance_scope='supplied SPD time/channel model; screen blocks form a composite likelihood',
            covariance_or_stationarity_validated_here=False, all_visible_absolute_rows_retained=True)
        return result

    def _point(self, value):
        value = _real(value, 'artwork coordinates')
        if value.shape != self.shape:
            raise ValueError('one normalized physical row per artwork variable is required')
        return value

    def apply(self, value):
        value = self._point(value)
        return tuple(255*value[block.variable_ids, :3]
            - value[block.variable_ids, 3, None]*block.background for block in self.blocks)

    def adjoint(self, rows):
        rows = tuple(rows)
        if len(rows) != len(self.blocks):
            raise ValueError('one row array per screen block is required')
        result = np.zeros(self.shape)
        for block, values in zip(self.blocks, rows):
            values = _real(values, 'adjoint rows')
            if values.shape != block.data.shape:
                raise ValueError('adjoint rows must preserve the source/channel shape')
            np.add.at(result[:, :3], block.variable_ids, 255*values)
            np.add.at(result[:, 3], block.variable_ids, -np.sum(block.background*values, axis=1))
        return result

    def _weighted(self, rows):
        return tuple((block.precision@values.ravel()).reshape(values.shape)
            for block, values in zip(self.blocks, rows))

    def normal(self, value):
        return self.adjoint(self._weighted(self.apply(value)))

    def connected_components(self):
        """Deterministic conservative block components, including unused variables.

        All variables in a screen block stay together, even if a precision entry
        happens to be zero. Each returned block is therefore retained in full.
        An isolated unused variable has no equations and remains unidentifiable.
        """
        parents = np.arange(self.shape[0])

        def root(index):
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]
            return int(index)

        for block in self.blocks:
            first = root(block.variable_ids[0])
            for variable in block.variable_ids[1:]:
                other = root(variable)
                if first != other:
                    smaller, larger = min(first, other), max(first, other)
                    parents[larger] = smaller
                    first = smaller
        groups = {}
        for variable in range(self.shape[0]):
            groups.setdefault(root(variable), dict(variable_ids=[], block_ids=[]))['variable_ids'].append(variable)
        for block_id, block in enumerate(self.blocks):
            groups[root(block.variable_ids[0])]['block_ids'].append(block_id)
        return tuple(dict(variable_ids=tuple(group['variable_ids']), block_ids=tuple(group['block_ids']))
            for _, group in sorted(groups.items()))

    def component_model(self, index):
        """Reindex one full connected component; never remove an observation row."""
        components = self.connected_components()
        if (isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer))
                or index < 0 or index >= len(components)):
            raise ValueError('an in-range component index is required')
        component = components[index]
        if not component['block_ids']:
            raise ValueError('an unused variable has no fitted component equations')
        variables = component['variable_ids']
        local = {global_id: local_id for local_id, global_id in enumerate(variables)}
        blocks = []
        for block_id in component['block_ids']:
            block = self.blocks[block_id]
            blocks.append(ScreenBlock([local[value] for value in block.variable_ids],
                block.background, block.data, block.precision, block.source_ids))
        return JointScreenGLS([self.variable_keys[value] for value in variables], blocks)

    def storage_report(self):
        """Count retained numeric payload; excludes Python and caller source stacks."""
        precisions = {id(block.precision): block.precision for block in self.blocks}
        row_bytes = sum(block.variable_ids.nbytes+block.source_ids.nbytes+
            block.background.nbytes+block.data.nbytes for block in self.blocks)
        precision_bytes = sum(value.nbytes for value in precisions.values())
        return dict(screen_blocks=len(self.blocks), artwork_variables=self.shape[0], scalar_rows=self.scalar_rows,
            distinct_precision_buffers=len(precisions), precision_bytes=precision_bytes, row_bytes=row_bytes,
            retained_numeric_bytes=precision_bytes+row_bytes,
            point_bytes=8*int(np.prod(self.shape)), python_and_source_stack_overhead_included=False)

    def objective_gradient(self, value):
        residuals = tuple(prediction-block.data for prediction, block in zip(self.apply(value), self.blocks))
        weighted = self._weighted(residuals)
        objective = .5*sum(float(np.sum(residual*weight)) for residual, weight in zip(residuals, weighted))
        gradient = self.adjoint(weighted)
        if not np.isfinite(objective) or not np.isfinite(gradient).all():
            raise ValueError('quadratic arithmetic exceeded finite float64 range')
        return objective, gradient

    def solve(self, initial, *, max_iterations=1000, gap_tolerance=1e-8, initial_lipschitz=1.):
        """Monotone projected gradient with backtracking and a numerical FW gap.

        The gap refers to this floating-point quadratic, not a rigorous solver
        certificate, alpha identifiability, covariance validity or image error.
        """
        if (isinstance(max_iterations, (bool, np.bool_)) or not isinstance(max_iterations, (int, np.integer))
                or max_iterations < 1 or not np.isfinite(gap_tolerance) or gap_tolerance < 0
                or not np.isfinite(initial_lipschitz) or initial_lipschitz <= 0):
            raise ValueError('positive iteration/step settings and a finite nonnegative gap tolerance required')
        point = project_physical(self._point(initial))
        lipschitz = float(initial_lipschitz)
        history = []
        backtracks = 0
        for iteration in range(max_iterations+1):
            objective, gradient = self.objective_gradient(point)
            vertex = physical_linear_minimizer(gradient)
            gap = float(np.sum(gradient*(point-vertex)))
            history.append(objective)
            if gap <= gap_tolerance or iteration == max_iterations:
                return dict(status='numerical_gap' if gap <= gap_tolerance else 'iteration_limit',
                    point=point, objective=objective, numerical_gap=gap, iterations=iteration,
                    objective_history=history, backtracks=backtracks, lipschitz=lipschitz,
                    exact_solver_or_noise_certificate=False)
            for _ in range(80):
                candidate = project_physical(point-gradient/lipschitz)
                delta = candidate-point
                candidate_objective, _ = self.objective_gradient(candidate)
                upper = objective+float(np.sum(gradient*delta))+.5*lipschitz*float(np.sum(delta*delta))
                if candidate_objective <= min(objective, upper):
                    break
                lipschitz *= 2
                backtracks += 1
            else:
                return dict(status='line_search_unresolved', point=point, objective=objective,
                    numerical_gap=gap, iterations=iteration, objective_history=history,
                    backtracks=backtracks, lipschitz=lipschitz, exact_solver_or_noise_certificate=False)
            point = candidate
            lipschitz *= .8
        raise AssertionError('bounded iteration loop must return')
