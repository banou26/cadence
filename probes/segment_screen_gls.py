"""Sparse bounded controls for V16-to-proposal scalar artwork segments.

Each screen block retains its entire covered residual vector, including rows
whose artwork is fixed. The supplied covariance and frozen artwork are model
assumptions; this module provides no noise, quality or exact solver certificate.
"""
import numpy as np
from scipy import sparse
from scipy.optimize import minimize

from probes.joint_screen_gls import JointScreenGLS, _integers, _real, _spd


class SegmentAccumulator:
    """Compile 0.5*lambda'A lambda - b'lambda + constant in screen order."""

    def __init__(self, n_variables, *, maximum_entries=2_000_000):
        if (isinstance(n_variables, (bool, np.bool_)) or not isinstance(n_variables, (int, np.integer))
                or n_variables < 0 or isinstance(maximum_entries, (bool, np.bool_))
                or not isinstance(maximum_entries, (int, np.integer)) or maximum_entries < 1):
            raise ValueError('nonnegative variable count and positive entry budget required')
        self.n_variables = int(n_variables)
        self.maximum_entries = int(maximum_entries)
        self._rows, self._columns, self._values = [], [], []
        self._linear = np.zeros(n_variables)
        self._constant = 0.
        self._entries = self._blocks = self._scalar_rows = self._inactive_rows = 0
        self._maximum_active = 0

    def add_block(self, variable_ids, delta_prediction, residual, precision):
        """Add full visible covered RGB rows, never just the selected subset.

        ``residual`` is original I-B-conditioned_null_mean-H(theta_baseline).
        ``delta_prediction`` is H(theta_proposal-theta_baseline) per source row.
        Rows with ID -1 are fixed and require an exactly zero delta, but their
        residuals still contribute through all off-diagonal precision entries.
        """
        ids = _integers(variable_ids, 'segment variable IDs')
        delta = _real(delta_prediction, 'segment prediction delta')
        residual = _real(residual, 'full covered residual')
        precision = _spd(precision, 'covered precision')
        if (ids.ndim != 1 or not len(ids) or np.any(ids < -1) or np.any(ids >= self.n_variables)
                or delta.shape != (len(ids), 3) or residual.shape != delta.shape
                or precision.shape != (3*len(ids), 3*len(ids))
                or np.any(delta[ids < 0] != 0)):
            raise ValueError('consistent full RGB rows and exact-zero inactive prediction deltas required')
        active = np.unique(ids[ids >= 0])
        if self._entries+len(active)**2 > self.maximum_entries:
            raise ValueError('compiled sparse entry budget exceeded')
        design = np.zeros((residual.size, len(active)))
        selected_rows = np.flatnonzero(ids >= 0)
        if len(active):
            column = np.searchsorted(active, ids[selected_rows])
            for channel in range(3):
                design[3*selected_rows+channel, column] = delta[selected_rows, channel]
        weighted_residual = precision@residual.ravel()
        constant = .5*float(residual.ravel()@weighted_residual)
        linear = design.T@weighted_residual
        matrix = design.T@precision@design
        matrix = (matrix+matrix.T)/2
        if (not np.isfinite(constant) or not np.isfinite(linear).all()
                or not np.isfinite(matrix).all()):
            raise ValueError('normal-equation arithmetic exceeded finite float64 range')
        if len(active):
            self._rows.append(np.repeat(active, len(active)))
            self._columns.append(np.tile(active, len(active)))
            self._values.append(matrix.ravel())
            self._linear[active] += linear
        self._constant += constant
        self._entries += len(active)**2
        self._blocks += 1
        self._scalar_rows += residual.size
        self._inactive_rows += int(np.count_nonzero(ids < 0))
        self._maximum_active = max(self._maximum_active, len(active))

    def finish(self):
        """Return an independent compiled packet; later accumulation cannot alter it."""
        if self._entries:
            matrix = sparse.coo_matrix((np.concatenate(self._values),
                (np.concatenate(self._rows), np.concatenate(self._columns))),
                shape=(self.n_variables, self.n_variables)).tocsr()
            matrix.sum_duplicates()
            # Sparse duplicate reduction may sum (i,j) and (j,i) in different
            # floating-point orders. Restore the same symmetric quadratic used
            # by objective and gradient; this is not an exact-arithmetic proof.
            matrix = .5*matrix+.5*matrix.T
            matrix.eliminate_zeros()
            matrix.sort_indices()
        else:
            matrix = sparse.csr_matrix((self.n_variables, self.n_variables), dtype=np.float64)
        if (not np.isfinite(matrix.data).all() or not np.isfinite(self._linear).all()
                or not np.isfinite(self._constant)):
            raise ValueError('accumulated quadratic exceeded finite float64 range')
        return SegmentQuadratic(matrix, self._linear, self._constant,
            dict(screen_blocks=self._blocks, scalar_rows=self._scalar_rows,
                inactive_source_rows=self._inactive_rows, maximum_active_variables_in_block=self._maximum_active,
                duplicate_sparse_entries=self._entries, compiled_nonzeros=matrix.nnz,
                matrix_symmetrized_after_duplicate_accumulation=True,
                inactive_covered_residuals_retained=True, covariance_validated_against_sources_here=False))


class SegmentQuadratic:
    """Compiled empirical quadratic. Normally constructed with the accumulator."""

    def __init__(self, matrix, linear, constant, report):
        if not sparse.isspmatrix_csr(matrix):
            raise ValueError('a compiled CSR matrix is required')
        self.matrix = matrix.copy()
        self.linear = _real(linear, 'linear coefficient')
        if (self.linear.ndim != 1 or self.matrix.shape != (len(self.linear), len(self.linear))
                or not np.isfinite(self.matrix.data).all() or not np.isfinite(constant)
                or (self.matrix-self.matrix.T).nnz):
            raise ValueError('finite symmetric compiled quadratic required')
        self.constant = float(constant)
        self.report = dict(report)
        self.n_variables = len(self.linear)

    def objective_gradient(self, point):
        """Reduced objective relative to lambda=0; avoids subtracting large constants."""
        point = _real(point, 'segment coordinates')
        if point.shape != (self.n_variables,):
            raise ValueError('one coordinate per selected segment required')
        product = self.matrix@point
        objective = .5*float(point@product)-float(self.linear@point)
        gradient = product-self.linear
        if not np.isfinite(objective) or not np.isfinite(gradient).all():
            raise ValueError('quadratic evaluation exceeded finite float64 range')
        return objective, gradient

    def solve(self, *, initial=None, max_iterations=2000, gap_tolerance=1e-7, maximum_polish_sweeps=100):
        """SciPy L-BFGS-B plus bounded cyclic coordinate polish; numerical gap only."""
        if (isinstance(max_iterations, (bool, np.bool_)) or not isinstance(max_iterations, (int, np.integer))
                or max_iterations < 1 or not np.isfinite(gap_tolerance) or gap_tolerance < 0
                or isinstance(maximum_polish_sweeps, (bool, np.bool_))
                or not isinstance(maximum_polish_sweeps, (int, np.integer)) or maximum_polish_sweeps < 0):
            raise ValueError('positive iteration budget and finite nonnegative gap tolerance required')
        initial = np.zeros(self.n_variables) if initial is None else _real(initial, 'initial segments')
        if initial.shape != (self.n_variables,) or np.any(initial < 0) or np.any(initial > 1):
            raise ValueError('initial segment coordinates must be inside the unit box')
        if not self.n_variables:
            return dict(status='no_variables', point=initial, reduced_objective=0., numerical_gap=0.,
                iterations=0, polish_sweeps=0, optimizer_success=True, exact_solver_or_quality_certificate=False)
        result = minimize(self.objective_gradient, initial, method='L-BFGS-B', jac=True,
            bounds=[(0., 1.)]*self.n_variables,
            options=dict(maxiter=int(max_iterations), ftol=0., gtol=1e-12, maxls=40, maxcor=20))
        point = np.array(_real(result.x, 'optimizer segment coordinates'), copy=True)
        if np.any(point < 0) or np.any(point > 1):
            raise ValueError('optimizer returned coordinates outside the segment box')
        objective, gradient = self.objective_gradient(point)
        vertex = (gradient < 0).astype(float)
        gap = float(gradient@(point-vertex))
        columns = self.matrix.tocsc()
        diagonal = self.matrix.diagonal()
        if np.any(diagonal < 0):
            raise ValueError('compiled normal matrix has a negative diagonal')
        sweeps = 0
        while gap > gap_tolerance and sweeps < maximum_polish_sweeps:
            # Each coordinate solves its one-dimensional box quadratic exactly
            # in real arithmetic. Recompute the full gradient after every sweep
            # so sparse incremental updates cannot accumulate unreported drift.
            gradient = np.array(gradient, copy=True)
            for coordinate in range(self.n_variables):
                if diagonal[coordinate] > 0:
                    with np.errstate(over='ignore'):
                        value = np.clip(point[coordinate]-gradient[coordinate]/diagonal[coordinate], 0., 1.)
                else:
                    value = point[coordinate] if gradient[coordinate] == 0 else float(gradient[coordinate] < 0)
                change = value-point[coordinate]
                if change:
                    start, end = columns.indptr[coordinate:coordinate+2]
                    gradient[columns.indices[start:end]] += columns.data[start:end]*change
                    point[coordinate] = value
            sweeps += 1
            objective, gradient = self.objective_gradient(point)
            vertex = (gradient < 0).astype(float)
            gap = float(gradient@(point-vertex))
        return dict(status='numerical_gap' if gap <= gap_tolerance else 'numerically_unresolved',
            point=point, reduced_objective=objective, numerical_gap=gap,
            iterations=int(result.nit), polish_sweeps=sweeps, optimizer_success=bool(result.success),
            optimizer_message=str(result.message), exact_solver_or_quality_certificate=False)


def compile_segments(model, baseline, proposal, selected_ids):
    """Bounded reference facade from a complete JointScreenGLS source model."""
    if not isinstance(model, JointScreenGLS):
        raise ValueError('a complete joint-screen model is required')
    baseline, proposal = model._point(baseline), model._point(proposal)
    for values in (baseline, proposal):
        if (np.any(values < 0) or np.any(values > 1)
                or np.any(values[:, :3] > values[:, 3, None])):
            raise ValueError('both artwork endpoints must satisfy the normalized physical constraints')
    selected = _integers(selected_ids, 'selected artwork variables')
    if (selected.ndim != 1 or len(np.unique(selected)) != len(selected)
            or np.any(selected < 0) or np.any(selected >= model.shape[0])):
        raise ValueError('distinct in-range selected artwork variable IDs required')
    lookup = np.full(model.shape[0], -1, np.int64)
    lookup[selected] = np.arange(len(selected))
    delta = np.zeros(model.shape)
    delta[selected] = proposal[selected]-baseline[selected]
    accumulator = SegmentAccumulator(len(selected))
    for block, old, change in zip(model.blocks, model.apply(baseline), model.apply(delta)):
        accumulator.add_block(lookup[block.variable_ids], change, block.data-old, block.precision)
    result = accumulator.finish()
    result.report.update(selected_global_ids=selected.tolist(),
        selected_variable_keys=[model.variable_keys[index] for index in selected],
        endpoint_artwork_and_unselected_coefficients_fixed=True)
    return result
