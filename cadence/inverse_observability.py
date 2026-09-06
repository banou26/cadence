"""Bounded global numerical diagnostics for a supplied joint forward model.

Pass the undamped, preferably column-normalized normal matrix H=A.T@A. Include
every variable of each actually observed texel in active_columns, including an
all-zero opacity column. This module does not choose texels, fit pixels, infer
visibility, regularize a model, or establish unique original artwork.
"""
import math

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import ArpackNoConvergence, eigsh


def _normal_and_columns(normal, active_columns):
    if sparse.issparse(normal):
        if not np.issubdtype(normal.dtype, np.number) or np.iscomplexobj(normal.data):
            raise ValueError('normal matrix must be real numeric')
        matrix = normal.astype(np.float64).tocsr(copy=True)
        matrix.sum_duplicates()
        matrix.eliminate_zeros()
        finite = np.isfinite(matrix.data).all()
    else:
        raw = np.asarray(normal)
        if (raw.ndim != 2 or not np.issubdtype(raw.dtype, np.number)
                or np.iscomplexobj(raw)):
            raise ValueError('normal matrix must be a real numeric square matrix')
        finite = np.isfinite(raw).all()
        matrix = sparse.csr_matrix(raw, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not finite:
        raise ValueError('normal matrix must be finite and square')
    columns = np.asarray(active_columns)
    if columns.ndim != 1:
        raise ValueError('active_columns must be a one-dimensional index list or boolean mask')
    if columns.dtype == bool:
        if len(columns) != matrix.shape[0]:
            raise ValueError('active column mask must cover the complete normal matrix')
        columns = np.flatnonzero(columns)
    elif columns.size == 0:
        columns = np.empty(0, np.int64)
    elif not np.issubdtype(columns.dtype, np.integer):
        raise ValueError('active column indices must be integers')
    if (np.any(columns < 0) or np.any(columns >= matrix.shape[0])
            or len(np.unique(columns)) != len(columns)):
        raise ValueError('active column indices must be distinct and within the normal matrix')
    columns = columns.astype(np.int64, copy=True)
    scale = max(float(np.abs(matrix.data).max()) if matrix.nnz else 0., 1.)
    difference = matrix - matrix.T
    symmetry_error = float(np.abs(difference.data).max()) if difference.nnz else 0.
    if symmetry_error > 1e-12 * scale:
        raise ValueError('normal matrix must be symmetric to numerical precision')
    selected = matrix[columns][:, columns].tocsr()
    # Only remove roundoff-level antisymmetry, not small eigenvalues or columns.
    if symmetry_error:
        selected = ((selected + selected.T) * .5).tocsr()
    return selected, matrix.shape[0], symmetry_error


def _pair(matrix, value, vector):
    vector = np.asarray(vector, np.float64).reshape(-1)
    value = float(value)
    length = float(np.linalg.norm(vector))
    if (not math.isfinite(value) or vector.shape != (matrix.shape[0],)
            or not np.isfinite(vector).all() or not math.isfinite(length) or length == 0):
        raise ValueError('eigensolver returned a nonfinite or invalid eigenpair')
    vector = vector / length
    residual = float(np.linalg.norm(matrix @ vector - value * vector))
    if not math.isfinite(residual):
        raise ValueError('eigenpair residual is not finite')
    return value, residual


def assess_normal(normal, active_columns, *, dense_limit=256, maxiter=300,
                  tolerance=1e-8, rank_ratio_threshold=1e-10,
                  conditioning_ratio_threshold=1e-6):
    """Return JSON-safe global rank/conditioning evidence, never an art guarantee.

    Small active systems use dense symmetric eigenvectors/eigenvalues. Larger
    systems request largest/smallest algebraic eigenpairs with deterministic
    starts and a bounded ARPACK iteration count. The minimum solve translates
    the spectrum strictly above zero, then subtracts that exact translation;
    this avoids losing an exact nullspace in ARPACK's initial Krylov range.
    No damping is added to the assessed model. Nonconvergence, unreliable
    residuals, or a threshold crossed by the residual uncertainty interval are
    explicitly inconclusive. ``full_rank`` means numerically resolved and above
    the declared conditioning threshold for this supplied model only.

    Ratios refer to H, so the corresponding singular-value ratio of A is their
    square root. Inactive variables are not assessed and must remain separately
    unsupported. Zero columns inside active_columns are retained. No fitting
    residual, image, mask, or heldout measurement enters this diagnostic.
    """
    for name, value in (('dense_limit', dense_limit), ('maxiter', maxiter)):
        if (not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_))
                or value < 1):
            raise ValueError(f'{name} must be a positive integer')
    if (not math.isfinite(tolerance) or not 0 < tolerance < 1
            or not math.isfinite(rank_ratio_threshold)
            or not math.isfinite(conditioning_ratio_threshold)
            or not 0 < rank_ratio_threshold < conditioning_ratio_threshold < 1):
        raise ValueError('finite ordered numerical thresholds in (0,1) are required')
    matrix, full_size, symmetry_error = _normal_and_columns(normal, active_columns)
    size = matrix.shape[0]
    report = dict(
        status='inconclusive', reason=None, method='dense_eigh' if size <= dense_limit else 'sparse_eigsh_SA_LA',
        full_size=int(full_size), active_size=int(size), inactive_size=int(full_size - size),
        nonzeros=int(matrix.nnz), minimum_eigenvalue=None, maximum_eigenvalue=None,
        eigenvalue_ratio=None, design_singular_value_ratio=None, numerical_rank=None,
        minimum_residual=None, maximum_residual=None, minimum_relative_residual=None,
        maximum_relative_residual=None, minimum_eigenvalue_interval=None,
        maximum_eigenvalue_interval=None, converged=False, residuals_accepted=False,
        symmetry_error=symmetry_error, roundoff_symmetrized=bool(symmetry_error),
        minimum_solver_shift=0.,
        solver_tolerance=float(tolerance), maximum_iterations=int(maxiter),
        rank_ratio_threshold=float(rank_ratio_threshold),
        conditioning_ratio_threshold=float(conditioning_ratio_threshold),
        supplied_model_only=True,
        limitations=[
            'Numerical diagnostics of the supplied undamped forward model, not formal rank proof.',
            'Normal-matrix conditioning squares forward-design conditioning.',
            'Inactive variables and source/model correctness require separate support and holdout checks.',
            'No mask, pixel, column, or equation is removed based on this diagnostic.'])
    if size == 0:
        report['reason'] = 'no active variables supplied'
        return report
    row_norm = float(np.asarray(np.abs(matrix).sum(axis=1)).max())
    if not math.isfinite(row_norm):
        report['reason'] = 'normal-matrix row norm exceeds finite numerical range'
        return report
    if row_norm == 0:
        report.update(status='rank_deficient', reason='active normal matrix is zero',
                      minimum_eigenvalue=0., maximum_eigenvalue=0., numerical_rank=0,
                      eigenvalue_ratio=0., design_singular_value_ratio=0.,
                      minimum_residual=0., maximum_residual=0.,
                      minimum_relative_residual=0., maximum_relative_residual=0.,
                      minimum_eigenvalue_interval=[0., 0.], maximum_eigenvalue_interval=[0., 0.],
                      converged=True, residuals_accepted=True)
        return report
    eigenvalues = None
    try:
        if size <= dense_limit:
            eigenvalues, eigenvectors = np.linalg.eigh(matrix.toarray())
            minimum = _pair(matrix, eigenvalues[0], eigenvectors[:, 0])
            maximum = _pair(matrix, eigenvalues[-1], eigenvectors[:, -1])
        else:
            initial = np.random.default_rng(0).normal(size=size)
            initial /= np.linalg.norm(initial)
            options = dict(k=1, tol=float(tolerance), maxiter=int(maxiter),
                           ncv=min(size, 20))
            values, vectors = eigsh(matrix, which='LA', v0=initial.copy(), **options)
            maximum = _pair(matrix, values[0], vectors[:, 0])
            report['maximum_eigenvalue'], report['maximum_residual'] = maximum
            shift = 2 * row_norm
            if not math.isfinite(shift):
                raise ValueError('spectral translation exceeds finite numerical range')
            report['minimum_solver_shift'] = shift
            shifted = matrix + sparse.eye(size, format='csr') * shift
            values, vectors = eigsh(shifted, which='SA', v0=initial.copy(), **options)
            minimum = _pair(matrix, values[0] - shift, vectors[:, 0])
    except (ArpackNoConvergence, np.linalg.LinAlgError, RuntimeError, ValueError) as error:
        report['reason'] = f'eigen solve failed: {type(error).__name__}: {error}'
        return report
    smallest, small_residual = minimum
    largest, large_residual = maximum
    report.update(minimum_eigenvalue=smallest, maximum_eigenvalue=largest,
                  minimum_residual=small_residual, maximum_residual=large_residual,
                  minimum_eigenvalue_interval=[smallest - small_residual, smallest + small_residual],
                  maximum_eigenvalue_interval=[largest - large_residual, largest + large_residual],
                  converged=True)
    residual_scale = max(row_norm, abs(smallest), abs(largest), np.finfo(np.float64).tiny)
    relative_small, relative_large = small_residual / residual_scale, large_residual / residual_scale
    report.update(minimum_relative_residual=relative_small, maximum_relative_residual=relative_large)
    if max(relative_small, relative_large) > max(tolerance * 10, 1e-12):
        report['reason'] = 'eigenpair residual exceeds the declared numerical tolerance'
        return report
    report['residuals_accepted'] = True
    if largest < -large_residual or smallest + small_residual < -rank_ratio_threshold * residual_scale:
        report.update(status='invalid_psd', reason='normal matrix has a resolved negative eigenvalue')
        return report
    if largest == 0 and small_residual == 0 and large_residual == 0:
        report.update(status='rank_deficient', reason='active normal matrix is zero',
                      numerical_rank=0, eigenvalue_ratio=0., design_singular_value_ratio=0.)
        return report
    if largest <= large_residual:
        report['reason'] = 'largest positive eigenvalue is not numerically resolved'
        return report
    ratio = max(smallest, 0.) / largest
    report.update(eigenvalue_ratio=float(ratio), design_singular_value_ratio=math.sqrt(ratio))
    if eigenvalues is not None:
        report['numerical_rank'] = int(np.count_nonzero(eigenvalues > rank_ratio_threshold * largest))
    lower_max, upper_max = largest - large_residual, largest + large_residual
    lower_min, upper_min = smallest - small_residual, smallest + small_residual
    if upper_min <= rank_ratio_threshold * lower_max:
        report.update(status='rank_deficient', reason='smallest eigenvalue is below the numerical rank threshold')
    elif lower_min <= rank_ratio_threshold * upper_max:
        report['reason'] = 'smallest eigenvalue uncertainty crosses the numerical rank threshold'
    elif upper_min <= conditioning_ratio_threshold * lower_max:
        report.update(status='ill_conditioned', reason='resolved rank but conditioning is below the declared threshold')
    elif lower_min <= conditioning_ratio_threshold * upper_max:
        report['reason'] = 'smallest eigenvalue uncertainty crosses the conditioning threshold'
    else:
        report.update(status='full_rank', reason='active system is numerically resolved above both thresholds')
    return report
