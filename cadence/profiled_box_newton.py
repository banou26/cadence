"""Projected Newton-CG for a convex differentiable box-constrained objective.

The caller supplies the objective/gradient and its current generalized Hessian.
No ridge, regularization term or data scaling is added. Diagonal preconditioning
affects only the linear solve and descent fallback, never the fitted objective.
"""
from dataclasses import asdict, dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import OptimizeResult
from scipy.sparse.linalg import LinearOperator, cg


@dataclass(frozen=True)
class BoxNewtonConfig:
    """Iteration and stopping controls in the original objective coordinates."""

    maximum_iterations: int = 500
    gradient_tolerance: float = 1e-7
    cg_maximum_iterations: int = 1000
    maximum_backtracks: int = 40
    armijo: float = 1e-4
    backtrack_factor: float = .5

    def __post_init__(self):
        for name in ('maximum_iterations', 'cg_maximum_iterations', 'maximum_backtracks'):
            value = getattr(self, name)
            minimum = 0 if name == 'maximum_iterations' else 1
            if (not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_))
                    or value < minimum):
                raise ValueError('valid integer Newton, CG and line-search iteration limits required')
            object.__setattr__(self, name, int(value))
        for name in ('gradient_tolerance', 'armijo', 'backtrack_factor'):
            value = getattr(self, name)
            if (not isinstance(value, (int, float, np.integer, np.floating))
                    or isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value <= 0
                    or (name != 'gradient_tolerance' and value >= 1)):
                raise ValueError('positive tolerance and Armijo/backtrack parameters in (0,1) required')
            object.__setattr__(self, name, float(value))


def minimize_profiled_box(objective, hessian, initial, *, lower=0., upper=1., config=None):
    """Minimize a supplied convex objective without changing its mathematical fit.

    ``objective(x)`` returns a finite scalar and matching gradient; ``hessian(x)``
    returns a symmetric positive-semidefinite dense or sparse matrix, exact
    within the current piecewise-quadratic region. PSD is the caller's model
    contract, not inferred from a successful CG solve. Initial values must be
    feasible. Bounds may be scalars or vectors; equal bounds fix coordinates.

    Bound-active coordinates with outward gradients are held fixed for Newton
    CG. Each trial is projected onto the box and checked using its actual
    projected displacement in Armijo's inequality. A diagonal-scaled projected
    gradient direction is the fallback. No Hessian damping is used. The sole
    convergence certificate is max(abs(x-clip(x-gradient, lower, upper))) in
    original coordinates. Returned diagnostics include all accepted steps,
    linear-solve limits and the floating-point Armijo allowance.
    """
    config = BoxNewtonConfig() if config is None else config
    if not isinstance(config, BoxNewtonConfig) or not callable(objective) or not callable(hessian):
        raise ValueError('objective/Hessian callables and valid BoxNewtonConfig required')
    x = np.array(initial, np.float64, copy=True)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError('initial point must be a nonempty finite vector')
    try:
        low = np.broadcast_to(np.asarray(lower, np.float64), x.shape).copy()
        high = np.broadcast_to(np.asarray(upper, np.float64), x.shape).copy()
    except ValueError as error:
        raise ValueError('bounds must broadcast to the initial vector') from error
    if (not np.isfinite(low).all() or not np.isfinite(high).all() or np.any(low > high)
            or np.any(x < low) or np.any(x > high)):
        raise ValueError('finite ordered bounds and an initially feasible point required')
    fixed = low == high
    evaluations, hessian_evaluations = 0, 0

    def evaluate(value):
        nonlocal evaluations
        f, gradient = objective(value)
        gradient = np.asarray(gradient, np.float64)
        if np.ndim(f) != 0 or not np.isfinite(f) or gradient.shape != x.shape or not np.isfinite(gradient).all():
            raise ValueError('objective must return a finite scalar and finite matching gradient')
        evaluations += 1
        return float(f), gradient

    def projected_gradient(point, gradient):
        return point - np.clip(point - gradient, low, high)

    def search(point, value, gradient, direction):
        step = 1.
        for backtracks in range(config.maximum_backtracks):
            trial = np.clip(point + step * direction, low, high)
            displacement = trial - point
            slope = float(gradient @ displacement)
            if np.any(displacement) and slope < 0:
                trial_value, trial_gradient = evaluate(trial)
                allowance = 8 * np.finfo(np.float64).eps * max(1., abs(value), abs(trial_value))
                if trial_value <= value + config.armijo * slope + allowance:
                    return trial, trial_value, trial_gradient, step, backtracks, allowance
            step *= config.backtrack_factor
        return None

    value, gradient = evaluate(x)
    projected = projected_gradient(x, gradient)
    history = [dict(iteration=0, objective=value, projected_gradient_max=float(np.abs(projected).max()))]
    total_cg, cg_limits, cg_failures, fallback_steps = 0, 0, 0, 0
    maximum_increase = 0.
    status, message = 1, 'maximum Newton iterations reached before projected-gradient convergence'
    iterations = 0
    for iteration in range(config.maximum_iterations):
        stationarity = float(np.abs(projected).max())
        if stationarity <= config.gradient_tolerance:
            status, message = 0, 'original-coordinate projected-gradient tolerance satisfied'
            break
        matrix = sparse.csr_matrix(hessian(x), dtype=np.float64)
        hessian_evaluations += 1
        if matrix.shape != (x.size, x.size) or not np.isfinite(matrix.data).all():
            raise ValueError('Hessian must be a finite square matrix matching the parameter vector')
        asymmetry = matrix - matrix.T
        scale = float(np.abs(matrix.data).max()) if matrix.nnz else 0.
        if asymmetry.nnz and np.abs(asymmetry.data).max() > 1e-10 * max(1., scale):
            raise ValueError('Hessian must be symmetric')
        diagonal = matrix.diagonal()
        safe_diagonal = np.where(diagonal > 0, diagonal, 1.)
        active = fixed | ((x == low) & (gradient >= 0)) | ((x == high) & (gradient <= 0))
        free = ~active
        direction = np.zeros_like(x)
        cg_steps, info = 0, 0
        relative_tolerance = min(.5, max(1e-6, float(np.sqrt(stationarity))))
        if free.any():
            reduced = matrix[free][:, free]
            inverse_diagonal = 1 / safe_diagonal[free]
            preconditioner = LinearOperator(reduced.shape, matvec=lambda vector: inverse_diagonal * vector,
                                             dtype=np.float64)

            def counted(_):
                nonlocal cg_steps
                cg_steps += 1

            with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
                step, info = cg(reduced, -gradient[free], M=preconditioner,
                                rtol=relative_tolerance, atol=0.,
                                maxiter=config.cg_maximum_iterations, callback=counted)
            direction[free] = step
        total_cg += cg_steps
        cg_limits += int(info > 0)
        cg_failures += int(info < 0)
        fallback = (not np.isfinite(direction).all() or float(gradient @ direction) >= 0
                    or float(direction @ (matrix @ direction)) < 0)
        accepted = None if fallback else search(x, value, gradient, direction)
        if accepted is None:
            fallback = True
            direction = -gradient / safe_diagonal
            direction[fixed] = 0
            if not np.isfinite(direction).all():
                direction = -gradient
            accepted = search(x, value, gradient, direction)
        if accepted is None:
            status, message = 2, 'projected Armijo search failed for Newton and descent fallback'
            break
        candidate, candidate_value, candidate_gradient, step_length, backtracks, allowance = accepted
        maximum_increase = max(maximum_increase, candidate_value - value)
        x, value, gradient = candidate, candidate_value, candidate_gradient
        projected = projected_gradient(x, gradient)
        iterations = iteration + 1
        fallback_steps += int(fallback)
        history.append(dict(iteration=iterations, objective=value,
                            projected_gradient_max=float(np.abs(projected).max()),
                            free_variables=int(free.sum()), cg_iterations=cg_steps, cg_info=int(info),
                            cg_relative_tolerance=relative_tolerance, fallback=bool(fallback),
                            step_length=step_length, backtracks=backtracks, armijo_roundoff_allowance=allowance))
    stationarity = float(np.abs(projected).max())
    if stationarity <= config.gradient_tolerance:
        status, message = 0, 'original-coordinate projected-gradient tolerance satisfied'
    diagnostics = dict(config=asdict(config), cg_iterations=total_cg, cg_iteration_limits=cg_limits,
                       cg_failures=cg_failures, fallback_steps=fallback_steps,
                       hessian_evaluations=hessian_evaluations, objective_evaluations=evaluations,
                       hessian_ridge=0., objective_regularization_added=0.,
                       diagonal_preconditioner='positive Hessian diagonal; nonpositive entries replaced by one only in preconditioner',
                       armijo_roundoff_rule='8*float64 epsilon*max(1,abs(current objective),abs(trial objective))',
                       maximum_objective_increase=maximum_increase, history=history,
                       stationarity_maximum=stationarity,
                       stationarity_rms=float(np.sqrt(np.mean(projected ** 2))))
    return OptimizeResult(x=x, fun=value, jac=gradient, success=status == 0, status=status,
                          message=message, nit=iterations, nfev=evaluations, njev=evaluations,
                          diagnostics=diagnostics)
