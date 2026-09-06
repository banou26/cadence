"""Explicit spatial color-line assumption for completing a coarse held cel.

This is a conventional closed-form matting Laplacian implemented with SciPy
sparse solvers. Its filled coverage is an assumption, not temporal evidence.
Only the alpha field is estimated; source RGB is never replaced or denoised.
"""
import cv2
import numpy as np
from scipy import sparse
from scipy.ndimage import binary_dilation
from scipy.sparse.linalg import LinearOperator, cg


def _window_centers(unknown):
    """Every valid 3x3 window touching an unknown, including diagonal contact."""
    height, width = unknown.shape
    yy, xx = np.nonzero(binary_dilation(unknown, structure=np.ones((3, 3), bool)))
    interior = (yy > 0) & (yy < height-1) & (xx > 0) & (xx < width-1)
    return yy[interior], xx[interior]


def complete_color_line_alpha(image, coarse_mask, measured_alpha, measured_known,
                               opaque_core, *, radius=32, regularization=1e-4,
                               maximum_iterations=300, tolerance=1e-5):
    """Return a dense alpha candidate and its separate assumed/measured support.

    Definite opaque interiors and measured coverage are hard constraints. A
    radius-limited search outside the coarse silhouette has a weak binary prior;
    the image's local RGB color lines determine its smooth transition. Neither
    dilation nor a residual map is returned as the final silhouette.
    """
    image = np.asarray(image)
    mask, known, core = map(np.asarray, (coarse_mask, measured_known, opaque_core))
    measured_alpha = np.asarray(measured_alpha)
    if (image.ndim != 3 or image.shape[2] != 3 or mask.shape != image.shape[:2] or
            known.shape != mask.shape or core.shape != mask.shape or
            measured_alpha.shape != mask.shape or any(x.dtype != bool for x in (mask, known, core)) or
            not np.isfinite(image).all() or image.min() < 0 or image.max() > 255 or
            not np.isfinite(measured_alpha[known]).all() or
            np.any(measured_alpha[known] < 0) or np.any(measured_alpha[known] > 1) or
            radius < 1 or regularization <= 0 or maximum_iterations < 1 or tolerance <= 0):
        raise ValueError('invalid color-line image, trimap, or solver settings')
    height, width = mask.shape
    distance = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    domain = mask | (distance <= radius)
    known = known | core
    alpha = np.zeros((height, width), np.float64)
    alpha[measured_known] = measured_alpha[measured_known]
    alpha[core] = 1
    unknown = domain & ~known
    if not core.any():
        raise ValueError('a coherent foreground core is required for assumed completion')
    yy, xx = _window_centers(unknown)
    indices = (yy[:, None] + np.asarray([-1,-1,-1,0,0,0,1,1,1])) * width
    indices += xx[:, None] + np.asarray([-1,0,1,-1,0,1,-1,0,1])
    indices = indices.astype(np.int32)
    colors = image.reshape(-1, 3)[indices].astype(np.float64) / 255
    colors -= colors.mean(axis=1, keepdims=True)
    covariance = np.einsum('nki,nkj->nij', colors, colors) / 9
    covariance += (1e-5 / 9) * np.eye(3)
    inverse = np.linalg.inv(covariance)
    local = np.eye(9)[None] - (1 + np.einsum('nki,nij,nlj->nkl', colors, inverse, colors)) / 9
    rows = np.broadcast_to(indices[:, :, None], local.shape).reshape(-1)
    columns = np.broadcast_to(indices[:, None, :], local.shape).reshape(-1)
    laplacian = sparse.coo_matrix((local.reshape(-1), (rows, columns)),
                                  shape=(height*width, height*width)).tocsr()
    del colors, covariance, inverse, local, rows, columns, indices
    ui = np.flatnonzero(unknown)
    lhs = laplacian[ui][:, ui] + sparse.eye(len(ui), format='csr') * regularization
    rhs = -(laplacian @ alpha.reshape(-1))[ui] + mask.reshape(-1)[ui] * regularization
    diagonal = np.maximum(lhs.diagonal(), 1e-8)
    preconditioner = LinearOperator(lhs.shape, matvec=lambda vector: vector / diagonal)
    iterations = 0

    def update(_):
        nonlocal iterations
        iterations += 1

    if len(ui):
        values, info = cg(lhs, rhs, x0=mask.reshape(-1)[ui].astype(np.float64),
                          M=preconditioner, rtol=tolerance, atol=0,
                          maxiter=maximum_iterations, callback=update)
        residual = float(np.linalg.norm(lhs @ values-rhs) / max(np.linalg.norm(rhs), 1e-12))
        alpha.reshape(-1)[ui] = values
    else:
        info, residual = 0, 0.
    unclipped = alpha.copy()
    alpha = np.clip(alpha, 0, 1).astype(np.float32)
    alpha[core] = 1
    assumed = unknown | (~domain & ~known)
    return dict(alpha=alpha, assumed=assumed, measured=measured_known.copy(),
        opaque_core=core.copy(), search_domain=domain,
        report=dict(method='closed-form local RGB color-line Laplacian with SciPy CG',
            source_rgb_modified=False, alpha_is_assumption=True,
            search_radius=radius, weak_binary_prior=regularization,
            unknown_solved_pixels=int(unknown.sum()), hard_core_pixels=int(core.sum()),
            measured_constraint_pixels=int(measured_known.sum()), cg_info=int(info),
            cg_iterations=iterations, relative_linear_residual=residual,
            maximum_iterations=maximum_iterations, requested_tolerance=tolerance,
            window_center_stencil='3x3 square dilation, including diagonals',
            clipped_solution_pixels=int(((unclipped < 0) | (unclipped > 1)).sum()),
            assumed_exterior_alpha_over_001=int(((~mask) & (alpha > .01) & assumed).sum()),
            assumed_exterior_alpha_over_05=int(((~mask) & (alpha > .5) & assumed).sum()),
            caveats=['Local foreground/background colors can violate the color-line model.',
                     'Outside search domain is assumed background, not measured background.',
                     'A converged linear solve is not an accuracy or artifact-free certificate.']))
