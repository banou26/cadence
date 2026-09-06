"""Experimental noise-scatter ridge for the training color-line alpha prior.

This adds a perturbation-robustness assumption, not observations or a debiased
matte. Only guide coordinates change; the physical RGB data fit stays intact.
"""
from copy import deepcopy
from dataclasses import replace

import numpy as np

from .color_line_integer_drawing import ColorLineIntegerConfig, fit_color_line_integer_drawing
from .local_noise_scatter import LocalNoiseScatter
from .noise_calibration import NoiseCalibration


def _ridge_guide_transform(scatter, epsilon):
    """Represent R=epsilon*I+S through scalar-epsilon color coordinates.

    With G=sqrt(epsilon)*R^(-1/2), cf_laplacian(I@G, epsilon)
    equals H-HI(I.T H I+R)^(-1)I.T H for every complete window.
    """
    scatter = np.asarray(scatter)
    if (scatter.shape != (3, 3) or not np.issubdtype(scatter.dtype, np.number)
            or np.iscomplexobj(scatter) or not np.isfinite(scatter).all()
            or not np.allclose(scatter, scatter.T, rtol=0, atol=1e-14)):
        raise ValueError('noise scatter must be a finite symmetric real 3x3 matrix')
    if (not isinstance(epsilon, (int, float, np.integer, np.floating))
            or isinstance(epsilon, (bool, np.bool_)) or not np.isfinite(epsilon) or epsilon <= 0):
        raise ValueError('epsilon must be finite and positive')
    symmetric = (scatter.astype(np.float64) + scatter.T) * .5
    values, vectors = np.linalg.eigh(symmetric)
    if values.min() < -1e-14:
        raise ValueError('noise scatter must be positive semidefinite')
    if not np.any(scatter):
        return None, epsilon * np.eye(3)
    # Only roundoff-negative eigenvalues from a validated PSD estimate are zeroed.
    values = np.maximum(values, 0.)
    ridge = (vectors * (epsilon + values)) @ vectors.T
    transform = (vectors * np.sqrt(epsilon / (epsilon + values))) @ vectors.T
    return transform, ridge


def fit_noise_ridge_integer_drawing(observations, shape, *, noise_calibration,
                                    noise_scatter, config=None, color_line_config=None,
                                    outside_known=False):
    """Fit the bounded color-line prototype with measured local noise scatter.

    Calibration and scatter must come from the same complete training stream.
    The caller binds pixel hashes; source-ID equality alone is not pixel identity.
    Local scatter is in normalized BGR units and already accounts for spatial
    centering, so no independent-pixel or independent-frame factor is applied.
    The scatter multiplier is fixed at one. This is not GLS and does not remove
    or restore source grain. Data-only support/rank never increase.
    """
    settings = (ColorLineIntegerConfig(optimizer='newton') if color_line_config is None
                else color_line_config)
    if not isinstance(settings, ColorLineIntegerConfig):
        raise ValueError('color_line_config must be ColorLineIntegerConfig')
    if (not isinstance(noise_calibration, NoiseCalibration) or not noise_calibration.reliable
            or not np.isfinite(noise_calibration.pooled_sigma) or noise_calibration.pooled_sigma < 0):
        raise ValueError('reliable finite training noise calibration is required')
    if not isinstance(noise_scatter, LocalNoiseScatter) or noise_scatter.radius != settings.radius:
        raise ValueError('local noise scatter with matching window radius is required')
    source_ids = tuple(noise_calibration.diagnostics.get('source_ids', ()))
    if not source_ids or tuple(noise_scatter.source_ids) != source_ids:
        raise ValueError('scatter and calibration must use the same training source IDs')
    transform, ridge = _ridge_guide_transform(noise_scatter.scatter, settings.epsilon)

    def checked():
        count = 0
        for observation in observations:
            if count >= len(source_ids) or getattr(observation, 'source_id', None) != source_ids[count]:
                raise ValueError('fitter observations must exactly replay calibrated training source IDs')
            count += 1
            yield observation
        if count != len(source_ids):
            raise ValueError('fitter observations are missing calibrated training sources')

    result = fit_color_line_integer_drawing(checked(), shape,
        noise_sigma=noise_calibration.pooled_sigma, config=config, color_line_config=settings,
        outside_known=outside_known, guide_transform=transform)
    report = deepcopy(result.report)
    report['color_line_prior']['covariance_role'] = (
        'pooled scale sets lambda; measured local BGR scatter changes guide ridge; '
        'physical BGR data LS remains unchanged and unweighted')
    limitations = [
        'Measured scatter is conditional on the background-null tile assumption; authored texture can contaminate it.',
        'Adding noise scatter is an extra robustness prior, not unbiased noise subtraction or new alpha evidence.',
        'Grayscale or nearly background-colored art can remain ambiguous or be damaged by this prior.',
        'No source grain is removed or restored, and no data support or rank is promoted.',
    ]
    report['noise_ridge_prior'] = dict(
        explicit_prior=True, type='local centered noise-scatter ridge in color-line regression',
        noise_calibration=noise_calibration.summary(), local_noise_scatter=noise_scatter.summary(),
        ridge_rule='R = epsilon * I3 + measured centered-window scatter', scatter_multiplier=1.,
        ridge_matrix_normalized_bgr=ridge.tolist(), base_epsilon=settings.epsilon,
        analysis_guide_rule='I @ (sqrt(epsilon) * inverse_sqrt(R)); no clipping',
        analysis_guide_transform=None if transform is None else transform.tolist(),
        source_pixels_unchanged=True, data_metric='original unweighted physical BGR least squares',
        strength_rule_unchanged=True, window_eligibility_unchanged=True,
        data_support_unchanged=True, data_rank_unchanged=True,
        source_ids=list(source_ids), pixel_identity_binding='caller must bind training pixel hashes',
        noise_subtraction=False, independent_sample_multiplier=False, limitations=limitations)
    report['limitations'] += limitations
    return replace(result, report=report)
