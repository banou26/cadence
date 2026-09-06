"""Source-cost diagnostics, not an opacity estimator or noise remover.

Control residuals must come from independently identified background-null paths
with the same chronological sampling as the tested texel. Their full temporal
and BGR dependence is retained. The empirical envelope is not a confidence bound
and the number of paths or views is never an independent-sample claim.
"""
from dataclasses import dataclass

import numpy as np


def _source_ids(values):
    result = tuple(values)
    if (len(result) < 2 or any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) for x in result)
            or any(b <= a for a, b in zip(result, result[1:]))):
        raise ValueError('at least two chronological integer source IDs required')
    return tuple(map(int, result))


@dataclass(frozen=True)
class NoiseTrajectoryControls:
    residuals: np.ndarray
    source_ids: tuple
    provenance: str

    def __post_init__(self):
        ids = _source_ids(self.source_ids)
        values = np.asarray(self.residuals, dtype=np.float64)
        if (values.ndim != 3 or values.shape[0] < 2 or values.shape[1:] != (len(ids), 3)
                or not np.isfinite(values).all()):
            raise ValueError('at least two complete finite path x source x BGR residual arrays required')
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise ValueError('explicit source-only control provenance required')
        frozen = np.frombuffer(values.tobytes(), dtype=np.float64).reshape(values.shape)
        object.__setattr__(self, 'source_ids', ids)
        object.__setattr__(self, 'residuals', frozen)

    def summary(self):
        return dict(source_ids=list(self.source_ids), paths=len(self.residuals),
            provenance=self.provenance, units='0..255 BGR code residuals',
            temporal_dependence='complete source trajectories retained without time shuffling',
            independent_observation_count=None, zero_residual_mean_assumed=False,
            complete_matching_visibility_required=True,
            foreground_contamination_rejected_automatically=False)


def _distribution(values):
    return dict(mean=float(np.mean(values)), minimum=float(np.min(values)),
                median=float(np.median(values)), maximum=float(np.max(values)))


def diagnose_endpoint_noise(images, backgrounds, controls, *, source_ids, precision):
    """Compare measured endpoint gains with complete-path nuisance controls.

Opaque color is the profiled temporal mean, which is a physically valid RGB
color for code-range inputs. The continuous alpha profile below relaxes color
box constraints and supplies a diagnostic upper bound on possible overfitting,
not a replacement for the exact constrained v10 fit.

For transparent I=B+e, the exact advantage C_transparent-C_opaque equals
n*||mean(e)||_W^2 - V_B - 2*sum((B-mean(B))^T W e). A shared temporal nuisance
therefore buys O(n), not O(1), apparent fitted-mean improvement. Counterfactual
controls retain nonzero means and cross-channel/temporal correlation directly.
"""
    if not isinstance(controls, NoiseTrajectoryControls):
        raise ValueError('complete noise trajectory controls required')
    ids = _source_ids(source_ids)
    if ids != controls.source_ids:
        raise ValueError('controls must match exact chronological source IDs')
    image, background = np.asarray(images, float), np.asarray(backgrounds, float)
    if (image.shape != (len(ids), 3) or background.shape != image.shape
            or not np.isfinite(image).all() or not np.isfinite(background).all()
            or (image < 0).any() or (image > 255).any()
            or (background < 0).any() or (background > 255).any()):
        raise ValueError('complete source x BGR finite code-range images/backgrounds required')
    w = np.asarray(precision, float)
    if (w.shape != (3, 3) or not np.isfinite(w).all()
            or not np.allclose(w, w.T, rtol=0, atol=1e-12)
            or np.linalg.eigvalsh(w).min() <= 0):
        raise ValueError('finite symmetric positive definite BGR precision required')
    w = (w+w.T)/2
    n = len(ids)
    centered_b = background-background.mean(axis=0)
    d = image-background
    centered_i = image-image.mean(axis=0)
    vb = float(np.einsum('ti,ij,tj->', centered_b, w, centered_b))
    c0 = float(np.einsum('ti,ij,tj->', d, w, d))
    c1 = float(np.einsum('ti,ij,tj->', centered_i, w, centered_i))
    residuals = controls.residuals
    mean = residuals.mean(axis=1)
    mean_gain = n*np.einsum('ki,ij,kj->k', mean, w, mean)
    projection = np.einsum('ti,ij,ktj->k', centered_b, w, residuals)
    transparent_gains = mean_gain-vb-2*projection
    observed_projection = float(np.einsum('ti,ij,tj->', centered_b, w, centered_i))
    if vb > 0:
        drop = np.clip(observed_projection/vb, 0, 1)
        null_drop = np.clip(projection/vb, 0, 1)
        alpha = dict(background_excitation=vb,
            relaxed_alpha=float(np.clip(1-observed_projection/vb, 0, 1)),
            observed_relaxed_opaque_improvement=float(2*drop*observed_projection-drop*drop*vb),
            opaque_null_alpha_drop=_distribution(null_drop),
            opaque_null_relaxed_improvement=_distribution(2*null_drop*projection-null_drop*null_drop*vb),
            scope='color-unconstrained profile bound; actual constrained fit may improve less')
    else:
        alpha = dict(background_excitation=0., relaxed_alpha=None,
            scope='no temporal background excitation; foreground color/alpha scale is not identifiable')
    advantage = c0-c1
    return dict(source_ids=list(ids), controls=controls.summary(), precision=w.tolist(),
        transparent_sse=c0, opaque_sse=c1, opaque_color=image.mean(axis=0).tolist(),
        opaque_advantage=advantage, background_excitation=vb,
        observed_mean_residual_gain=float(n*d.mean(axis=0)@w@d.mean(axis=0)),
        transparent_null_opaque_advantage=_distribution(transparent_gains),
        fitted_mean_nuisance_gain=_distribution(mean_gain),
        nuisance_projection=_distribution(projection), alpha_profile=alpha,
        source_advantage_above_empirical_null_max=bool(advantage > max(0., transparent_gains.max())),
        counterfactual_clipping_occurrences=int(np.count_nonzero(
            (background[None]+residuals < 0) | (background[None]+residuals > 255))),
        opacity_decision=None, calibrated_probability_bound=False,
        limitation='Control transportability, background-null validity and clipping require separate checks; no alpha truth enters this diagnostic.')
