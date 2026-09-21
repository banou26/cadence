"""Fixed-stencil source-null Gaussian controls; no native candidate or bounds.

Means/covariances are supplied or fitted from caller-separated training patches.
Conditional scores are empirical diagnostics, not independent-sample confidence.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve


RADII = (1, 4, 16)
OFFSETS = np.array([(0, 0)]+[(dx, dy) for radius in RADII
    for dx, dy in ((-radius, 0), (radius, 0), (0, -radius), (0, radius))], np.int64)


def _real(value, name):
    value = np.asarray(value)
    if value.dtype.kind not in 'fiu':
        raise ValueError(name+' must be finite real data')
    value = np.array(value, np.float64, copy=True)
    if not np.isfinite(value).all():
        raise ValueError(name+' must be finite float64 data')
    return value


def _indices(value, size, name):
    value = np.asarray(value)
    if (value.dtype.kind not in 'iu' or value.ndim != 1 or (value < 0).any()
            or (value >= size).any() or len(np.unique(value)) != len(value)):
        raise ValueError(name+' must be distinct in-range integer indices')
    return value.astype(np.int64)


def radius_nodes(radius):
    if type(radius) is not int or radius not in RADII:
        raise ValueError('one of the three fixed radii required')
    start = 1+4*RADII.index(radius)
    return np.r_[0, np.arange(start, start+4)].astype(np.int64)


def validate_patch_split(training, validation):
    """Require disjoint full footprints, not just disjoint patch centers."""
    for values in (training, validation):
        if (values.dtype != np.int64 or values.ndim != 3 or values.shape[1:] != (13, 2)
                or np.any(values < 0) or not np.array_equal(values-values[:, :1], np.broadcast_to(OFFSETS, values.shape))):
            raise ValueError('nonnegative int64 patches with the fixed13-site stencil required')
        if len(np.unique(values[:, 0], axis=0)) != len(values):
            raise ValueError('duplicate patch center')
    left = set(map(tuple, training.reshape(-1, 2)))
    if any(tuple(xy) in left for xy in validation.reshape(-1, 2)):
        raise ValueError('training and validation share a complete-footprint site')


def wrong_location_permutation(patches):
    """A single fixed wrong-location donor permutation, never a searched control."""
    patches = np.asarray(patches)
    if patches.dtype != np.int64 or patches.ndim != 3 or patches.shape[1:] != (13, 2) or len(patches) < 2:
        raise ValueError('multiple fixed int64 validation patches required')
    permutation = np.roll(np.arange(len(patches), dtype=np.int64), len(patches)//2)
    donors = patches[permutation, 1:]
    collision = np.any(np.all(donors == patches[:, :1], axis=-1), axis=-1)
    return None if collision.any() else permutation


def fit_patch_covariance(training, *, temporal_weight=.95, ridge_sigma=.25):
    values = _real(training, 'training patches')
    if (values.ndim != 4 or values.shape[1] != 5 or values.shape[-1] != 3
            or len(values) < 2 or values.shape[2] < 2 or values.shape[2] > 64
            or temporal_weight != .95 or ridge_sigma != .25):
        raise ValueError('bounded K,5,T,3 patches and the fixed covariance policy required')
    flat = values.reshape(len(values), -1)
    mean = flat.mean(0)
    centered = flat-mean
    covariance = centered.T@centered/len(flat)
    covariance = (covariance+covariance.T)/2
    within_time = np.zeros_like(covariance)
    count = values.shape[2]
    for time in range(count):
        indices = np.array([(site*count+time)*3+channel for site in range(5) for channel in range(3)])
        within_time[np.ix_(indices, indices)] = covariance[np.ix_(indices, indices)]
    sigma = .95*covariance+.05*within_time+.25**2*np.eye(len(mean))
    if not np.isfinite(sigma).all():
        raise ValueError('training moments exceeded finite arithmetic')
    return dict(mean=mean, empirical_covariance=covariance, within_time_covariance=within_time, covariance=sigma)


class PatchGaussian:
    """One coherent bounded Gaussian and cached center conditional distributions.

Use precision principal blocks to condition the complement cheaply. Hidden
neighbor Q values belong to the unobserved set and are marginalized by taking
the requested center principal covariance, not replaced by observed zeros.
"""

    def __init__(self, mean, covariance, *, sites, times):
        mean, covariance = _real(mean, 'mean'), _real(covariance, 'covariance')
        if (type(sites) is not int or sites not in (1, 5) or type(times) is not int
                or not 2 <= times <= 64 or mean.shape != (3*sites*times,)
                or covariance.shape != (len(mean), len(mean)) or not np.array_equal(covariance, covariance.T)):
            raise ValueError('site/time/channel dimensions and exactly symmetric covariance required')
        try:
            factor = cho_factor(covariance, lower=True, check_finite=False)
        except np.linalg.LinAlgError as error:
            raise ValueError('positive definite covariance required') from error
        precision = cho_solve(factor, np.eye(len(mean)), check_finite=False)
        precision = (precision+precision.T)/2
        if not np.isfinite(precision).all():
            raise ValueError('precision exceeded finite arithmetic')
        self.mean, self.covariance, self.precision = mean, covariance, precision
        self.sites, self.times, self.patterns = sites, times, {}

    def condition(self, held_times, *, donor_mode):
        held = np.sort(_indices(held_times, self.times, 'held times'))
        if not len(held) or donor_mode not in ('observed_neighbors', 'shared_occlusion', 'temporal'):
            raise ValueError('nonempty center holdout and declared donor availability required')
        if (self.sites == 1) != (donor_mode == 'temporal'):
            raise ValueError('temporal mode requires exactly one site')
        key = tuple(held), donor_mode
        if key not in self.patterns:
            query = (3*held[:, None]+np.arange(3)).ravel()
            missing = query if donor_mode != 'shared_occlusion' else np.concatenate([
                query+3*self.times*site for site in range(self.sites)])
            observed = np.setdiff1d(np.arange(len(self.mean)), missing)
            positions = np.searchsorted(missing, query)
            if not len(observed):
                covariance = self.covariance[np.ix_(query, query)]
                gain = np.empty((len(query), 0))
            else:
                precision = self.precision[np.ix_(missing, missing)]
                inverse = cho_solve(cho_factor(precision, lower=True, check_finite=False),
                    np.eye(len(missing)), check_finite=False)
                covariance = inverse[np.ix_(positions, positions)]
                gain = -inverse[positions]@self.precision[np.ix_(missing, observed)]
            covariance = (covariance+covariance.T)/2
            factor = cho_factor(covariance, lower=True, check_finite=False)
            precision = cho_solve(factor, np.eye(len(query)), check_finite=False)
            precision = (precision+precision.T)/2
            logdet = 2*np.log(np.diag(factor[0])).sum()
            if not all(np.isfinite(value).all() for value in (covariance, gain, precision, np.asarray(logdet))):
                raise ValueError('conditional arithmetic exceeded finite range')
            self.patterns[key] = dict(query=query, observed=observed, missing=missing,
                mean=self.mean[query], observed_mean=self.mean[observed], gain=gain,
                covariance=covariance, precision=precision, logdet=float(logdet))
        return self.patterns[key]

    def score(self, validation, held_times, *, donor_mode):
        values = _real(validation, 'validation patches')
        if values.ndim != 4 or values.shape[1:] != (self.sites, self.times, 3) or not len(values):
            raise ValueError('nonempty K,sites,times,3 validation data required')
        pattern = self.condition(held_times, donor_mode=donor_mode)
        flat = values.reshape(len(values), -1)
        query, observed = pattern['query'], pattern['observed']
        prediction = pattern['mean']+(flat[:, observed]-pattern['observed_mean'])@pattern['gain'].T
        residual = flat[:, query]-prediction
        energy = np.einsum('ki,ki->k', residual@pattern['precision'], residual)
        result = dict(mse=np.mean(residual**2, axis=1),
            mean_only_mse=np.mean((flat[:, query]-self.mean[query])**2, axis=1),
            nll=.5*(len(query)*np.log(2*np.pi)+pattern['logdet']+energy)/len(query),
            mahalanobis_per_scalar=energy/len(query))
        if not all(np.isfinite(value).all() for value in result.values()) or (energy < 0).any():
            raise ValueError('conditional scores exceeded finite nonnegative arithmetic')
        return result
