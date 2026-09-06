"""Experimental RGB-only ownership of supplied motion proposal families.

Dense correspondence evidence is not semantic segmentation. A fixed Potts prior
can fill locally ambiguous interiors, but its output is explicitly distinguished
from discriminating source seeds and from unresolved pixels. No motion is fitted.
"""
from dataclasses import asdict, dataclass

import cv2
import maxflow
import numpy as np
from scipy.ndimage import distance_transform_edt


@dataclass(frozen=True)
class OwnershipConfig:
    patch_radius: int = 2
    structure_sigma: float = 4.
    minimum_contrast: float = 1.
    seed_absolute_margin: float = .25
    seed_relative_margin: float = .1
    maximum_seed_residual: float = 2.
    maximum_raw_residual: float = 12.
    maximum_cue_residual: float = 4.
    geometry_family_tolerance: float = 1.
    prior_radius: int = 64
    potts_weight: float = .8
    unknown_cost: float = 2.
    expansion_cycles: int = 6

    def __post_init__(self):
        for key in ('patch_radius', 'prior_radius', 'expansion_cycles'):
            value = getattr(self, key)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError('positive integer patch/prior radii and cycle count required')
            object.__setattr__(self, key, int(value))
        for key in ('structure_sigma', 'minimum_contrast', 'seed_absolute_margin', 'seed_relative_margin',
                    'maximum_seed_residual', 'maximum_raw_residual', 'maximum_cue_residual',
                    'geometry_family_tolerance', 'potts_weight', 'unknown_cost'):
            value = getattr(self, key)
            if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value <= 0:
                raise ValueError('finite positive analysis/prior settings required')
            object.__setattr__(self, key, float(value))


def _image(value):
    value = np.asarray(value)
    if value.dtype != np.float32 or value.ndim != 3 or value.shape[2] != 3 or not np.isfinite(value).all():
        raise ValueError('finite original float32 BGR images required')
    if np.any((value < 0) | (value > 255)):
        raise ValueError('original BGR must be in0..255')
    return value


def candidate_families(candidates, shape, tolerance):
    """Complete-link groups under supplied native-canvas displacement tolerance."""
    h, w = shape
    points = np.array([[0, 0], [w-1, 0], [0, h-1], [w-1, h-1], [(w-1)/2, (h-1)/2]])
    matrices, mapped, groups = [], [], []
    for candidate in candidates:
        matrix = np.asarray(candidate['matrix'], np.float64)
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all() or not np.array_equal(matrix[2], [0, 0, 1])
                or abs(np.linalg.det(matrix[:2, :2])) < 1e-12):
            raise ValueError('finite nonsingular affine candidates required')
        matrices.append(matrix)
        mapped.append(points @ matrix[:2, :2].T+matrix[:2, 2])
    if not matrices:
        raise ValueError('at least one source-only motion candidate required')
    distances = np.max(np.linalg.norm(np.asarray(mapped)[:, None]-np.asarray(mapped)[None], axis=-1), axis=-1)
    for index in range(len(matrices)):
        compatible = [group for group in groups if np.all(distances[index, group] <= tolerance)]
        if compatible:
            compatible[0].append(index)
        else:
            groups.append([index])
    result = []
    for group in groups:
        member = group[int(np.argmin(distances[np.ix_(group, group)].sum(axis=1)))]
        result.append(dict(members=group, representative=member, matrix=matrices[member].tolist(),
                           maximum_member_disagreement=float(distances[np.ix_(group, group)].max())))
    return result


def _chroma(image):
    value = image.astype(np.float64)
    return (value-value.mean(axis=2, keepdims=True)).astype(np.float32)


def _box(value, radius):
    return cv2.boxFilter(value, -1, (2*radius+1, 2*radius+1), normalize=True, borderType=cv2.BORDER_CONSTANT)


def _contrast(value, radius):
    mean = _box(value, radius)
    variance = np.maximum(_box(value*value, radius)-mean*mean, 0)
    return np.sqrt(np.mean(variance, axis=2))


def dense_evidence(source, target, families, config):
    h, w = source.shape[:2]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    halo = int(np.ceil(4*config.structure_sigma))
    structure = lambda image: cv2.GaussianBlur(image, (2*halo+1, 2*halo+1), config.structure_sigma,
                                               borderType=cv2.BORDER_CONSTANT)
    source_cues = (source, _chroma(source), structure(source))
    target_cues = (target, _chroma(target), structure(target))
    contrasts = np.stack([_contrast(image, config.patch_radius) for image in source_cues])
    costs = np.zeros((3, h, w, len(families)), np.float32)
    valid = np.zeros((h, w, len(families)), bool)
    for index, family in enumerate(families):
        m = np.asarray(family['matrix'])
        mx = (m[0, 0]*xx+m[0, 1]*yy+m[0, 2]).astype(np.float32)
        my = (m[1, 0]*xx+m[1, 1]*yy+m[1, 2]).astype(np.float32)
        point_valid = ((xx >= halo) & (yy >= halo) & (xx < w-1-halo) & (yy < h-1-halo)
            & (mx >= halo) & (my >= halo) & (mx < target.shape[1]-1-halo) & (my < target.shape[0]-1-halo))
        valid[..., index] = cv2.erode(point_valid.astype(np.uint8),
            np.ones((2*config.patch_radius+1,)*2, np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        for cue, (a, b) in enumerate(zip(source_cues, target_cues)):
            warped = cv2.remap(b, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            # Float32 box filtering can produce tiny negative cancellation even
            # though every summand is an absolute difference.
            costs[cue, ..., index] = np.maximum(_box(np.abs(a-warped).mean(axis=2), config.patch_radius), 0)
    return costs, contrasts, valid


def select_seeds(costs, contrasts, valid, config):
    h, w, n = valid.shape
    seeds = np.full((h, w), -1, np.int16)
    distinguishing = np.zeros((2, h, w), bool)
    winners = np.zeros((2, h, w), np.int16)
    all_valid = valid.all(axis=2)
    if n < 2:
        return seeds, distinguishing, winners
    for offset, cue in enumerate((1, 2)):
        values = np.where(valid, costs[cue], np.inf)
        order = np.argsort(values, axis=2)
        best = np.take_along_axis(values, order[..., :1], axis=2)[..., 0]
        second = np.take_along_axis(values, order[..., 1:2], axis=2)[..., 0]
        difference = np.zeros_like(best)
        np.subtract(second, best, out=difference, where=np.isfinite(best) & np.isfinite(second))
        wins = order[..., 0]
        raw = np.take_along_axis(costs[0], wins[..., None], axis=2)[..., 0]
        distinguishing[offset] = (all_valid & (contrasts[cue] >= config.minimum_contrast)
            & (best <= config.maximum_seed_residual) & (raw <= config.maximum_raw_residual)
            & (difference > np.maximum(config.seed_absolute_margin, config.seed_relative_margin*best)))
        winners[offset] = wins
    evidence = distinguishing.any(axis=0)
    conflict = distinguishing.all(axis=0) & (winners[0] != winners[1])
    chosen = np.where(distinguishing[0], winners[0], winners[1])
    seeds[evidence & ~conflict] = chosen[evidence & ~conflict]
    return seeds, distinguishing, winners


def ownership_from_evidence(costs, contrasts, valid, config=None):
    """Spatial-prior assignment; nonseed labels are never called measured."""
    config = OwnershipConfig() if config is None else config
    costs, contrasts, valid = np.asarray(costs), np.asarray(contrasts), np.asarray(valid)
    if (valid.ndim != 3 or valid.dtype != bool or costs.shape != (3, *valid.shape)
            or contrasts.shape != (3, *valid.shape[:2]) or not np.isfinite(costs).all()
            or not np.isfinite(contrasts).all() or np.any(costs < 0)):
        raise ValueError('finite matching costs/contrasts and boolean candidate validity required')
    seeds, discriminating, winners = select_seeds(costs, contrasts, valid, config)
    h, w, n = valid.shape
    eligible = np.zeros_like(valid)
    for label in range(n):
        mask = seeds == label
        if mask.any():
            proximity = distance_transform_edt(~mask) <= config.prior_radius
            eligible[..., label] = (proximity & valid[..., label] & (costs[0, ..., label] <= config.maximum_raw_residual)
                & ((costs[1, ..., label] <= config.maximum_cue_residual) | (costs[2, ..., label] <= config.maximum_cue_residual)))
    # Raw appearance is downweighted, but retained as a separate cue. Equal BGR
    # grain is not treated as a material-motion seed or removed from RGB output.
    data = (.25*costs[0]+costs[1]+costs[2])/2.25
    unary = np.empty((h, w, n+1), np.float64)
    hard = 1e6
    unary[..., :n] = np.where(eligible, data, hard)
    unary[..., n] = config.unknown_cost
    fixed_unknown = ~eligible.any(axis=2)
    unary[fixed_unknown, n] = 0
    seed_mask = seeds >= 0
    unary[seed_mask] = hard
    sy, sx = np.nonzero(seed_mask)
    unary[sy, sx, seeds[seed_mask]] = 0
    binary = config.potts_weight*(np.ones((n+1, n+1))-np.eye(n+1))
    labels = unary.argmin(axis=2).astype(np.int32)
    energies = [float(maxflow.fastmin.energy_of_grid_labeling(unary, binary, labels))]
    stable = False
    for cycle in range(config.expansion_cycles):
        previous = labels.copy()
        maxflow.fastmin.aexpansion_grid(unary, binary, max_cycles=1, labels=labels)
        energy = float(maxflow.fastmin.energy_of_grid_labeling(unary, binary, labels))
        if energy > energies[-1]+1e-7*max(1., energies[-1]):
            raise RuntimeError('alpha expansion increased the declared Potts energy')
        energies.append(energy)
        if np.array_equal(labels, previous):
            stable = True
            break
    if np.any(labels[seed_mask] != seeds[seed_mask]) or np.any(labels[fixed_unknown] != n):
        raise RuntimeError('graph prior violated fixed seed or unknown assignments')
    label_map = np.where(labels == n, -1, labels).astype(np.int16)
    return dict(labels=label_map, measured_seed_labels=seeds, prior_filled=(label_map >= 0) & ~seed_mask,
        unknown=label_map < 0, eligible=eligible, cue_discriminating=discriminating, cue_winners=winners,
        report=dict(config=asdict(config), solver='PyMaxflow alpha-expansion; metric uniform four-neighbor Potts',
            library_version=maxflow.__version__, library_path=maxflow.__file__, energy_history=energies,
            stable_labeling_reached=stable, cycles=len(energies)-1,
            global_optimum_claimed=False, measured_seed_pixels=int(seed_mask.sum()),
            prior_filled_pixels=int(((label_map >= 0) & ~seed_mask).sum()), unknown_pixels=int((label_map < 0).sum()),
            seed_counts=[int((seeds == label).sum()) for label in range(n)],
            assigned_counts=[int((label_map == label).sum()) for label in range(n)],
            limitations=[
                'Source-only discriminating patches are conditional seeds, not proven material or semantic ownership.',
                'Neighbor propagation is an explicit Potts/proximity prior, not newly measured pixel correspondence.',
                'Uniform/aperture regions without seeds remain unknown; seeded ambiguous interiors can be wrong.',
                'Occlusion/invalid regions may fail photometric gates, but no actual occlusion mask is inferred.',
                'One-pixel seeds are fixed; unseeded fine details can be erased by the spatial prior.',
                'Raw, chroma and structure share observations and are not independent statistical evidence.',
                'No unique-motion, semantic layer or general artifact-free reconstruction claim.']))


def propose_dense_ownership(source, target, candidates, config=None):
    config = OwnershipConfig() if config is None else config
    if not isinstance(config, OwnershipConfig):
        raise ValueError('OwnershipConfig required')
    source, target = _image(source), _image(target)
    if source.shape != target.shape:
        raise ValueError('source/target shape must match')
    families = candidate_families(candidates, source.shape[:2], config.geometry_family_tolerance)
    costs, contrasts, valid = dense_evidence(source, target, families, config)
    result = ownership_from_evidence(costs, contrasts, valid, config)
    result.update(families=families, costs=costs, contrasts=contrasts, valid=valid)
    return result
