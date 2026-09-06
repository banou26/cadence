"""Training-only parameter-alias families and a separate held-out overlay.

Families describe unresolved geometric models using shared correspondence rows,
never material identity. Original discovery records are not modified.
"""
from dataclasses import asdict, dataclass
import math

import numpy as np

from cadence.camera import _errors
from cadence.motion_discovery import _coverage, _spatial_validation_scope


@dataclass(frozen=True)
class AliasFamilyConfig:
    minimum_shared: int = 8
    minimum_overlap: float = .8
    prediction_p90: float = .75
    prediction_maximum: float = 1.5
    comparison_margin: float = .25
    minimum_branch: int = 8
    minimum_cells: int = 2

    def __post_init__(self):
        for name in ('minimum_shared', 'minimum_branch', 'minimum_cells'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 2:
                raise ValueError('positive integer evidence limits required')
        for name in ('minimum_overlap', 'prediction_p90', 'prediction_maximum', 'comparison_margin'):
            value = getattr(self, name)
            if (isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, float, np.integer, np.floating))
                    or not math.isfinite(value)):
                raise ValueError('finite numeric geometry limits required')
            object.__setattr__(self, name, float(value))
        if not 0 < self.minimum_overlap <= 1:
            raise ValueError('overlap must be in (0,1]')
        for name in ('prediction_p90', 'prediction_maximum', 'comparison_margin'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError('finite positive geometry limits required')
        if self.prediction_maximum < self.prediction_p90:
            raise ValueError('maximum difference cannot be smaller than p90 limit')


def _rows(values, size):
    result = np.asarray(values)
    if result.size == 0:
        return np.empty(0, int)
    if result.ndim != 1 or result.dtype.kind not in 'iu' or len(np.unique(result)) != len(result):
        raise ValueError('unique integer correspondence rows required')
    if np.any(result < 0) or np.any(result >= size):
        raise ValueError('correspondence row outside supplied partition')
    return result.astype(int)


def _points(source, target, shape):
    source, target = np.asarray(source, float), np.asarray(target, float)
    if (len(shape) != 2 or any(not isinstance(n, (int, np.integer)) or n < 16 for n in shape)
            or source.ndim != 2 or source.shape[1:] != (2,) or target.shape != source.shape
            or not np.isfinite(source).all() or not np.isfinite(target).all()):
        raise ValueError('finite paired (N,2) observations and image shape required')
    for values in (source, target):
        if len(values) and (np.any(values < 0) or np.any(values[:, 0] >= shape[1])
                           or np.any(values[:, 1] >= shape[0])):
            raise ValueError('observations must be inside images')
    return source, target


def form_training_families(source, target, proposals, shape, *, threshold=1.5,
                           block_size=24, config=None):
    """Accept TRAINING observations only and explicit per-model row associations.

Each proposal has model, matrix, training_rows. Row identifiers are scoped to
this exact supplied partition; equal transforms with disjoint rows cannot alias.
No held-out observations, validation flags or full-support statistics enter.
"""
    config = AliasFamilyConfig() if config is None else config
    source, target = _points(source, target, shape)
    if not math.isfinite(threshold) or threshold <= 0 or not isinstance(block_size, int) or block_size < 4:
        raise ValueError('invalid training geometry')
    matrices, errors, masks, scores = [], [], [], []
    parameters = {'identity': 0, 'translation': 2, 'similarity': 4, 'affine': 6}
    for proposal in proposals:
        matrix = np.asarray(proposal['matrix'], float)
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or not np.array_equal(matrix[2], [0., 0., 1.]) or proposal['model'] not in parameters):
            raise ValueError('finite affine homogeneous matrix and known model required')
        model = proposal['model']
        linear = matrix[:2, :2]
        if (np.linalg.det(linear) == 0 or
                (model == 'identity' and not np.array_equal(matrix, np.eye(3))) or
                (model == 'translation' and not np.array_equal(linear, np.eye(2))) or
                (model == 'similarity' and (linear[0, 0] != linear[1, 1] or linear[0, 1] != -linear[1, 0]))):
            raise ValueError('matrix does not belong to its declared model family')
        rows = _rows(proposal['training_rows'], len(source))
        error = _errors(source, target, matrix)
        if np.any(error[rows] > threshold):
            raise ValueError('declared training associations must satisfy the geometric gate')
        mask = np.zeros(len(source), bool)
        mask[rows] = True
        matrices.append(matrix)
        errors.append(error)
        masks.append(mask)
        scores.append(float(np.maximum(0., 1. - (error[rows] / threshold)**2).sum()
                            - .5 * parameters[proposal['model']]))
    relations, compatible = [], np.eye(len(proposals), dtype=bool)
    for i in range(len(proposals)):
        for j in range(i + 1, len(proposals)):
            shared = masks[i] & masks[j]
            union = masks[i] | masks[j]
            overlap = float(shared.sum() / max(1, min(masks[i].sum(), masks[j].sum())))
            prediction = np.linalg.norm(source[union] @ (matrices[i][:2, :2] - matrices[j][:2, :2]).T
                                        + matrices[i][:2, 2] - matrices[j][:2, 2], axis=1)
            p90 = float(np.percentile(prediction, 90)) if len(prediction) else None
            maximum = float(prediction.max()) if len(prediction) else None
            coverage = [_coverage(points[shared], shape, block_size) for points in (source, target)]
            branch_rows = [np.flatnonzero(masks[a] & (errors[a] + config.comparison_margin < errors[b]))
                           for a, b in ((i, j), (j, i))]
            branch_supported = [len(rows) >= config.minimum_branch and all(
                _coverage(points[rows], shape, block_size)['occupied_cells'] >= config.minimum_cells
                for points in (source, target)) for rows in branch_rows]
            reason = ('no_shared_training_identity' if not shared.any() else
                'insufficient_shared_training_support' if (shared.sum() < config.minimum_shared
                    or overlap < config.minimum_overlap
                    or any(c['occupied_cells'] < config.minimum_cells for c in coverage)) else
                'incompatible_training_predictions' if (p90 > config.prediction_p90
                    or maximum > config.prediction_maximum) else
                'two_distinct_training_branches' if all(branch_supported) else
                'compatible_unresolved_parameter_alias')
            compatible[i, j] = compatible[j, i] = reason == 'compatible_unresolved_parameter_alias'
            relations.append(dict(first=i, second=j, status=reason,
                shared_training_rows=np.flatnonzero(shared).tolist(), overlap_smaller=overlap,
                prediction_difference_p90=p90, prediction_difference_maximum=maximum,
                preferred_branch_rows=[r.tolist() for r in branch_rows],
                preferred_branch_supported=[bool(value) for value in branch_supported]))
    order = sorted(range(len(proposals)), key=lambda i: (-scores[i], parameters[proposals[i]['model']], i))
    groups = []
    for index in order:
        for members in groups:
            if all(compatible[index, other] for other in members):
                members.append(index)
                break
        else:
            groups.append([index])
    families = []
    for members in groups:
        union = np.any([masks[i] for i in members], axis=0)
        member_scores = {i: float(np.maximum(0., 1. - (errors[i][union] / threshold)**2).sum()
                                 - .5 * parameters[proposals[i]['model']]) for i in members}
        representative = min(members, key=lambda i: (-member_scores[i], parameters[proposals[i]['model']], i))
        families.append(dict(members=sorted(members), representative=representative,
            representative_rule='maximum training-only truncated quadratic consensus minus half parameter count',
            representative_training_scores=[dict(hypothesis=i, score=member_scores[i]) for i in sorted(members)],
            training_union_rows=np.flatnonzero(union).tolist(),
            unresolved=len(members) > 1, complete_link=True, material_identity_claimed=False))
    return dict(families=families, relations=relations, config=asdict(config),
        training_score_order=order, grouping_uses_holdout=False,
        partition_rule='deterministic training-score ordered complete-link partition; cross-family alias relations retained',
        unique_material_or_motion_inferred=False)


def validate_frozen_discovery(discovery, shape, *, min_inliers=16, config=None):
    """New overlay on an unchanged frozen discovery, with an unchanged test fold.

Frozen model associations are reconstructed from TRAINING geometric inliers.
They are compatibility sets, not independent ownership observations. Missing
unserialized original rivals block new support certification.
"""
    config = AliasFamilyConfig() if config is None else config
    coordinates = [np.asarray(discovery[name]) for name in ('source_points', 'target_points')]
    # JSON encodes an empty(N,2) array as[]; only that empty shape is ambiguous.
    coordinates = [value.reshape(0, 2) if value.shape == (0,) else value for value in coordinates]
    source, target = _points(*coordinates, shape)
    diagnostics = discovery['diagnostics']
    training = _rows(diagnostics['training_indices'], len(source))
    heldout = _rows(diagnostics['test_indices'], len(source))
    if len(np.union1d(training, heldout)) != len(source) or np.intersect1d(training, heldout).size:
        raise ValueError('training and heldout rows must partition observations')
    if not isinstance(min_inliers, int) or min_inliers < 8:
        raise ValueError('explicit original minimum inlier count required')
    threshold, block = diagnostics['ransac_threshold'], diagnostics['validation_block_size']
    if config.comparison_margin != diagnostics['model_comparison_margin']:
        raise ValueError('overlay must preserve the original comparison margin')
    if (max(4, math.ceil(min_inliers / 2)) != diagnostics['minimum_training_inliers']
            or max(3, math.ceil(min_inliers / 4)) != diagnostics['minimum_validation_inliers']):
        raise ValueError('minimum inlier count does not match frozen discovery')
    hypotheses = discovery['hypotheses']
    errors = [_errors(source, target, np.asarray(h['matrix'])) for h in hypotheses]
    plan = form_training_families(source[training], target[training],
        [dict(model=h['model'], matrix=h['matrix'],
              training_rows=np.flatnonzero(error[training] <= threshold).tolist())
         for h, error in zip(hypotheses, errors)], shape, threshold=threshold, block_size=block, config=config)
    complete_pool = diagnostics.get('candidate_pool_size') == len(hypotheses)
    family_results = []
    for family in plan['families']:
        representative = family['representative']
        error = errors[representative]
        rivals = [e for i, e in enumerate(errors) if i not in family['members']]
        other = np.minimum.reduce(rivals) if rivals else np.full(len(source), np.inf)
        distinct = error + config.comparison_margin < other
        train_inside = error[training] <= threshold
        fitted = training[train_inside & distinct[training]]
        scope = _spatial_validation_scope(source[fitted], source[heldout], block / 2)
        train_scope = _spatial_validation_scope(source[fitted], source[training], block / 2)
        eligible = heldout[scope]
        validation_inside = error[eligible] <= threshold
        validation_unique = validation_inside & distinct[eligible]
        supporting = eligible[validation_unique]
        train_fraction = len(fitted) / max(1, int(train_inside.sum()))
        validation_fraction = len(supporting) / max(1, int(validation_inside.sum()))
        train_density = len(fitted) / max(1, int(train_scope.sum()))
        test_density = float(validation_unique.mean()) if len(validation_unique) else 0.
        train_coverage = [_coverage(p[fitted], shape, block) for p in (source, target)]
        test_coverage = [_coverage(p[supporting], shape, block) for p in (source, target)]
        spatial = all(c['occupied_cells'] >= 2 and c['hull_area'] >= max(64, 9 * threshold**2)
                      and min(c['span_xy']) >= 4 * threshold for c in train_coverage)
        heldout_spatial = all(c['occupied_cells'] >= 2 for c in test_coverage)
        checks = dict(complete_original_candidate_pool=complete_pool,
            enough_training=len(fitted) >= diagnostics['minimum_training_inliers'],
            enough_total_support=int((error <= threshold).sum()) >= min_inliers,
            enough_heldout=len(supporting) >= diagnostics['minimum_validation_inliers'],
            density_consistent=test_density >= diagnostics['minimum_holdout_to_training_density_ratio'] * train_density,
            training_spatial=spatial, heldout_spatial=heldout_spatial,
            distinct_support=min(train_fraction, validation_fraction) >= diagnostics['minimum_distinct_support_fraction'])
        supported = all(checks.values())
        status = ('unavailable_original_rivals_not_serialized' if not complete_pool else
            'heldout_supported_unresolved_parameter_family' if supported and family['unresolved'] else
            'heldout_supported_singleton' if supported else 'heldout_unsupported')
        family_results.append(dict(**family, status=status, representative_geometry_supported=supported,
            unique_motion_certified=False, checks=checks, fitted_training_rows=fitted.tolist(),
            eligible_heldout_rows=eligible.tolist(), supporting_heldout_rows=supporting.tolist(),
            training_distinct_fraction=train_fraction, heldout_distinct_fraction=validation_fraction,
            training_density=train_density, heldout_density=test_density,
            original_representative_validated=hypotheses[representative]['validated'],
            original_member_validated=[h['validated'] for i, h in enumerate(hypotheses) if i in family['members']]))
    return dict(training_plan=plan, families=family_results,
        original_validated=[h['validated'] for h in hypotheses],
        original_matrices=[h['matrix'] for h in hypotheses], original_flags_overwritten=False,
        complete_original_candidate_pool=complete_pool, training_rows=training.tolist(), heldout_rows=heldout.tolist(),
        scope='parameter-alias validation overlay only; no original selection, trajectory or layer is replaced',
        association_provenance='recomputed training-only geometric compatibility, not material-owned support',
        test_fold_unchanged=True, validation_scope='training-derived hull after excluding same-family rivals',
        limitations=['Close true motions below the fixed comparison margin may form an unresolved family.',
                     'Shared descriptor errors and train/test footprint overlap are not independent evidence.',
                     'A family is not a material cohort, semantic instance or unique physical motion.',
                     'Unserialized competing proposals prevent certification; they are never silently removed.'])
