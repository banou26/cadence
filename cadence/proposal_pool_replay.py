"""Exact replay of an audited frozen training proposal pool, without extraction.

The original peeling budget is unchanged. Extra serialized candidates are the
original pre-output-truncation pool, not a larger-budget discovery run.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from cadence import camera, motion_discovery


AUDITED_MOTION_DISCOVERY_SHA256 = '04a5433b1d33ac8e67aece41bea1d3fa5a56493612c52a2eae63b29a995e72e1'
AUDITED_CAMERA_SHA256 = '7f9d3fc507d1ee1dbbb5a25a1c01e3b8292b03649ac2d581876cac201a1d799c'


def canonical_digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('ascii')
    return hashlib.sha256(encoded).hexdigest()


def _check_producer(archived_producer_sha256, archived_camera_sha256):
    actual = hashlib.sha256(Path(motion_discovery.__file__).read_bytes()).hexdigest()
    if archived_producer_sha256 != AUDITED_MOTION_DISCOVERY_SHA256 or actual != archived_producer_sha256:
        raise ValueError('exact replay requires the audited unchanged archived motion_discovery producer')
    actual_camera = hashlib.sha256(Path(camera.__file__).read_bytes()).hexdigest()
    if archived_camera_sha256 != AUDITED_CAMERA_SHA256 or actual_camera != archived_camera_sha256:
        raise ValueError('exact replay requires the audited unchanged archived camera fitting dependency')


def _recipe(discovery, shape, registration_config):
    diagnostics = discovery['diagnostics']
    minimum = registration_config['min_inliers']
    maximum = registration_config['max_motions']
    threshold = registration_config['ransac_threshold']
    block = registration_config['validation_block_size']
    seed = diagnostics['seed']
    if (not isinstance(minimum, int) or minimum < 8 or not isinstance(maximum, int) or maximum < 1
            or not isinstance(block, int) or block < 4 or not math.isfinite(threshold) or threshold <= 0
            or not isinstance(seed, int) or not 0 <= seed <= 2**31 - 1
            or len(shape) != 2 or any(not isinstance(v, int) or v < 16 for v in shape)):
        raise ValueError('invalid original replay recipe')
    if (diagnostics['ransac_threshold'] != threshold or diagnostics['validation_block_size'] != block
            or diagnostics['minimum_training_inliers'] != max(4, math.ceil(minimum / 2))
            or diagnostics['minimum_validation_inliers'] != max(3, math.ceil(minimum / 4))
            or diagnostics.get('selection_uses_validation_points') is not False):
        raise ValueError('recorded training recipe is inconsistent')
    rows = np.asarray(diagnostics['training_indices'])
    if rows.size == 0:
        rows = np.empty(0, int)
    if (rows.ndim != 1 or rows.dtype.kind not in 'iu' or len(np.unique(rows)) != len(rows)
            or np.any(rows < 0) or np.any(rows >= len(discovery['source_points']))
            or len(discovery['source_points']) != len(discovery['target_points'])):
        raise ValueError('invalid frozen training rows')
    # Read only these rows; held-out target values cannot enter pool generation.
    source = np.asarray([discovery['source_points'][int(i)] for i in rows], float)
    target = np.asarray([discovery['target_points'][int(i)] for i in rows], float)
    if not len(rows):
        source, target = np.empty((0, 2)), np.empty((0, 2))
    if (source.shape != (len(rows), 2) or target.shape != source.shape
            or not np.isfinite(source).all() or not np.isfinite(target).all()):
        raise ValueError('training coordinates must be finite(N,2)')
    for points in (source, target):
        if len(points) and (np.any(points < 0) or np.any(points[:, 0] >= shape[1])
                           or np.any(points[:, 1] >= shape[0])):
            raise ValueError('training coordinates outside original image')
    return source, target, rows, dict(min_inliers=minimum, max_motions=maximum,
        ransac_threshold=threshold, validation_block_size=block, seed=seed,
        minimum_training=max(4, math.ceil(minimum / 2)))


def replay_training_pool(discovery, shape, registration_config, *, archived_producer_sha256, archived_camera_sha256):
    """Freeze this result before calling verification or any new heldout overlay."""
    _check_producer(archived_producer_sha256, archived_camera_sha256)
    source, target, rows, recipe = _recipe(discovery, shape, registration_config)
    early_exit = len(discovery['source_points']) < recipe['min_inliers'] or len(rows) < recipe['minimum_training']
    pool = [] if early_exit else motion_discovery._proposal_pool(source, target,
        recipe['ransac_threshold'], recipe['minimum_training'], recipe['max_motions'], recipe['seed'])
    threshold = recipe['ransac_threshold']
    for index, item in enumerate(pool):
        rivals = [other['error'] for j, other in enumerate(pool) if j != index]
        other = np.minimum.reduce(rivals) if rivals else np.full(len(rows), np.inf)
        distinct = (item['error'] <= threshold) & (item['error'] + .25 < other)
        item['distinct_training'] = distinct
        item['distinct_score'] = float(np.maximum(0., 1. - (item['error'][distinct] / threshold)**2).sum())
    ranked = sorted(pool, key=lambda item: (-item['distinct_score'], -item['score']))
    original = discovery['hypotheses']
    if len(original) != min(recipe['max_motions'], len(ranked)):
        raise ValueError('original retained count does not exactly reproduce')
    if discovery['diagnostics'].get('candidate_pool_size', 0) != len(ranked):
        raise ValueError('original complete candidate count does not exactly reproduce')
    for expected, replayed in zip(original, ranked):
        if (expected['model'] != replayed['model']
                or canonical_digest(expected['matrix']) != canonical_digest(replayed['matrix'].tolist())):
            raise ValueError('original retained prefix/order/matrix does not exactly reproduce')
    records = []
    for rank, item in enumerate(ranked):
        records.append(dict(rank=rank, model=item['model'], matrix=item['matrix'].tolist(),
            original_export_index=rank if rank < len(original) else None,
            proposal_family=item['family'], peel_threshold=item['peel_threshold'],
            raw_training_score=item['score'], distinct_training_score=item['distinct_score'],
            training_errors=item['error'].tolist(),
            geometric_training_rows=rows[item['error'] <= threshold].tolist(),
            distinct_training_rows=rows[item['distinct_training']].tolist()))
    return dict(proposals=records, recipe=recipe, training_rows=rows.tolist(),
        training_source_points=source.tolist(), training_target_points=target.tolist(),
        producer_sha256=archived_producer_sha256, camera_producer_sha256=archived_camera_sha256,
        original_retained_count=len(original),
        replayed_pool_count=len(ranked), original_retained_prefix_exact=True,
        original_early_exit=early_exit, validation_values_read=False, peeling_budget_changed=False,
        provenance='audited original training generator; newly serialized original pre-truncation candidates')


def verify_and_expand(discovery, frozen_training_pool, shape, registration_config, *, archived_producer_sha256,
                      archived_camera_sha256):
    """Require exact original output reproduction before exposing regenerated rivals."""
    recomputed = replay_training_pool(discovery, shape, registration_config,
                                     archived_producer_sha256=archived_producer_sha256,
                                     archived_camera_sha256=archived_camera_sha256)
    if canonical_digest(recomputed) != canonical_digest(frozen_training_pool):
        raise ValueError('frozen training pool changed or does not reproduce')
    recipe = recomputed['recipe']
    coordinates = [np.asarray(discovery[key]) for key in ('source_points', 'target_points')]
    coordinates = [v.reshape(0, 2) if v.shape == (0,) else v for v in coordinates]
    replay = motion_discovery.discover_correspondence_motions(*coordinates, shape,
        match_distances=discovery['match_distances'], ransac_threshold=recipe['ransac_threshold'],
        min_inliers=recipe['min_inliers'], max_motions=recipe['max_motions'],
        validation_block_size=recipe['validation_block_size'], seed=recipe['seed']).to_dict()
    for key, value in replay.items():
        if key == 'diagnostics':
            if any(name not in discovery[key] or canonical_digest(expected) != canonical_digest(discovery[key][name])
                   for name, expected in value.items()):
                raise ValueError('original discovery diagnostics do not exactly reproduce')
        elif key not in discovery or canonical_digest(value) != canonical_digest(discovery[key]):
            raise ValueError(f'original discovery {key} does not exactly reproduce')
    expanded = deepcopy(discovery)
    original_count = len(discovery['hypotheses'])
    for item in recomputed['proposals'][original_count:]:
        expanded['hypotheses'].append(dict(model=item['model'], matrix=item['matrix'], validated=None,
            original_export_index=None, original_validated=None, regenerated_original_rank=item['rank'],
            provenance='original training pool replay; historical validation was not serialized and is unknown'))
    return dict(expanded_discovery=expanded, training_pool_sha256=canonical_digest(frozen_training_pool),
        original_discovery_sha256=canonical_digest(discovery), original_discovery_exact=True,
        original_retained_records_unchanged=expanded['hypotheses'][:original_count] == discovery['hypotheses'],
        regenerated_hypotheses=len(expanded['hypotheses']) - original_count,
        original_historical_flags_invented=False, source_features_reextracted=False)
