"""Evaluation-only source truth for the six controlled region-proposal scenes.

Call only after the complete image-only proposal pack has been authenticated
and frozen. This module does not perform that authentication. Pixel-center
labels describe the three authored render slots, not descriptor provenance,
segmented-region identity, individual objects, or recovered layers.
"""
from collections.abc import Mapping
import math
from types import MappingProxyType

import numpy as np

from eval.hd_entry_fixture import HDEntryCase
from eval.multiscene_fixture import SCENES
from eval.regression_fixture import NEW_SCENE_SPECS, SCENE_IDS
from eval.region_motion_metrics import mask_support_hull


LAYER_NAMES = MappingProxyType({0: 'background', 1: 'target', 2: 'front_occluder'})


def _freeze(value):
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    return value


def _translation(matrix):
    value = np.asarray(matrix, dtype=np.float64)
    if (value.shape != (3, 3) or not np.isfinite(value).all()
            or not np.array_equal(value[2], [0., 0., 1.])
            or not np.array_equal(value[:2, :2], np.eye(2))
            or not np.array_equal(value[:2, 2], np.rint(value[:2, 2]))):
        raise ValueError('fixture truth requires an exact finite integer translation')
    return value


def _owners_and_counts(context, shape):
    target, front = np.asarray(context.target_alpha), np.asarray(context.occluder_alpha)
    for alpha in (target, front):
        if (alpha.shape != shape or alpha.dtype.kind != 'f' or not np.isfinite(alpha).all()
                or np.any((alpha < 0) | (alpha > 1))):
            raise ValueError('finite floating screen alpha in [0,1] required')
    owners = np.full(shape, -1, np.int16)
    owners[(front == 0) & (target == 0)] = 0
    owners[(front == 0) & (target == 1)] = 1
    owners[front == 1] = 2
    # Test positive factors separately to avoid underflow in tiny products.
    positive = {0: (front < 1) & (target < 1),
                1: (front < 1) & (target > 0), 2: front > 0}
    intrinsic = {0: owners.size, 1: np.count_nonzero(target > 0), 2: np.count_nonzero(front > 0)}
    counts = {layer: dict(
        intrinsic_positive_pixels=int(intrinsic[layer]),
        contributing_positive_pixels=int(np.count_nonzero(positive[layer])),
        uniquely_owned_visible_pixels=int(np.count_nonzero(owners == layer)))
        for layer in LAYER_NAMES}
    hulls = {layer: mask_support_hull(mask) for layer, mask in positive.items()}
    return owners, counts, hulls


def _background_step(scene_id, width):
    if scene_id == 'entry':
        return max(1, round(width * 7 / 1920)), 0
    for declaration in SCENES:
        if declaration.scene_id == scene_id:
            return declaration.background_step
    for declaration in NEW_SCENE_SPECS:
        if declaration['scene_id'] == scene_id:
            return tuple(declaration['background_step'])
    raise ValueError('unknown regression scene')


def fixture_pair_truth(case, source_id, target_id):
    """Return immutable native-space owner maps and authored slot transforms.

    IDs must be distinct original indices in 0..48; reverse pairs are valid.
    Owners are int16: background=0, target=1, front=2, mixed alpha=-1.
    Exact alpha endpoints are used without snapping. Opaque front pixels
    dominate any target alpha underneath. Positive-contribution counts overlap
    on mixed pixels; unique-owner counts do not. Their native pixel-center hulls
    retain all positive contribution, including translucent coverage. Zero-count
    slots remain present with empty hulls in each endpoint separately.

    ``artwork_changed`` concerns the two endpoint artwork IDs only. Target
    placement transforms remain defined across redraws; they are not a claim
    of pointwise drawing correspondence. The metadata separately records any
    intervening exposure change, including a/b/a intervals.
    """
    for value in (source_id, target_id):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
                or not 0 <= value <= 48):
            raise ValueError('distinct original integer source IDs in [0,48] required')
    source_id, target_id = int(source_id), int(target_id)
    if source_id == target_id:
        raise ValueError('distinct original integer source IDs in [0,48] required')
    if tuple(case.source_ids) != tuple(range(49)) or case.source_fps != 24:
        raise ValueError('fixed 49-original 24fps fixture clock required')
    shape = tuple(case.screen_shape)
    if (len(shape) != 2 or any(isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer)) or value < 1 for value in shape)):
        raise ValueError('positive integer native screen shape required')
    shape = tuple(map(int, shape))
    scene_id = 'entry' if isinstance(case, HDEntryCase) else case.scene_id
    if scene_id not in SCENE_IDS:
        raise ValueError('one of the six declared regression scenes required')
    truth = case.truth
    source = truth.layers_at(source_id / 24)
    target = truth.layers_at(target_id / 24)
    source_pose = _translation(case.source_local_to_screen(source_id))
    target_pose = _translation(case.source_local_to_screen(target_id))
    if (not np.array_equal(_translation(source.local_to_screen), source_pose)
            or not np.array_equal(_translation(target.local_to_screen), target_pose)):
        raise ValueError('source placement differs from the actual rendered truth context')
    source_art = case.drawing_id_at_source(source_id)
    target_art = case.drawing_id_at_source(target_id)
    if (source.drawing_id != source_art or target.drawing_id != target_art
            or source_art not in case.drawing_ids or target_art not in case.drawing_ids):
        raise ValueError('source artwork ID differs from the rendered truth context')
    source_owners, source_counts, source_hulls = _owners_and_counts(source, shape)
    target_owners, target_counts, target_hulls = _owners_and_counts(target, shape)
    step = np.asarray(_background_step(scene_id, shape[1]), dtype=np.int64)
    background = np.eye(3, dtype=np.float64)
    background[:2, 2] = -(target_id-source_id) * step
    placement = np.eye(3, dtype=np.float64)
    placement[:2, 2] = target_pose[:2, 2] - source_pose[:2, 2]
    low, high = sorted((source_id, target_id))
    interval_ids = [case.drawing_id_at_source(index) for index in range(low, high+1)]
    brightness = (lambda index: round(6*math.sin(2*math.pi*(index/24)/8))
                  if scene_id == 'entry' else 0)
    return _freeze(dict(
        source_owners=source_owners, target_owners=target_owners,
        transforms={0: background, 1: placement, 2: np.eye(3, dtype=np.float64)},
        artwork_changed={0: False, 1: bool(source_art != target_art), 2: False},
        layer_names=LAYER_NAMES, source_counts=source_counts, target_counts=target_counts,
        source_contributing_hulls=source_hulls, target_contributing_hulls=target_hulls,
        metadata=dict(schema='region_motion_fixture_pair_truth_v1', scene_id=scene_id,
            source_id=source_id, target_id=target_id, source_fps=24, screen_shape=shape,
            target_source_artwork_id=source_art, target_target_artwork_id=target_art,
            target_exposure_changed_within_interval=any(a != b for a, b in zip(interval_ids, interval_ids[1:])),
            source_ambiguous_pixels=int(np.count_nonzero(source_owners == -1)),
            target_ambiguous_pixels=int(np.count_nonzero(target_owners == -1)),
            owner_scope='native pixel-center labels for three authored compositing slots only',
            descriptor_generating_layer_identified=False, object_instances_identified=False,
            source_pack_authentication_performed_here=False,
            required_call_order='after complete all12 image-only proposal extraction and authentication',
            geometry_scope='exact integer translation of authored slots; not correspondence through redraws',
            transform_direction='source native pixel coordinates to target native pixel coordinates',
            alpha_ownership_rule='exact zero/one; opaque front dominates; other mixtures ambiguous',
            contributing_positive_rule={0: '(1-front_alpha)*(1-target_alpha)>0',
                                        1: '(1-front_alpha)*target_alpha>0', 2: 'front_alpha>0'},
            contributing_hull_scope='convex hull of every positively contributing native pixel center; '
                                    'not just uniquely owned centers or matched feature locations',
            background_crop_step_xy=step.tolist(),
            background_brightness_changes=scene_id == 'entry',
            source_background_brightness_offset=brightness(source_id),
            target_background_brightness_offset=brightness(target_id),
            brightness_caveat='Entry adds a time-varying uniform offset and clips its clean background; '
                              'unchanged background artwork does not imply unchanged RGB.',
            grain_scope='post-composite grain and clipping do not alter authored alpha or transforms; '
                        'labels do not assert texture correspondence or visibility of noisy detail')))
