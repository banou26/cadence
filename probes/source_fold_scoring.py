"""Original-frame contrast diagnostics for a freshly fitted source-fold prefix.

The caller still owns all-case source binding and complete source-only context
grouping. Endpoint fingerprints are returned, not authenticated against an
upstream archive here. A score is neither clean reconstruction error nor an
independence certificate, threshold decision, or rendering intervention.
"""
from collections.abc import Mapping

import numpy as np

from cadence.covariance_integer_drawing import CovarianceIntegerConfig, _precision
from cadence.inverse_drawing import CompositeObservation, InverseDrawing
from probes.source_fold_prefix import SourceFoldPrefix
from probes.v15_scene_pipeline import observation_hash


STAGES = ('original_gls', 'conditioned_gls', 'occupancy')


def _integers(values, name, *, length=None, positive=False):
    try:
        values = tuple(values)
    except TypeError as error:
        raise ValueError(name+' must contain integers') from error
    if ((length is not None and len(values) != length)
            or any(not isinstance(v, (int, np.integer)) or isinstance(v, (bool, np.bool_))
                   or (positive and v <= 0) for v in values)):
        raise ValueError(name+' has invalid integer values')
    return tuple(map(int, values))


def _roster(values, name):
    ids = _integers(values, name)
    if any(v < 0 for v in ids) or any(a >= b for a, b in zip(ids, ids[1:])):
        raise ValueError(name+' must retain unique chronological absolute source IDs')
    return ids


def _fold_precision(prefix, training):
    report = prefix.report
    if report.get('precision_refit_in_fold') is not True:
        if report.get('precision') is not None or any(prefix.stages.values()):
            raise ValueError('available fits require a fresh fold precision')
        return None
    calibration = prefix.calibration
    if (calibration is None
            or tuple(calibration.diagnostics.get('source_ids', ())) != training):
        raise ValueError('precision calibration must use exactly the training sources')
    settings = CovarianceIntegerConfig(**report['config']['covariance'])
    precision, _ = _precision(calibration, settings)
    recorded = np.asarray(report.get('precision'), dtype=np.float64)
    if not np.array_equal(recorded, precision):
        raise ValueError('recorded precision differs from the fresh fold calibration')
    return precision


def _endpoint(observation, screen, local, xy, label):
    if not isinstance(observation, CompositeObservation):
        raise ValueError('query and held must be original CompositeObservation values')
    if (observation.image.shape[:2] != screen
            or observation.known_opaque.any() or observation.known_transparent.any()):
        raise ValueError('unseeded original endpoints must match the fold screen shape')
    matrix = observation.local_to_screen
    if (not np.array_equal(matrix[:2, :2], np.eye(2))
            or not np.array_equal(matrix[2], [0, 0, 1])
            or not np.array_equal(matrix[:2, 2], np.rint(matrix[:2, 2]))):
        raise ValueError('original endpoints require whole-pixel translation poses')
    position = tuple(int(value) for value in matrix[:2, 2])
    x, y = xy
    lx, ly = x-position[0], y-position[1]
    outside = not (0 <= lx < local[1] and 0 <= ly < local[0])
    reasons = []
    if not observation.unoccluded[y, x]:
        reasons.append(label+'_occluded')
    raw = observation.image[y, x].astype(np.float64)
    if np.any((raw <= 0) | (raw >= 255)):
        reasons.append(label+'_censored')
    return dict(source_id=int(observation.source_id), drawing_id=observation.drawing_id,
        time=float(observation.time), position_xy=list(position), canonical_xy=[lx, ly],
        outside_canvas=outside, original_bgr=raw.tolist(),
        background_bgr=observation.background[y, x].astype(np.float64).tolist(),
        unavailable_reasons=reasons)


def _prediction(drawing, endpoint, local, precision, label):
    if (not isinstance(drawing, InverseDrawing)
            or drawing.drawing_id != endpoint['drawing_id']
            or drawing.alpha.shape != local or drawing.premultiplied.shape != (*local, 3)
            or drawing.supported.shape != local or drawing.supported.dtype != bool):
        raise ValueError('stage drawing identity, canonical shape or support differs')
    metric = drawing.report.get('covariance_metric', {}).get('precision')
    if precision is None or not np.array_equal(np.asarray(metric), precision):
        raise ValueError('every scored stage must use the same fresh fold precision')
    background = np.asarray(endpoint['background_bgr'], np.float64)
    if endpoint['outside_canvas']:
        if drawing.outside_known is not True:
            return None, label+'_exterior_uncertified'
        return background, None
    x, y = endpoint['canonical_xy']
    if not drawing.supported[y, x]:
        return None, label+'_unsupported'
    alpha = float(drawing.alpha[y, x])
    p = np.asarray(drawing.premultiplied[y, x], np.float64)
    if (not np.isfinite(alpha) or not 0 <= alpha <= 1
            or not np.isfinite(p).all() or np.any((p < 0) | (p > 255))):
        raise ValueError('finite bounded canonical premultiplied color and alpha required')
    return p+(1-alpha)*background, None


def score_fold_pair(prefix_result, query, held, screen_xy):
    """Score three training-only predictions at one shared integer screen pixel.

    Both distinct endpoint source IDs must be excluded from the prefix. Their
    artwork must match. The raw observed contrast is I_query-I_held; each stage
    predicts P_query+(1-alpha_query)*B_query minus the held counterpart, using
    float64 arithmetic and the prefix's fresh common BGR precision. Residual
    means predicted difference minus observed difference. No grain prediction,
    residual restoration, clipping, or opacity truth is used.

    Missing stage/artwork/precision/support and occluded or censored endpoints
    produce explicit unavailable rows. Malformed contracts raise. Outside-canvas
    prediction is B only when that drawing explicitly declares outside_known.
    Source grouping, temporal independence and fit provenance beyond these local
    checks remain caller contracts; the reported hashes bind evaluated originals.
    In particular, physical premultiplication (P <= 255*alpha before independent
    float32 storage) remains the fitter's contract. Sampled values are checked
    for finite bounds here, not recertified or clipped into that physical set.
    """
    if (not isinstance(prefix_result, SourceFoldPrefix)
            or not isinstance(prefix_result.report, Mapping)
            or not isinstance(prefix_result.stages, Mapping)
            or prefix_result.report.get('schema') != 'fresh_source_fold_prefix_v1'):
        raise ValueError('a SourceFoldPrefix with its fresh-fold report is required')
    report = prefix_result.report
    training = _roster(report['training_source_ids'], 'training source IDs')
    excluded = _roster(report['excluded_source_ids'], 'excluded source IDs')
    if set(training) & set(excluded):
        raise ValueError('training and excluded source IDs overlap')
    screen = _integers(report['screen_shape'], 'screen shape', length=2, positive=True)
    local = _integers(report['local_shape'], 'local shape', length=2, positive=True)
    xy = _integers(screen_xy, 'screen xy', length=2)
    if not (0 <= xy[0] < screen[1] and 0 <= xy[1] < screen[0]):
        raise ValueError('the shared screen pixel must be in bounds')
    q = _endpoint(query, screen, local, xy, 'query')
    h = _endpoint(held, screen, local, xy, 'held')
    if (q['source_id'] == h['source_id'] or q['source_id'] not in excluded
            or h['source_id'] not in excluded):
        raise ValueError('both distinct endpoint IDs must belong to the excluded fold roster')
    if q['drawing_id'] != h['drawing_id']:
        raise ValueError('paired original endpoints must have the same artwork')
    identity = q['drawing_id']
    if identity not in (*report['drawing_ids'], *report['missing_drawing_ids']):
        raise ValueError('endpoint artwork is not declared by the fold')
    if any(not isinstance(value, Mapping) for value in prefix_result.stages.values()):
        raise ValueError('each stage must map artwork IDs to drawings')
    precision = _fold_precision(prefix_result, training)
    observed = np.asarray(q['original_bgr'])-np.asarray(h['original_bgr'])
    rows = {}
    for stage in STAGES:
        reasons = [*q['unavailable_reasons'], *h['unavailable_reasons']]
        drawings = prefix_result.stages.get(stage, {})
        if not drawings:
            reasons.append('missing_stage')
        if identity in report['missing_drawing_ids'] or (drawings and identity not in drawings):
            reasons.append('missing_artwork')
        if precision is None:
            reasons.append('missing_precision')
        predictions = {}
        if identity in drawings and precision is not None:
            for label, endpoint in (('query', q), ('held', h)):
                prediction, reason = _prediction(drawings[identity], endpoint, local, precision, label)
                predictions[label] = prediction
                if reason is not None:
                    reasons.append(reason)
        row = dict(available=not reasons, unavailable_reasons=reasons,
            predicted_query_bgr=None, predicted_held_bgr=None,
            predicted_difference_bgr=None, residual_bgr=None, quadratic_error=None)
        if not reasons:
            contrast = predictions['query']-predictions['held']
            residual = contrast-observed
            error = float(residual @ precision @ residual)
            if not np.isfinite(error) or error < 0:
                raise ValueError('fold contrast quadratic is not finite and nonnegative')
            row.update(predicted_query_bgr=predictions['query'].tolist(),
                predicted_held_bgr=predictions['held'].tolist(),
                predicted_difference_bgr=contrast.tolist(), residual_bgr=residual.tolist(),
                quadratic_error=error)
        rows[stage] = row
    count = sum(row['available'] for row in rows.values())
    return dict(schema='source_fold_original_contrast_v1',
        status='scored' if count else 'unavailable', prefix_status=report['status'],
        screen_xy=list(xy), endpoints=dict(query=q, held=h),
        source_observation_hashes=dict(query=observation_hash(query), held=observation_hash(held)),
        training_source_ids=list(training), excluded_source_ids=list(excluded),
        precision=precision.tolist() if precision is not None else None,
        observed_difference_bgr=observed.tolist(), stages=rows, available_stages=count,
        all_stages_available=count == len(STAGES),
        residual_definition='predicted_difference - observed_difference',
        semantics='raw original-frame contrast residual; not clean native reconstruction error',
        source_context_grouping_verified_here=False, upstream_source_bindings_verified_here=False,
        physical_premultiplication_verified_here=False,
        independent_sample_count=None, threshold_applied=False, winner_selected=False,
        grain_prediction_used=False, residual_restoration_used=False, originals_modified=False)
