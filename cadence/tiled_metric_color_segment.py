"""Halo-equivalent metric-color proposals over the frozen v11 prior."""
from copy import deepcopy
from dataclasses import asdict, replace
import math

import numpy as np

from .conditioned_drawing import ConditionedDrawingResult
from .inverse_drawing import _readonly
from .local_color_segment import LocalColorSegmentConfig
from .metric_color_segment import fit_metric_color_segment


FIELDS = ('premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio')
LOCAL_STATS = ('count', 'mean_b', 'mean_d', 'variance_b', 'variance_d', 'covariance', 'noise_energy_sum')


def _slice_evidence(conditioned, y0, y1, x0, x1):
    window = np.s_[y0:y1, x0:x1]
    def drawing(value):
        return replace(value, **{key: getattr(value, key)[window] for key in FIELDS}, outside_known=False)
    stats = dict(conditioned.stats)
    stats.update({key: stats[key][window] for key in LOCAL_STATS})
    stats['shape'] = (y1-y0, x1-x0)
    stats['pairs'] = [{key: value[y0:y1, x0:x1-1] for key, value in stats['pairs'][0].items()},
                      {key: value[y0:y1-1, x0:x1] for key, value in stats['pairs'][1].items()}]
    return replace(conditioned, baseline=drawing(conditioned.baseline), drawing=drawing(conditioned.drawing),
        stats=stats, state=conditioned.state[window], diagnostics={})


def fit_tiled_metric_color_segment(conditioned, config=None, *, tile_side=58, progress=None):
    """Emit only accepted local proposals, never the kernel's baseline fallback.

All local decisions use immutable globally accumulated source statistics. Tile
interiors are disjoint; a full configured-radius halo preserves donor geometry,
selection and row-major tie order. No tile may read previously emitted pixels.
"""
    settings = LocalColorSegmentConfig() if config is None else config
    if (not isinstance(conditioned, ConditionedDrawingResult) or not isinstance(settings, LocalColorSegmentConfig)
            or isinstance(tile_side, (bool, np.bool_)) or not isinstance(tile_side, (int, np.integer))
            or tile_side < 1 or tile_side+2*settings.radius > math.isqrt(settings.maximum_pixels)
            or (progress is not None and not callable(progress))):
        raise ValueError('bounded interior plus complete donor halo and frozen conditioned evidence required')
    if not conditioned.stats['noise_energy_sum'].any():
        return conditioned
    shape = conditioned.drawing.alpha.shape
    alpha, colors = conditioned.drawing.alpha.copy(), conditioned.drawing.premultiplied.copy()
    state = conditioned.state.copy()
    accepted, reasons = np.zeros(shape, bool), np.zeros(shape, np.uint8)
    donors = np.zeros(shape, bool)
    radius_names = ('donor_metric_radius', 'donor_box_metric_radius', 'donor_selected_metric_radius')
    donor_radii = {key: np.full(shape, np.nan) for key in radius_names}
    intervals, ceilings, emitted_costs = np.full((*shape, 2), np.nan), np.full(shape, np.nan), np.full(shape, np.nan)
    records, reason_codes, tiles = [], None, 0
    for y in range(0, shape[0], tile_side):
        for x in range(0, shape[1], tile_side):
            ey, ex = min(y+tile_side, shape[0]), min(x+tile_side, shape[1])
            y0, x0 = max(0, y-settings.radius), max(0, x-settings.radius)
            y1, x1 = min(shape[0], ey+settings.radius), min(shape[1], ex+settings.radius)
            tile = _slice_evidence(conditioned, y0, y1, x0, x1)
            result = fit_metric_color_segment(tile, settings)
            inner, output = np.s_[y-y0:ey-y0, x-x0:ex-x0], np.s_[y:ey, x:ex]
            if not result.diagnostics:
                reasons[output] = np.where(tile.baseline.supported[inner], 11, 0)
                tiles += 1
                continue
            codes = result.report['reason_codes']
            if reason_codes is not None and codes != reason_codes:
                raise ValueError('local kernel changed reason semantics across tiles')
            reason_codes = codes
            chosen = result.diagnostics['reasons'][inner] == codes['accepted']
            alpha[output][chosen] = result.drawing.alpha[inner][chosen]
            colors[output][chosen] = result.drawing.premultiplied[inner][chosen]
            accepted[output] = chosen
            state[output][chosen] = 3
            reasons[output] = result.diagnostics['reasons'][inner]
            intervals[output] = result.diagnostics['alpha_interval'][inner]
            ceilings[output] = result.diagnostics['source_ceiling'][inner]
            emitted_costs[output] = result.diagnostics['emitted_source_cost'][inner]
            donors[output] = result.diagnostics['donor'][inner]
            for key in radius_names:
                donor_radii[key][output] = result.diagnostics[key][inner]
            width = x1-x0
            def global_index(index):
                return (int(index)//width+y0)*shape[1]+int(index)%width+x0
            for record in result.report['accepted']:
                ly, lx = divmod(record['index'], width)
                if not (y-y0 <= ly < ey-y0 and x-x0 <= lx < ex-x0):
                    continue
                records.append(dict(record, index=global_index(record['index']),
                    donors=[global_index(index) for index in record['donors']],
                    bridge=None if record['bridge'] is None else global_index(record['bridge'])))
            tiles += 1
            if progress is not None:
                progress(dict(tiles=tiles, interior_xywh=[x, y, ex-x, ey-y], accepted_pixels=int(accepted.sum())))
    if not np.all(state[accepted] == 3) or not np.array_equal(state[~accepted], conditioned.state[~accepted]):
        raise RuntimeError('accepted states differ from emitted recipient domain')
    if np.any(emitted_costs[accepted] > ceilings[accepted]):
        raise RuntimeError('accepted stored pixel exceeds its source-cost cap')
    if (not np.array_equal(alpha[~accepted], conditioned.drawing.alpha[~accepted])
            or not np.array_equal(colors[~accepted], conditioned.drawing.premultiplied[~accepted])):
        raise RuntimeError('abstention changed a preserved current-prior pixel')
    changed = (alpha != conditioned.drawing.alpha) | np.any(colors != conditioned.drawing.premultiplied, axis=-1)
    reason_codes = dict(reason_codes or {'unsupported': 0}, zero_noise_bypass=11)
    summary = dict(donor_uncertainty_geometry='intersection of source-metric ball and original color box', config=asdict(settings), tile_side=int(tile_side), halo=settings.radius, tiles=tiles,
        accepted_pixels=int(accepted.sum()), changed_pixels=int(changed.sum()), accepted=records,
        reason_codes=reason_codes, reason_counts={key: int((reasons == value).sum()) for key, value in reason_codes.items()},
        metric_tighter_donors=int(np.count_nonzero(donors &
            (donor_radii['donor_metric_radius'] < donor_radii['donor_box_metric_radius']))),
        source_statistics_recomputed=False, tile_updates_used_as_donors=False,
        abstentions_byte_exact_to_incoming_prior=True, original_support_count_information_preserved=True,
        local_palette_membership_is_assumed=True, alpha_averaged=False,
        source_caps_apply_to='accepted stored proposals only; unchanged incoming prior may have its own different cap',
        numerical_scope='independent constrained local profiles, not a global image optimum',
        limitation='An unrepresented palette can receive a wrong narrow within-palette interval.')
    report = deepcopy(conditioned.report)
    report['tiled_local_color_segment'] = summary
    report['state_codes'] = dict(report.get('state_codes', {}), local_color_segment=3)
    drawing_report = deepcopy(conditioned.drawing.report)
    drawing_report['tiled_local_color_segment'] = deepcopy(summary)
    drawing = replace(conditioned.drawing, alpha=_readonly(alpha), premultiplied=_readonly(colors), report=drawing_report)
    diagnostics = dict(conditioned.diagnostics)
    diagnostics.update({key: _readonly(value) for key, value in dict(state=state,
        color_segment_accepted=accepted, color_segment_reasons=reasons,
        color_segment_alpha_interval=intervals, color_segment_source_ceiling=ceilings,
        color_segment_emitted_source_cost=emitted_costs, color_segment_changed=changed).items()})
    diagnostics.update({key: _readonly(value) for key, value in donor_radii.items()})
    diagnostics['color_segment_donor'] = _readonly(donors)
    return replace(conditioned, drawing=drawing, state=_readonly(state), diagnostics=diagnostics, report=report)
