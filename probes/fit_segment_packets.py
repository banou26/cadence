"""Compile full source trajectories and store a restricted coefficient trial.

The covariance and fixed artwork are empirical model assumptions. No rendering
truth, output-error predicate, or previous trial acceptance label is used.
"""
import numpy as np

from probes.joint_screen_gls import ScreenNoiseModel
from probes.segment_screen_gls import SegmentAccumulator


def compile_packet(packet, noise, *, maximum_entries=2_000_000):
    """Compile the affected-screen objective, preserving inactive covered rows.

    ``packet`` is the complete output of ``extract_segment_sources``. Native
    drivers must bind/replay that source archive before calling this helper.
    The objective uses ideal code-unit linear composition on stored float32
    coefficients, not a certificate of the rounded native compositor.
    """
    if not isinstance(noise, ScreenNoiseModel):
        raise ValueError('one coherent source-time noise model required')
    arrays, keys = packet['arrays'], packet['variable_keys']
    n, t = arrays['variable_ids'].shape
    if t != noise.source_count or arrays['source_ids'].shape != (t,):
        raise ValueError('packet original times differ from noise model')
    if packet['report'].get('all_affected_screen_source_times_retained') is not True:
        raise ValueError('complete affected-screen original observations required')
    accumulator = SegmentAccumulator(len(keys), maximum_entries=maximum_entries)
    covered_rows = null_rows = 0
    for screen in range(n):
        visible, null = arrays['visible'][screen], arrays['known_null'][screen]
        if np.any(null & ~visible):
            raise ValueError('null rows must be visible')
        q, o = np.flatnonzero(visible & ~null), np.flatnonzero(null)
        if not len(q):
            continue
        pattern = noise.pattern(o, q)
        null_rgb = (arrays['original'][screen, o].astype(np.float64)
                    - arrays['background'][screen, o]).ravel()
        mean = noise.mean[pattern['query']]+pattern['gain']@(
            null_rgb-noise.mean[pattern['observed']])
        background = arrays['background'][screen, q].astype(np.float64)
        baseline = (arrays['fixed_premultiplied'][screen, q].astype(np.float64)
                    - arrays['fixed_alpha'][screen, q, None]*background)
        residual = arrays['original'][screen, q].astype(np.float64)-background-mean.reshape(-1, 3)-baseline
        delta = (arrays['delta_premultiplied'][screen, q]
                 - arrays['delta_alpha'][screen, q, None]*background)
        accumulator.add_block(arrays['variable_ids'][screen, q], delta, residual, pattern['precision'])
        covered_rows += len(q)
        null_rows += len(o)
    if covered_rows != packet['report']['counts']['visible_covered']:
        raise ValueError('compiled objective omitted covered original rows')
    result = accumulator.finish()
    result.report.update(covered_original_rows=covered_rows, certified_null_rows=null_rows,
        source_packet_report=packet['report'], conditional_precision_patterns=noise.cached_pattern_count,
        composition_model='ideal code-unit linear equations on stored float32 coefficients',
        inactive_covered_coefficients_are_frozen_estimates_not_known_grain=True,
        native_rounding_or_quality_certificate=False)
    return result


def blend_segment_coefficients(base, proposal, variable_keys, weights):
    """Change selected coefficients only, with byte-exact copies at either endpoint.

    Interior weights use float64 weighted sums and one float32 storage step.
    A native audit must test the resulting pixels; the scalar model's floating
    normal equations do not certify these stored outputs.
    """
    keys = tuple(tuple(key) for key in variable_keys)
    weights = np.asarray(weights)
    if (weights.dtype.kind not in 'fiu' or weights.shape != (len(keys),)
            or not np.isfinite(weights).all() or np.any(weights < 0) or np.any(weights > 1)
            or len(set(keys)) != len(keys) or set(base) != set(proposal)):
        raise ValueError('unique selected coordinates and finite unit-interval weights required')
    for key in keys:
        if (len(key) != 3 or key[0] not in base
                or any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
                       or value < 0 for value in key[1:])):
            raise ValueError('valid distinct artwork and canonical coordinates required')
        shape = base[key[0]]['alpha'].shape
        if key[1] >= shape[0] or key[2] >= shape[1] or not base[key[0]]['supported'][key[1:]]:
            raise ValueError('selected canonical coordinate must have original support')
    result = {identity: dict(row) for identity, row in base.items()}
    for identity in base:
        indices = [index for index, key in enumerate(keys) if key[0] == identity and weights[index] != 0]
        if not indices:
            continue
        y = np.asarray([keys[index][1] for index in indices])
        x = np.asarray([keys[index][2] for index in indices])
        selected_weights = weights[indices].astype(np.float64)
        for name in ('premultiplied', 'alpha'):
            old, new = base[identity][name], proposal[identity][name]
            if (old.dtype != np.float32 or new.dtype != np.float32 or old.shape != new.shape
                    or not np.isfinite(old).all() or not np.isfinite(new).all()):
                raise ValueError('matching finite float32 coefficient endpoints required')
            weight = selected_weights[:, None] if name == 'premultiplied' else selected_weights
            mixed = ((1-weight)*old[y, x].astype(np.float64)+weight*new[y, x].astype(np.float64)).astype(np.float32)
            at_proposal = selected_weights == 1
            mixed[at_proposal] = new[y[at_proposal], x[at_proposal]]
            target = old.copy()
            target[y, x] = mixed
            result[identity][name] = target
    return result
