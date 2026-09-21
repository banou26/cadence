"""Conditional observed background support, separate from dirty-plate replacement."""
import argparse
import json
from pathlib import Path
import warnings

import cv2
import numpy as np

from compare_layers import manifest, require, review_outputs
from render_source_plate_context import authenticated_candidate
from result_paths import RESULT_ROOT, validate_result_directory
from support_diagnostic import digest, picture, verify


def choose_stable_clear(samples, clear, frames):
    samples, clear, frames = np.asarray(samples), np.asarray(clear), np.asarray(frames)
    require(samples.ndim == 3 and samples.shape[-1] == 3 and np.isfinite(samples).all()
            and np.all((samples >= 0) & (samples <= 255)) and clear.dtype == bool
            and clear.shape == samples.shape[:2] and frames.shape == (len(samples),)
            and np.issubdtype(frames.dtype, np.integer) and (np.diff(frames) > 0).all(),
            'finite source code samples, matching clear votes, and distinct increasing frame IDs required')
    count = clear.sum(axis=0).astype(np.int32)
    first = np.min(np.where(clear, frames[:, None], np.iinfo(np.int64).max), axis=0)
    last = np.max(np.where(clear, frames[:, None], -1), axis=0)
    span = np.where(count > 0, last - first, 0)
    low = np.min(np.where(clear[..., None], samples, np.inf), axis=0)
    high = np.max(np.where(clear[..., None], samples, -np.inf), axis=0)
    spread = (high - low).max(axis=1)
    stable = (count >= 4) & (span >= 18) & (spread <= 12.)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        center = np.nanmedian(np.where(clear[..., None], samples, np.nan), axis=0)
    gap = np.abs(samples - center[None]).max(axis=2)
    chosen = np.argmin(np.where(clear, gap, np.inf), axis=0).astype(np.int32)
    chosen[~stable] = -1
    return dict(stable=stable, chosen_slot=chosen, clear_count=count, clear_span=span, spread=spread)


def run(layers=RESULT_ROOT / 'aligned', output=RESULT_ROOT / 'diagnostics'):
    layers = Path(layers).resolve()
    output = validate_result_directory(output)
    require(output.is_dir() and output != layers, 'existing separate diagnostics directory required')
    _, _, _, _, bindings = manifest(layers)
    candidate, receipt, bindings = authenticated_candidate(output, bindings)
    evidence_path = output / 'source-edge-context-plate-evidence.npz'
    require(receipt['output_bindings'].get(str(evidence_path)) == digest(evidence_path), 'source evidence binding differs')
    bindings[str(evidence_path)] = digest(evidence_path)
    for name in ('source_clear_support.py', 'test_source_clear_support.py', 'render_source_plate_context.py',
                 'compare_layers.py', 'layer_files.py', 'support_diagnostic.py', 'result_paths.py'):
        path = Path(__file__).with_name(name).resolve()
        bindings[str(path)] = digest(path)
    outputs = review_outputs(output, ('source-clear-support.png', 'source-clear-support.npz',
                                      'source-clear-support.json'), bindings)
    verify(bindings)
    outputs['source-clear-support.json'].unlink(missing_ok=True)
    shape = picture(candidate, 4).shape[:2]
    support = np.zeros((*shape, 4), np.uint16)
    with np.load(evidence_path, allow_pickle=False) as evidence:
        pool, frames = evidence['pool_yx'], evidence['selected_frames']
        clear, samples = evidence['clear'], evidence['samples_codes']
        prior, old_chosen = evidence['accepted'], evidence['chosen_slot']
        require(pool.shape == (samples.shape[1], 2) and np.issubdtype(pool.dtype, np.integer)
                and prior.dtype == bool and prior.shape == old_chosen.shape == (len(pool),),
                'matching source evidence population required')
        ys, xs = pool.T
        require(np.all((ys >= 0) & (xs >= 0) & (ys < shape[0]) & (xs < shape[1]))
                and len(np.unique(ys * shape[1] + xs)) == len(pool), 'distinct in-atlas source coordinates required')
        require(frames.tolist() == receipt['selected_frames'], 'selected original roster differs')
        arrays = dict(stable=np.zeros(len(pool), bool), chosen_slot=np.full(len(pool), -1, np.int32),
            chosen_frame=np.full(len(pool), -1, np.int32), clear_count=np.zeros(len(pool), np.int32),
            clear_span=np.zeros(len(pool), np.int64), spread=np.full(len(pool), -np.inf, np.float32))
        exact_old = 0
        for start in range(0, len(pool), 2048):
            stop = min(len(pool), start + 2048)
            batch = choose_stable_clear(samples[:, start:stop], clear[:, start:stop], frames)
            old = prior[start:stop]
            require(not (old & ~batch['stable']).any(), 'prior accepted observations must remain supported')
            require(np.array_equal(batch['chosen_slot'][old], old_chosen[start:stop][old]),
                    'prior accepted observed sample selection changed')
            for name, values in batch.items():
                arrays[name][start:stop] = values
            local = np.flatnonzero(batch['stable'])
            slots = batch['chosen_slot'][local]
            chosen_rgb = np.rint(samples[slots, local + start] * 257.).astype(np.uint16)
            support[ys[local + start], xs[local + start], :3] = chosen_rgb
            support[ys[local + start], xs[local + start], 3] = 65535
            arrays['chosen_frame'][local + start] = frames[slots]
            old_indices = np.flatnonzero(old) + start
            old_rgb = np.rint(samples[old_chosen[old_indices], old_indices] * 257.).astype(np.uint16)
            require(np.array_equal(support[ys[old_indices], xs[old_indices], :3], old_rgb),
                    'previous accepted observed RGB changed')
            exact_old += len(old_indices)
        require(np.array_equal(arrays['clear_count'], evidence['clear_count'])
                and np.array_equal(arrays['clear_span'], evidence['clear_span'])
                and np.array_equal(arrays['spread'], evidence['spread']), 'stable-clear eligibility statistics changed')
    verify(bindings)
    require(cv2.imwrite(str(outputs['source-clear-support.png']), support), 'could not write observed support')
    require(np.array_equal(picture(outputs['source-clear-support.png'], 4), support), 'observed support did not roundtrip')
    np.savez_compressed(outputs['source-clear-support.npz'], pool_yx=pool, selected_frames=frames,
                        previously_accepted=prior, **arrays)
    report = dict(status='complete_conditional_source_clear_support', examined_atlas_pixels=len(pool),
        stable_clear_pixels=int(arrays['stable'].sum()), prior_accepted_pixels=int(prior.sum()),
        newly_supported_pixels=int((arrays['stable'] & ~prior).sum()), exact_prior_sample_matches=exact_old,
        selected_frames=frames.tolist(), atlas_shape=list(shape),
        thresholds=dict(minimum_clear_frames=4, minimum_clear_span=18, maximum_clear_range_codes=12.),
        source_rule='One registered original observation nearest the median of unchanged eligible clear votes. '
                    'The median chooses a source; it is never output RGB. Roundtrip16 conversion matches the prior producer.',
        scope=dict(conditional_background_evidence=True, background_ground_truth=False,
            clear_vote_eligibility_modified=False, covered_contradictions_required=False,
            legacy_plate_rgb_used=False, foreground_masks_modified=False, plate_modified=False, promoted=False,
            limitation='Exterior source anchors and inferred alpha remain fallible. Stable clear observations '
                       'support testing a background hypothesis; they do not authorize deleting matching foreground, '
                       'prove object ownership, or fill sites without source observations.'),
        input_bindings=bindings, output_bindings={str(outputs[name]): digest(outputs[name])
            for name in ('source-clear-support.png', 'source-clear-support.npz')})
    outputs['source-clear-support.json'].write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('stable_clear_pixels', 'prior_accepted_pixels',
                                                 'newly_supported_pixels', 'exact_prior_sample_matches')}), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layers', type=Path, default=RESULT_ROOT / 'aligned')
    parser.add_argument('--out', type=Path, default=RESULT_ROOT / 'diagnostics')
    args = parser.parse_args()
    run(args.layers, args.out)
