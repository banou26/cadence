#!/usr/bin/env python3
"""A/B component motion veto on cached semantic masks and independent fixture truth.

Inference uses source frames and the original estimated camera only. Ground truth
is consulted after mask filtering, solely for error and removal measurements.
Filtering a cached union is a narrow A/B, not a rerun of proposal selection.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cadence.camera import CameraPath
from cadence.layers import LayeredRenderer
from cadence.segmentation import _evidence
from cadence.semantic import filter_world_components, infer_screen_masks
from eval.layered_fixture import FixtureConfig, LayeredFixture, evaluate_outputs
from probes.eval_semantic import aggregate, fixture_rows


def main():
    """Save cached-mask A/B metrics, exact source2 target, and removal diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cached', type=Path, default=Path('work/semantic-evaluation/pilot/fixture-seed17'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--verify-source2', action='store_true', help='also rerun actual SAM proposals for source2')
    args = parser.parse_args()
    report = json.loads((args.cached / 'report.json').read_text())
    fixture = LayeredFixture(FixtureConfig(**report['config']))
    source = fixture.source_frames.astype(np.float32) / 257
    with np.load(args.cached / 'source-analysis.npz') as saved:
        shape = tuple(saved['mask_shape'])
        masks = np.unpackbits(saved['sam_masks'], axis=-1)[..., :shape[-1]].astype(bool)
        camera = CameraPath(saved['camera'])
    with np.load(args.cached / 'outputs.npz') as saved:
        cached_before = saved['sam_large']
        classical = saved['classical']
        np.testing.assert_array_equal(saved['output_times'], fixture.output_times)
    filtered = masks.copy()
    diagnostics = []
    for index in range(len(source)):
        score, _, _ = _evidence(source, camera.matrices, index, 3)
        filtered[index], row = filter_world_components(masks[index], score)
        removed = masks[index] & ~filtered[index]
        truth = fixture.render(float(index))
        row.update(source_index=index, removed_true_opaque_screen=int((removed & (truth.screen_alpha > .999)).sum()),
                   removed_true_mixed_screen=int((removed & (truth.screen_alpha > 0) & (truth.screen_alpha <= .999)).sum()),
                   removed_true_world=int((removed & (truth.world_alpha > .999) & (truth.screen_alpha < .001)).sum()))
        diagnostics.append(row)
    before_renderer = LayeredRenderer(source, camera, masks)
    after_renderer = LayeredRenderer(source, camera, filtered)
    before = np.stack([before_renderer.render(float(t)) for t in fixture.output_times])
    after = np.stack([after_renderer.render(float(t)) for t in fixture.output_times])
    cached_difference = float(np.max(np.abs(before - cached_before)))
    if cached_difference > 1e-5:
        raise RuntimeError(f'current unfiltered renderer differs from frozen cache: {cached_difference}')
    metrics = {name: evaluate_outputs(fixture, values, source_outputs=source)
               for name, values in dict(before=before, after=after, classical=classical).items()}
    strict = aggregate(fixture_rows(fixture, dict(before=before, after=after, classical=classical)))
    transitions = {scope: {str(threshold): dict(new=0, removed=0) for threshold in (3, 10, 25)}
                   for scope in ('all', 'boundary', 'screen', 'world')}
    for i, timestamp in enumerate(fixture.output_times):
        if abs(timestamp - round(timestamp)) < 1e-8:
            continue
        truth = fixture.render(float(timestamp))
        wanted = truth.image.astype(np.float32) / 257
        old_error, new_error = np.abs(before[i] - wanted).mean(axis=2), np.abs(after[i] - wanted).mean(axis=2)
        regions = dict(all=np.ones(old_error.shape, bool), boundary=truth.boundary_mask,
                       screen=truth.screen_alpha > .999,
                       world=(truth.world_alpha > .999) & (truth.screen_alpha < .001))
        for scope, region in regions.items():
            for threshold in (3, 10, 25):
                row = transitions[scope][str(threshold)]
                row['new'] += int((region & (new_error > threshold) & (old_error <= threshold)).sum())
                row['removed'] += int((region & (old_error > threshold) & (new_error <= threshold)).sum())
    target_time, target_xy = 2.4, [111, 125]
    target_index = int(np.argmin(abs(fixture.output_times - target_time)))
    wanted = fixture.render(target_time).image.astype(np.float32) / 257
    x, y = target_xy
    target = dict(time=target_time, xy=target_xy,
                  before_error=float(np.abs(before[target_index, y, x] - wanted[y, x]).mean()),
                  after_error=float(np.abs(after[target_index, y, x] - wanted[y, x]).mean()),
                  before_alpha=float(before_renderer.prepare(2).alpha[y, x]),
                  after_alpha=float(after_renderer.prepare(2).alpha[y, x]),
                  removed_source_pixels=int((masks[2] & ~filtered[2]).sum()))
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / 'outputs.npz', before=before, after=after, classical=classical,
                        filtered_masks=np.packbits(filtered, axis=-1), mask_shape=filtered.shape,
                        output_times=fixture.output_times)
    panels = []
    for name, image in (('Truth', wanted), ('Before', before[target_index]), ('After', after[target_index])):
        crop = np.rint(image[y - 15:y + 16, x - 15:x + 16]).astype(np.uint8)
        crop = cv2.resize(crop, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
        panel = np.zeros((crop.shape[0] + 25, crop.shape[1], 3), np.uint8)
        panel[25:] = crop
        cv2.putText(panel, name, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (240, 240, 240), 1)
        panels.append(panel)
    cv2.imwrite(str(args.out / 'target-comparison.png'), np.hstack(panels))
    summary = dict(protocol=__doc__, cached=str(args.cached), cached_before_max_difference=cached_difference,
                   filter_sha256=hashlib.sha256((ROOT / 'cadence/semantic.py').read_bytes()).hexdigest(),
                   target=target, independent_scores=metrics, strict_arms=strict,
                   tail_transitions_vs_before=transitions, components=diagnostics,
                   removed_pixels=sum(row['removed_pixels'] for row in diagnostics),
                   removed_true_opaque_screen=sum(row['removed_true_opaque_screen'] for row in diagnostics),
                   removed_true_mixed_screen=sum(row['removed_true_mixed_screen'] for row in diagnostics),
                   source_identity_max=max(float(abs(after_renderer.render(float(i)) - source[i]).max())
                                           for i in range(len(source))))
    if args.verify_source2:
        model = report['model']
        actual, rows = infer_screen_masks(source, camera, model['checkpoint'], model['config'],
                                          repo=model['repo'], max_prompts=model['max_prompts'],
                                          max_width=model['analysis_width'], frame_indices=[2])
        verification = dict(cached_filtered_xor_pixels=int((actual[0] != filtered[2]).sum()),
                            selected_proposals=rows[0]['selected_proposals'],
                            selected_component_removals=[rows[0]['proposals'][i]['component_filter']
                                                        for i in rows[0]['selected_proposals']])
        summary['actual_source2_inference'] = verification
        (args.out / 'source2-inference.json').write_text(json.dumps(rows[0], indent=2) + '\n')
        print('source2 actual inference', json.dumps(verification), flush=True)
    (args.out / 'report.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({key: summary[key] for key in ('target', 'removed_pixels', 'removed_true_opaque_screen',
                                                   'removed_true_mixed_screen', 'tail_transitions_vs_before')}, indent=2), flush=True)
    print(json.dumps({name: {key: scores[key] for key in ('all_mae', 'boundary_mae', 'world_foreground_mae',
                                                          'screen_foreground_mae')}
                      for name, scores in metrics.items()}, indent=2), flush=True)


if __name__ == '__main__':
    main()
