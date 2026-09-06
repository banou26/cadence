"""Audit rejecting layered corrections that depend on unobserved backgrounds.

This is an explicit source-hold fallback, not background reconstruction. The
probe leaves the renderer unchanged and measures both prevented corruption and
motion lost by rejecting a correction.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.camera import CameraPath
from cadence.layers import LayeredRenderer, warp_image, warp_validity
from probes.probe_temporal_plate import _metrics, _save_panel, native_witness_metrics, synthetic_fixture
from tools.layered import load_frames, output16, preview


def reject_unobserved_correction(source, rendered, inferred, transform, *,
                                 trusted_background=None, feather=0):
    """Keep corrections only where both background operands are observed.

``inferred`` marks background values not obtained from source observations.
The transformed operand requires a complete cubic footprint. Optional trust
further rejects known uncertain observations; absence of such a label does not
prove the observation is a true background sample. Feathering only shrinks the
accepted correction inward, never grants weight to an unobserved footprint.
"""
    source, rendered, inferred = np.asarray(source), np.asarray(rendered), np.asarray(inferred)
    if (source.shape != rendered.shape or source.ndim != 3 or source.shape[-1] != 3
            or inferred.shape != source.shape[:2] or inferred.dtype != np.bool_
            or not np.isfinite(source).all() or not np.isfinite(rendered).all()):
        raise ValueError('finite source/rendered images and a matching boolean inferred map are required')
    if not np.isfinite(feather) or feather < 0:
        raise ValueError('feather must be finite and nonnegative')
    observed = ~inferred
    if trusted_background is not None:
        trusted_background = np.asarray(trusted_background)
        if trusted_background.shape != inferred.shape or trusted_background.dtype != np.bool_:
            raise ValueError('trusted background must be a matching boolean map')
        observed &= trusted_background
    trusted = observed & warp_validity(observed, transform)
    if feather:
        weight = np.minimum(distance_transform_edt(trusted) / feather, 1).astype(np.float32)
        candidate = source + weight[..., None] * (rendered - source)
    else:
        weight = trusted.astype(np.float32)
        candidate = np.where(trusted[..., None], rendered, source)
    correction = np.abs(rendered - source).max(axis=2)
    changed = correction > .1
    return candidate, weight, dict(
        full_weight_pixels=int((weight == 1).sum()),
        held_pixels=int((weight == 0).sum()), partial_weight_pixels=int(((weight > 0) & (weight < 1)).sum()),
        rejected_visible_correction_pixels=int(((weight < 1) & changed).sum()),
        rejected_correction_mae=float((np.abs(rendered - source) * (1 - weight[..., None])).mean()),
        feather=feather, warning='Rejected corrections hold source RGB and therefore may freeze real motion.')


def donor_trust(renderer, index, unknown):
    """Reject known SCREEN/unknown donor footprints without inventing WORLD labels.

This uses the supplied semantic labels and each background sample's actual
donor. An unlabelled contaminant remains possible and is not certified clean.
"""
    layer = renderer.prepare(index)
    unknown = np.asarray(unknown)
    if unknown.dtype != np.bool_ or unknown.shape != renderer.masks.shape:
        raise ValueError('unknown labels must be boolean with renderer source geometry')
    result = np.zeros(layer.inferred.shape, bool)
    for donor in np.unique(layer.donor):
        if donor < 0:
            continue
        clean = ~(renderer.masks[donor] | unknown[donor])
        if donor == index:
            valid = clean
        else:
            transform = renderer.camera.matrices[index] @ np.linalg.inv(renderer.camera.matrices[donor])
            valid = warp_validity(clean, transform)
        result |= (layer.donor == donor) & valid
    return result & ~layer.inferred


def background_consensus(renderer, index, unknown, *, required=2, mean_limit=2, max_limit=6):
    """Require independent observed colors agreeing with each background value.

Votes cannot come from that value's own donor and must have complete clean
cubic footprints. Agreement is measured on low-pass RGB patches to tolerate
grain. Repeated or flat contaminating layers can still agree; this is evidence,
not proof that the sample is background. Missing agreement remains untrusted.
"""
    layer = renderer.prepare(index)
    if required < 1 or mean_limit <= 0 or max_limit <= 0:
        raise ValueError('positive consensus counts and error limits are required')
    unknown = np.asarray(unknown)
    if unknown.dtype != np.bool_ or unknown.shape != renderer.masks.shape:
        raise ValueError('unknown labels must be boolean with renderer source geometry')
    reference = cv2.GaussianBlur(layer.background, (0, 0), 1)
    votes = np.zeros(layer.inferred.shape, np.uint16)
    rows = []
    for j, image in enumerate(renderer.frames):
        clean = ~(renderer.masks[j] | unknown[j])
        transform = renderer.camera.matrices[index] @ np.linalg.inv(renderer.camera.matrices[j])
        clean = warp_validity(clean, transform) & (layer.donor != j)
        candidate = warp_image(cv2.GaussianBlur(image, (0, 0), 1), transform)
        error = np.mean(np.abs(candidate - reference), axis=2)
        agree = clean & (cv2.blur(error, (5, 5)) <= mean_limit)
        agree &= cv2.dilate(error, np.ones((5, 5), np.uint8)) <= max_limit
        votes += agree.astype(np.uint8)
        rows.append(dict(source_index=j, agreement_pixels=int(agree.sum())))
    trust = ~layer.inferred & (votes >= required)
    return trust, votes, dict(required_other_observations=required, mean_limit=mean_limit,
                              max_limit=max_limit, smooth_sigma=1, patch_size=5,
                              trusted_pixels=int(trust.sum()), observations=rows)


def run_native(args):
    """Replay default native outputs exactly and save every gated comparison."""
    with np.load(args.masks) as cached:
        masks = cached['masks']
        unknown = cached['unknown']
        matrices = cached['camera']
        indices = cached['source_indices']
    if not np.array_equal(indices, np.arange(len(indices))):
        raise ValueError('this probe requires complete contiguous sources from zero')
    manifest = []
    frames, _ = load_frames(args.shot, limit=len(indices), manifest=manifest)
    if masks.dtype != np.bool_ or masks.shape != frames.shape[:3]:
        raise ValueError('native masks must match every source frame')
    renderer = LayeredRenderer(frames, CameraPath.from_matrices(matrices), screen_masks=masks)
    baseline_report = json.loads((args.baseline / 'report.json').read_text())
    if (manifest != baseline_report['source_manifest'][:len(frames)]
            or baseline_report['candidate_npz_sha256'] != hashlib.sha256(args.masks.read_bytes()).hexdigest()):
        raise ValueError('source/mask provenance differs from reference render')
    report = dict(status='experimental-unaccepted', source_manifest=manifest,
                   masks_sha256=hashlib.sha256(args.masks.read_bytes()).hexdigest(),
                   inference_uses_manual_regions=False, frames=[])
    for output_index in args.outputs:
        time = output_index * 400 / 1001
        index = int(np.floor(time))
        if index + 2 >= len(frames):
            raise ValueError('two subsequent observations are required for witness controls')
        baseline = renderer.render(time)
        layer = renderer.prepare(index)
        reference = cv2.imread(str(args.baseline / f'candidate-{output_index:05d}.png'), cv2.IMREAD_UNCHANGED)
        if reference is None or not np.array_equal(output16(baseline), reference):
            raise ValueError(f'default renderer replay differs from native reference {output_index}')
        transform = renderer.camera.at(time) @ np.linalg.inv(matrices[index])
        observed, observed_weight, observed_info = reject_unobserved_correction(
            frames[index], baseline, layer.inferred, transform)
        trust = donor_trust(renderer, index, unknown)
        checked, checked_weight, checked_info = reject_unobserved_correction(
            frames[index], baseline, layer.inferred, transform, trusted_background=trust)
        feathered, feather_weight, feather_info = reject_unobserved_correction(
            frames[index], baseline, layer.inferred, transform, trusted_background=trust, feather=4)
        consensus_trust, consensus_votes, consensus_info = background_consensus(renderer, index, unknown)
        consensus, consensus_weight, consensus_gate_info = reject_unobserved_correction(
            frames[index], baseline, layer.inferred, transform, trusted_background=consensus_trust)
        consensus_gate_info['background_consensus'] = consensus_info
        row = dict(output_index=output_index, source_index=index, source_time=time,
                    default_replay_rgb16_exact=True, inferred_background_pixels=int(layer.inferred.sum()),
                    source_unknown_pixels=int(unknown[index].sum()),
                    observed_background_pixels=int((~layer.inferred).sum()),
                    trusted_donor_background_pixels=int(trust.sum()),
                    arms={})
        for name, image, weight, details in [
                ('default', baseline, np.ones_like(observed_weight), {}),
                ('observed', observed, observed_weight, observed_info),
                ('checked', checked, checked_weight, checked_info),
                ('feathered', feathered, feather_weight, feather_info),
                ('consensus', consensus, consensus_weight, consensus_gate_info)]:
            details['witness_controls'] = native_witness_metrics(
                frames[index:index + 3], matrices[index:index + 3], image, transform)
            row['arms'][name] = details
            cv2.imwrite(str(args.out / f'{name}-{output_index:05d}.png'), output16(image))
            if name != 'default':
                cv2.imwrite(str(args.out / f'{name}-weight-{output_index:05d}.png'),
                            np.rint(weight * 65535).astype(np.uint16))
        cv2.imwrite(str(args.out / f'alpha-source-{index:05d}.png'),
                    np.rint(layer.alpha * 65535).astype(np.uint16))
        cv2.imwrite(str(args.out / f'inferred-source-{index:05d}.png'), layer.inferred.astype(np.uint8) * 255)
        cv2.imwrite(str(args.out / f'background-source-{index:05d}.png'), output16(layer.background))
        np.savez_compressed(args.out / f'stages-source-{index:05d}.npz',
                            alpha=layer.alpha, background=layer.background, inferred=layer.inferred,
                            donor=layer.donor, trusted_donors=trust, consensus_votes=consensus_votes,
                            consensus_trust=consensus_trust)
        _save_panel(args.out / f'comparison-{output_index:05d}.png',
                    [frames[index], baseline, observed, checked, feathered],
                    ['Source', 'Default masks-only', 'Observed operands only',
                     'Also reject unknown donors', 'Inward feather 4px'], width=480)
        _save_panel(args.out / f'consensus-comparison-{output_index:05d}.png',
                    [frames[index], baseline, consensus],
                    ['Source', 'Default masks-only', 'Two-observation background agreement'], width=640)
        report['frames'].append(row)
        print(json.dumps(row), flush=True)
    report['layer_diagnostics'] = renderer.diagnostics
    report['conclusion'] = 'Not accepted without inspecting motion loss and residual contour defects.'
    return report


def run_synthetic(out):
    """Measure the true moving background lost under a held additive glow."""
    frames, shifts, observed, _ = synthetic_fixture()
    masks = np.zeros(frames.shape[:3], bool)
    renderer = LayeredRenderer(frames, CameraPath.from_positions(shifts), masks)
    time = .4
    truth = observed(shifts[1] * time)
    baseline = renderer.render(time)
    layer = renderer.prepare(0)
    trust, _, confidence = background_consensus(renderer, 0, masks)
    candidate, _, gate = reject_unobserved_correction(
        frames[0], baseline, layer.inferred, renderer.camera.at(time), trusted_background=trust)
    _save_panel(out / 'synthetic-additive-consensus.png', [truth, baseline, candidate],
                ['Known moving BG + held glow', 'Entire composite moved', 'Consensus rejection'], width=512)
    return dict(name='held-additive-glow-known-truth', baseline_error=_metrics(baseline, truth),
                consensus_error=_metrics(candidate, truth), source_hold_error=_metrics(frames[0], truth),
                background_consensus=confidence, correction_gate=gate,
                caveat='Source-holding glow pixels also holds the true background beneath the glow.')


def main():
    """Run the isolated observation-only fallback without modifying renderer code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=Path('work/shots/street-busy'))
    parser.add_argument('--masks', type=Path, default=Path('work/shot-masks/street0-11-joint-v1/masks.npz'))
    parser.add_argument('--baseline', type=Path, default=Path('work/shot-renders/street0-11-joint-v1'))
    parser.add_argument('--out', type=Path, default=Path('work/observed-only/street0-11-joint-v1'))
    parser.add_argument('--outputs', type=int, nargs='+', default=[2, 4, 7])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'report.json').write_text(json.dumps(dict(status='running')) + '\n')
    report = run_native(args)
    report['synthetic'] = run_synthetic(args.out)
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(args.out / 'report.json')


if __name__ == '__main__':
    main()
