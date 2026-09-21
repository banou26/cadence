"""Diagnostic source-to-source background proposals; no median or invented fill.

Distant source views agree in connected non-ink regions reaching uncontested
background. A proposed missing pixel also needs temporal contradiction, so an
unchanging repeated drawing is not enough. This is evidence, not ground truth.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

import extract
import reconstruct


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def anchored_pair(a, b, valid, here, lines_a, lines_b, minimum=300, outside_share=.25, tolerance=6.):
    """Return flat and adjacent-ink votes plus raw matches, without a plate-color oracle."""
    matches = valid & (np.abs(a-b).max(axis=2) <= tolerance)
    lines = lines_a | lines_b
    count, regions = cv2.connectedComponents((matches & ~lines).astype(np.uint8), connectivity=4)
    sizes = np.bincount(regions.ravel(), minlength=count)
    outside = np.bincount(regions.ravel(), weights=(~here).ravel(), minlength=count)
    anchored = (outside >= minimum) & (outside >= outside_share*np.maximum(sizes, 1))
    anchored[0] = False
    flat = anchored[regions] & ~lines
    ink = lines & matches & extract.nearest_verdict(regions, anchored, lines)
    return flat & here, (flat | ink) & here, matches


def proposal_mask(missing, frame_votes, contradiction, minimum_views):
    counts = np.count_nonzero(frame_votes, axis=0).astype(np.int16)
    return missing & contradiction & (counts >= minimum_views), counts


def run(shot, layers, output, stride=12, minimum_gap=36, minimum_views=4):
    shot, layers, output = Path(shot).resolve(), Path(layers).resolve(), Path(output).absolute()
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(layers):
        raise ValueError('fresh output directory outside the layer extraction required')
    if min(stride, minimum_gap, minimum_views) < 1:
        raise ValueError('positive stride, temporal gap and support count required')
    manifest_path = layers/'layers.json'
    manifest = json.loads(manifest_path.read_bytes())
    frame_paths = sorted(shot.glob('f*.png'))
    if len(frame_paths) != manifest['frames'] or shot.name != manifest['shot']:
        raise ValueError('shot and extraction differ')
    evidence_path = layers/'plate-evidence.npz'
    with np.load(evidence_path, allow_pickle=False) as evidence:
        spots, here = evidence['spots'], evidence['contested']
    plate_path = layers/manifest['plate']['file']
    plate = cv2.imread(str(plate_path), cv2.IMREAD_UNCHANGED)
    if plate is None or plate.dtype != np.uint16 or plate.shape != (*here.shape, 4):
        raise ValueError('matching uint16 BGRA baseline and evidence required')
    if spots.shape != (len(frame_paths), 2) or not np.allclose(spots, manifest['plate']['at'], atol=.005001, rtol=0.):
        raise ValueError('camera evidence differs')
    selected = sorted(set(range(0, len(frame_paths), stride)) | {len(frame_paths)-1})
    bindings = {str(p): sha(p) for p in [manifest_path, evidence_path, plate_path,
        Path(__file__), Path(extract.__file__), Path(reconstruct.__file__), *[frame_paths[i] for i in selected]]}
    old_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        samples, smoothed, valid, lines = [], [], [], []
        minimum = np.full((*here.shape, 3), np.inf, np.float32)
        maximum = np.full((*here.shape, 3), -np.inf, np.float32)
        for index in selected:
            frame = cv2.imread(str(frame_paths[index]), cv2.IMREAD_UNCHANGED)
            if frame is None or frame.dtype != np.uint16 or frame.shape != (manifest['size'][1], manifest['size'][0], 3):
                raise ValueError('matching 16-bit source frames required')
            mx, my = reconstruct.sample_map(spots[index], 0, here.shape[1], 0, here.shape[0])
            sample, whole = reconstruct.take(frame, mx, my)
            blur = cv2.GaussianBlur(sample/257., (0, 0), 1.)
            cover = cv2.erode(whole.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
            gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
            edges = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)) > 25.
            samples.append(sample.astype(np.uint16))
            smoothed.append(blur)
            valid.append(cover)
            lines.append(edges)
            minimum = np.minimum(minimum, np.where(cover[..., None], blur, np.inf))
            maximum = np.maximum(maximum, np.where(cover[..., None], blur, -np.inf))
        contradiction = ((maximum-minimum).max(axis=2) > 12.) & np.isfinite(minimum).all(axis=2)
        missing = here & (plate[..., 3] == 0)
        flat_votes = np.zeros((len(selected), *here.shape), bool)
        all_votes = np.zeros_like(flat_votes)
        pairs = []
        for left, index_a in enumerate(selected):
            for right in range(left+1, len(selected)):
                index_b = selected[right]
                if index_b-index_a < minimum_gap:
                    continue
                flat, clear, matches = anchored_pair(smoothed[left], smoothed[right], valid[left] & valid[right],
                    here, lines[left], lines[right], extract.MIN_OUT, extract.OUT_SHARE, reconstruct.MISFIT)
                flat_votes[left] |= flat
                flat_votes[right] |= flat
                all_votes[left] |= clear
                all_votes[right] |= clear
                row = dict(frames=[index_a, index_b], missing_with_both_sources=int((missing & valid[left] & valid[right]).sum()),
                    missing_matches=int((missing & matches).sum()), missing_anchored_flat=int((missing & flat).sum()),
                    missing_anchored_with_ink=int((missing & clear).sum()),
                    missing_anchored_and_temporally_changed=int((missing & clear & contradiction).sum()))
                pairs.append(row)
                print(json.dumps(row), flush=True)
        accepted, counts = proposal_mask(missing, all_votes, contradiction, minimum_views)
        flat_accepted, flat_counts = proposal_mask(missing, flat_votes, contradiction, minimum_views)
        candidate, chosen = plate.copy(), np.full(here.shape, -1, np.int16)
        for slot, index in enumerate(selected):
            take = accepted & all_votes[slot] & (chosen < 0)
            candidate[..., :3][take] = samples[slot][take]
            candidate[..., 3][take] = 65535
            chosen[take] = index
    finally:
        cv2.setNumThreads(old_threads)
    if any(sha(p) != digest for p, digest in bindings.items()):
        raise ValueError('inputs or producers changed; no result published')
    output.mkdir(parents=True)
    for name, data in [('proposal-plate.png', candidate), ('proposal-mask.png', accepted.astype(np.uint8)*255),
                       ('flat-proposal-mask.png', flat_accepted.astype(np.uint8)*255)]:
        if not cv2.imwrite(str(output/name), data):
            raise ValueError('could not write diagnostic output')
    np.savez_compressed(output/'evidence.npz', selected_frames=np.array(selected), frame_votes=all_votes,
        frame_flat_votes=flat_votes, view_counts=counts, flat_view_counts=flat_counts, contradiction=contradiction,
        accepted=accepted, accepted_flat=flat_accepted, chosen_source_frame=chosen)
    report = dict(status='source_to_source_diagnostic_proposal', shot=str(shot), layers=str(layers),
        selected_frames=selected, pairs=pairs, minimum_frame_gap=minimum_gap, minimum_supporting_frames=minimum_views,
        missing_pixels=int(missing.sum()), proposed_pixels=int(accepted.sum()), flat_proposed_pixels=int(flat_accepted.sum()),
        missing_with_temporal_contradiction=int((missing & contradiction).sum()),
        unchanged_unaccepted_pixels=bool(np.array_equal(candidate[~accepted], plate[~accepted])),
        source_rule='Each proposed RGB is one bilinearly registered real source sample, never averaged or inpainted.',
        candidate_only=True, extraction_or_quality_claim=False,
        limitation='Temporal change and exterior-connected agreement are not proof of background ownership. '
            'Multiple support groups may disagree; no coherent appearance clustering is claimed here.',
        algorithm=dict(smoothing_sigma=1., max_channel_match_codes=reconstruct.MISFIT, contradiction_codes=12.,
            ink_gradient=25., minimum_outside_pixels=extract.MIN_OUT, minimum_outside_share=extract.OUT_SHARE),
        input_bindings=bindings, output_bindings={p.name: sha(p) for p in output.iterdir() if p.is_file()},
        runtime=dict(opencv=cv2.__version__, numpy=np.__version__))
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(f"PROPOSED {report['proposed_pixels']}/{report['missing_pixels']} missing pixels; flat-only {report['flat_proposed_pixels']}", flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, required=True)
    parser.add_argument('--layers', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stride', type=int, default=12)
    parser.add_argument('--minimum-gap', type=int, default=36)
    parser.add_argument('--minimum-views', type=int, default=4)
    args = parser.parse_args()
    run(args.shot, args.layers, args.out, args.stride, args.minimum_gap, args.minimum_views)
