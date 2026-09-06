"""Audit every staggered cohort of independently spaced observed plate donors.

Each cohort independently uses the existing WORLD-connected, mask-excluded
agreement test. Cross-cohort observations never count as independent support.
All selection runs over full frames; named regions are evaluation only.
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
from cadence.layers import warp_image, warp_validity
from probes.probe_long_plate import choose_observed_plate, world_witness
from tools.layered import load_frames, output16, preview


def spaced_cohorts(frame_count, spacing=8):
    """Cover every interior source once, without adjacent donors in any cohort."""
    if not isinstance(spacing, int) or spacing < 2 or frame_count < 2 * spacing + 2:
        raise ValueError('enough source frames for independently spaced donor cohorts are required')
    return [np.arange(1 + offset, frame_count - 1, spacing) for offset in range(spacing)]


def merge_verified_cohorts(plates, filtered, known, donor, support, *, tolerance=3):
    """Union independently supported cohorts, rejecting conflicting color evidence.

The strongest individual cohort supplies one actual donor RGB; support counts
are not summed across cohorts. Conflicts remain explicitly unknown, rather than
selecting a preferred color or averaging inconsistent observations.
"""
    plates, filtered, known, donor, support = map(np.asarray, (plates, filtered, known, donor, support))
    if (plates.ndim != 4 or plates.shape[-1] != 3 or filtered.shape != plates.shape
            or known.shape != plates.shape[:3] or known.dtype != np.bool_
            or donor.shape != known.shape or support.shape != known.shape or len(plates) < 1
            or not np.isfinite(plates).all() or not np.isfinite(filtered).all()
            or not np.array_equal(known, support >= 2) or np.any(donor[known] < 0)
            or tolerance <= 0 or not np.isfinite(tolerance)):
        raise ValueError('matching finite cohorts with individually verified support are required')
    conflict = np.zeros(known.shape[1:], bool)
    for a in range(len(plates)):
        for b in range(a + 1, len(plates)):
            conflict |= known[a] & known[b] & (np.abs(filtered[a] - filtered[b]).max(axis=2) > tolerance)
    winner = (support * known).argmax(axis=0)
    merged_known = known.any(axis=0) & ~conflict
    background = np.zeros(plates.shape[1:], np.float32)
    chosen_donor = np.full(known.shape[1:], -1, np.int16)
    chosen_cohort = np.full_like(chosen_donor, -1)
    chosen_support = np.zeros(known.shape[1:], np.uint16)
    for index in range(len(plates)):
        take = merged_known & (winner == index)
        background[take] = plates[index][take]
        chosen_donor[take] = donor[index][take]
        chosen_cohort[take] = index
        chosen_support[take] = support[index][take]
    return background, merged_known, chosen_donor, chosen_support, chosen_cohort, conflict


def main():
    """Save independent cohort plates and conservative union coverage diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=Path('work/shots/street-busy'))
    parser.add_argument('--analysis', type=Path, default=Path('work/layered/street-classical-v2/analysis.npz'))
    parser.add_argument('--semantic-analysis', type=Path,
                        default=Path('work/layered/street-semantic-large-v1/analysis.npz'))
    parser.add_argument('--out', type=Path, default=Path('work/long-plate/street-all-cohorts'))
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError('use a new output directory; existing plate artifacts are never overwritten')
    args.out.mkdir(parents=True)
    (args.out / 'report.json').write_text(json.dumps(dict(status='running')) + '\n')
    manifest = []
    frames, _ = load_frames(args.shot, manifest=manifest)
    if json.loads(args.analysis.with_name('report.json').read_text()).get('source_manifest') != manifest:
        raise ValueError('source observations differ from the camera-analysis manifest')
    with np.load(args.analysis) as data:
        matrices, shape = data['camera'], tuple(data['shape'])
        excluded = np.unpackbits(data['screen'], axis=-1)[..., :shape[2]].astype(bool)
    with np.load(args.semantic_analysis) as data:
        if tuple(data['shape']) != shape or not np.array_equal(data['camera'], matrices):
            raise ValueError('semantic exclusions differ from source/camera geometry')
        excluded |= np.unpackbits(data['screen'], axis=-1)[..., :shape[2]].astype(bool)
    if frames.shape[:3] != shape or len(matrices) != len(frames):
        raise ValueError('native source geometry differs from camera analysis')
    cohorts = spaced_cohorts(len(frames))
    plates, filtered_plates, known_maps, donors, supports, rows = [], [], [], [], [], []
    inverse_reference = np.linalg.inv(matrices[0])
    source_transform = matrices[9] @ inverse_reference
    target_transform = CameraPath.from_matrices(matrices).at(23 * 400 / 1001) @ inverse_reference
    # User-reported green box is evaluated only after full-frame donor inference.
    green = np.s_[500:710, 0:230]
    for offset, selected in enumerate(cohorts):
        colors, smooth, validity, seeds, donor_rows, tiles = [], [], [], [], [], []
        for index in selected:
            witness, filtered, compatible = world_witness(frames, matrices, index, return_compatible=True)
            transform = matrices[0] @ np.linalg.inv(matrices[index])
            clean = ~excluded[index]
            valid = warp_validity(compatible & clean, transform)
            seed = warp_validity(witness, transform) & warp_validity(clean, transform)
            color, lowpass = warp_image(frames[index], transform), warp_image(filtered, transform)
            colors.append(color)
            smooth.append(lowpass)
            validity.append(valid)
            seeds.append(seed)
            green_valid = warp_validity(valid, source_transform)[green]
            donor_rows.append(dict(source_index=int(index), reference_valid_pixels=int(valid.sum()),
                                   source9_green_valid_pixels=int(green_valid.sum())))
            tile = preview(warp_image(color, source_transform)[green])
            tile = cv2.copyMakeBorder(tile, 28, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(tile, f'Source {index}: valid {green_valid.sum()}', (5, 19),
                        cv2.FONT_HERSHEY_SIMPLEX, .43, (230, 230, 230), 1, cv2.LINE_AA)
            tiles.append(tile)
            print(json.dumps(dict(cohort=offset, **donor_rows[-1])), flush=True)
        colors, smooth, validity = np.stack(colors), np.stack(smooth), np.stack(validity)
        plate, known, donor, support = choose_observed_plate(
            colors, smooth, validity, selected, minimum_spacing=8, world_seeds=np.stack(seeds))
        filtered_plate = np.zeros_like(plate)
        for index, lowpass in zip(selected, smooth):
            filtered_plate[donor == index] = lowpass[donor == index]
        plates.append(plate)
        filtered_plates.append(filtered_plate)
        known_maps.append(known)
        donors.append(donor)
        supports.append(support)
        current_known = warp_validity(known, source_transform)
        complete = current_known & warp_validity(known, target_transform)
        cohort_path = args.out / f'cohort-{offset:02d}.npz'
        np.savez_compressed(cohort_path, background=plate, known=known, donor=donor,
                            support=support, source_indices=selected, camera=matrices)
        cv2.imwrite(str(args.out / f'cohort-{offset:02d}-known.png'), known.astype(np.uint8) * 255)
        cv2.imwrite(str(args.out / f'cohort-{offset:02d}-source9-green.png'),
                    output16(warp_image(plate, source_transform)[green]))
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(args.out / f'cohort-{offset:02d}-green-donors.png'),
                    np.concatenate([np.concatenate(tiles[i:i + 4], axis=1)
                                    for i in range(0, len(tiles), 4)], axis=0))
        row = dict(cohort=offset, source_indices=selected.tolist(), known_pixels=int(known.sum()),
                   source9_known_pixels=int(current_known.sum()),
                   source9_green_known_pixels=int(current_known[green].sum()),
                   output23_green_complete_pixels=int(complete[green].sum()),
                   artifact_sha256=hashlib.sha256(cohort_path.read_bytes()).hexdigest(), donor_evidence=donor_rows)
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != 'donor_evidence'}), flush=True)
    background, known, donor, support, cohort, conflict = merge_verified_cohorts(
        np.stack(plates), np.stack(filtered_plates), np.stack(known_maps), np.stack(donors), np.stack(supports))
    current_known = warp_validity(known, source_transform)
    complete = current_known & warp_validity(known, target_transform)
    target_known = warp_validity(known, target_transform)
    path = args.out / 'observed-plate.npz'
    np.savez_compressed(path, background=background, known=known, donor=donor, support=support,
                        cohort=cohort, conflict=conflict, camera=matrices)
    cv2.imwrite(str(args.out / 'observed-plate.png'), output16(background))
    cv2.imwrite(str(args.out / 'known.png'), known.astype(np.uint8) * 255)
    cv2.imwrite(str(args.out / 'cohort-conflicts.png'), conflict.astype(np.uint8) * 255)
    cv2.imwrite(str(args.out / 'source9-green-plate.png'), output16(warp_image(background, source_transform)[green]))
    cv2.imwrite(str(args.out / 'source9-green-source.png'), output16(frames[9][green]))
    cv2.imwrite(str(args.out / 'output23-green-complete.png'), complete[green].astype(np.uint8) * 255)
    report = dict(status='diagnostic-complete-no-render', inference_uses_manual_regions=False,
                   source_manifest=manifest, camera_sha256=hashlib.sha256(args.analysis.read_bytes()).hexdigest(),
                   semantic_exclusion_sha256=hashlib.sha256(args.semantic_analysis.read_bytes()).hexdigest(),
                   camera_matrices_sha256=hashlib.sha256(matrices.tobytes()).hexdigest(),
                   artifact_sha256={'observed-plate.npz': hashlib.sha256(path.read_bytes()).hexdigest()},
                   cohorts=rows, known_pixels=int(known.sum()), conflicting_pixels=int(conflict.sum()),
                   source9_green_evaluation=dict(bounds_xywh=[0, 500, 230, 210], pixels=230 * 210,
                       known_pixels=int(current_known[green].sum()),
                       output23_target_known_pixels=int(target_known[green].sum()),
                       output23_complete_pixels=int(complete[green].sum())),
                   limitations=['Each accepted cohort requires its own independently spaced donor support.',
                                'All interior donors are examined, but non-multiple-of-eight pair separations are not tested.',
                                'Cohorts do not add votes to each other; disagreements remain unknown.',
                                'Camera-consistent repeated contaminants remain possible, not certified background.',
                                'Low support does not establish that background was never visible.',
                                'No RGB is averaged or inpainted and no effect model is fitted.'])
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('source_manifest', 'cohorts')}), flush=True)


if __name__ == '__main__':
    main()
