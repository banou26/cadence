"""Find spaced, camera-consistent native background observations without fill.

RGB comes from one observed donor, never an average or an inpaint. Unknown
pixels stay explicitly unknown. The fixed grid examines the entire frame;
named crop coordinates appear only in the final evaluation report.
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
from tools.layered import load_frames, output16, preview


def world_witness(frames, matrices, index, *, return_compatible=False):
    """Require two neighboring camera fits that beat the screen-held fit.

Flat or textureless samples cannot establish ownership and are excluded. The
    entire 5x5 low-pass patch must fit, followed by full cubic footprint validation
    when transferring the observation to the reference frame.
    ``return_compatible`` also returns fits that do not establish ownership;
    those neutral samples require separate exclusions and spaced support.
"""
    current = cv2.GaussianBlur(frames[index], (0, 0), 1)
    witness = np.ones(current.shape[:2], bool)
    compatible = np.ones_like(witness)
    for neighbor in (index - 1, index + 1):
        other = cv2.GaussianBlur(frames[neighbor], (0, 0), 1)
        transform = matrices[index] @ np.linalg.inv(matrices[neighbor])
        valid = warp_validity(np.ones(witness.shape, bool), transform)
        world = np.abs(current - warp_image(other, transform)).mean(axis=2)
        screen = np.abs(current - other).mean(axis=2)
        raw_screen = np.abs(frames[index] - frames[neighbor]).mean(axis=2)
        good = (cv2.blur(world, (5, 5)) <= 2) & (cv2.dilate(world, np.ones((5, 5), np.uint8)) <= 6)
        compatible &= valid & good
        # Low-pass support can cross an opaque contour into moving background.
        good &= (screen >= 4) & (raw_screen >= 3) & (screen >= 3 * world)
        witness &= valid & good
    return (witness, current, compatible) if return_compatible else (witness, current)


def choose_observed_plate(colors, smooth, valid, donor_indices, *, tolerance=3, minimum_spacing=8,
                          world_seeds=None, minimum_seeds=4):
    """Choose one observed donor supported by another spaced color observation.

The caller must supply independently spaced indices and camera-consistent
validity. Matching uses low-pass RGB, not an averaged output color. The most
    supported donor wins, with earliest-source ties. Agreement does not resolve
    unobserved pixels or prove that a repeated contaminant is background.
    With ``world_seeds``, every agreeing component must contain textured WORLD
    evidence from both donors before neutral pixels may receive support.
"""
    colors, smooth, valid = np.asarray(colors), np.asarray(smooth), np.asarray(valid)
    donor_indices = np.asarray(donor_indices)
    if (colors.ndim != 4 or colors.shape[-1] != 3 or smooth.shape != colors.shape
            or valid.shape != colors.shape[:3] or valid.dtype != np.bool_
            or donor_indices.shape != (len(colors),) or len(colors) < 2
            or not np.isfinite(colors).all() or not np.isfinite(smooth).all()):
        raise ValueError('matching finite donor images, boolean validity, and source indices are required')
    if tolerance <= 0 or not np.isfinite(tolerance) or minimum_spacing < 2:
        raise ValueError('tolerance must be finite and positive, with independent source spacing')
    if donor_indices.dtype.kind not in 'iu' or np.any(np.diff(donor_indices) < minimum_spacing):
        raise ValueError('donor indices must be unique, increasing, and independently spaced')
    if world_seeds is not None:
        world_seeds = np.asarray(world_seeds)
        if world_seeds.shape != valid.shape or world_seeds.dtype != np.bool_ or minimum_seeds < 1:
            raise ValueError('WORLD seeds must be matching boolean maps with a positive minimum count')
    counts = valid.astype(np.uint16)
    for a in range(len(colors)):
        for b in range(a + 1, len(colors)):
            match = valid[a] & valid[b] & (np.abs(smooth[a] - smooth[b]).max(axis=2) <= tolerance)
            if world_seeds is not None:
                count, labels = cv2.connectedComponents(match.astype(np.uint8), connectivity=4)
                first = np.bincount(labels[world_seeds[a] & match], minlength=count)
                second = np.bincount(labels[world_seeds[b] & match], minlength=count)
                connected = (first >= minimum_seeds) & (second >= minimum_seeds)
                connected[0] = False
                match &= connected[labels]
            counts[a] += match
            counts[b] += match
    winner = counts.argmax(axis=0)
    support = counts.max(axis=0)
    known = support >= 2
    plate = np.zeros(colors.shape[1:], np.float32)
    donor = np.full(valid.shape[1:], -1, np.int16)
    for a in range(len(colors)):
        take = known & (winner == a)
        plate[take] = colors[a][take]
        donor[take] = donor_indices[a]
    return plate, known, donor, support


def main():
    """Audit long-context observed support; no candidate video is produced."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=Path('work/shots/street-busy'))
    parser.add_argument('--analysis', type=Path, default=Path('work/layered/street-classical-v2/analysis.npz'))
    parser.add_argument('--out', type=Path, default=Path('work/long-plate/street-source0'))
    parser.add_argument('--spacing', type=int, default=8)
    parser.add_argument('--extend-neutral', action='store_true')
    parser.add_argument('--semantic-analysis', type=Path,
                        default=Path('work/layered/street-semantic-large-v1/analysis.npz'))
    args = parser.parse_args()
    if args.spacing < 2:
        raise ValueError('spaced source observations are required')
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'report.json').write_text(json.dumps(dict(status='running')) + '\n')
    manifest = []
    frames, _ = load_frames(args.shot, manifest=manifest)
    analysis_report = json.loads(args.analysis.with_name('report.json').read_text())
    if analysis_report.get('source_manifest') != manifest:
        raise ValueError('camera analysis source manifest differs from the native observations')
    with np.load(args.analysis) as cached:
        matrices = cached['camera']
        shape = tuple(cached['shape'])
        excluded = np.unpackbits(cached['screen'], axis=-1)[..., :shape[2]].astype(bool) if args.extend_neutral else None
    if shape != frames.shape[:3] or matrices.shape != (len(frames), 3, 3):
        raise ValueError('native source and camera cache geometry differ')
    if args.extend_neutral:
        with np.load(args.semantic_analysis) as semantic:
            if tuple(semantic['shape']) != shape or not np.array_equal(semantic['camera'], matrices):
                raise ValueError('semantic donor exclusions have different source/camera geometry')
            excluded |= np.unpackbits(semantic['screen'], axis=-1)[..., :shape[2]].astype(bool)
    selected = np.arange(1, len(frames) - 1, args.spacing)
    colors, smooth, validity, seeds, rows = [], [], [], [], []
    for index in selected:
        witness, filtered, compatible = world_witness(frames, matrices, index, return_compatible=True)
        transform = matrices[0] @ np.linalg.inv(matrices[index])
        seed = warp_validity(witness, transform)
        if args.extend_neutral:
            clean = ~excluded[index]
            valid = warp_validity(compatible & clean, transform)
            seed &= warp_validity(clean, transform)
        else:
            valid = seed
        colors.append(warp_image(frames[index], transform))
        smooth.append(warp_image(filtered, transform))
        validity.append(valid)
        seeds.append(seed)
        row = dict(source_index=int(index), local_world_witness_pixels=int(witness.sum()),
                    reference_valid_pixels=int(valid.sum()))
        rows.append(row)
        print(json.dumps(row), flush=True)
    colors, smooth, validity = np.stack(colors), np.stack(smooth), np.stack(validity)
    plate, known, donor, support = choose_observed_plate(
        colors, smooth, validity, selected, minimum_spacing=args.spacing,
        world_seeds=np.stack(seeds) if args.extend_neutral else None)
    target_transform = CameraPath.from_matrices(matrices).at(800 / 1001) @ np.linalg.inv(matrices[0])
    operand_support = known & warp_validity(known, target_transform)
    np.savez_compressed(args.out / 'observed-plate.npz', background=plate, known=known,
                        donor=donor, support=support, operand_support=operand_support,
                        source_indices=selected, camera=matrices)
    cv2.imwrite(str(args.out / 'observed-plate.png'), output16(plate))
    cv2.imwrite(str(args.out / 'known.png'), known.astype(np.uint8) * 255)
    cv2.imwrite(str(args.out / 'operand-support.png'), operand_support.astype(np.uint8) * 255)
    cv2.imwrite(str(args.out / 'support-count.png'), np.minimum(support * 24, 255).astype(np.uint8))
    # These user-reported areas measure support only; they never select donors.
    evaluation_regions = dict(orange_glow=(686, 606, 891, 787),
                              right_creature=(1567, 565, 1920, 1080),
                              forest=(1070, 160, 1380, 620))
    evaluated = {}
    for name, (x0, y0, x1, y1) in evaluation_regions.items():
        region = np.s_[y0:y1, x0:x1]
        present = known[region]
        ids, counts = np.unique(donor[region][present], return_counts=True)
        evaluated[name] = dict(bounds_xyxy=[x0, y0, x1, y1], area=int(present.size),
                               known_pixels=int(present.sum()),
                               complete_operand_pixels=int(operand_support[region].sum()),
                               donor_histogram={str(k): int(v) for k, v in zip(ids, counts)})
        cv2.imwrite(str(args.out / f'{name}-plate.png'), output16(plate[region]))
        cv2.imwrite(str(args.out / f'{name}-source.png'), output16(frames[0][region]))
        if name == 'orange_glow':
            tiles = []
            for index, color, eligible in zip(selected, colors, validity):
                tile = cv2.resize(preview(color[region]), (410, 362), interpolation=cv2.INTER_NEAREST)
                tile = cv2.copyMakeBorder(tile, 28, 0, 0, 0, cv2.BORDER_CONSTANT)
                label = f'Source {index}; eligible pixels {int(eligible[region].sum())}'
                cv2.putText(tile, label, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, .48,
                            (230, 230, 230), 1, cv2.LINE_AA)
                tiles.append(tile)
            while len(tiles) % 4:
                tiles.append(np.zeros_like(tiles[0]))
            contact = np.concatenate([np.concatenate(tiles[i:i + 4], axis=1)
                                      for i in range(0, len(tiles), 4)], axis=0)
            cv2.imwrite(str(args.out / 'orange-glow-observed-donors.png'), contact)
    report = dict(status='diagnostic-complete-no-render', inference_uses_manual_regions=False,
                   neutral_extension=args.extend_neutral,
                   artifact_sha256={'observed-plate.npz': hashlib.sha256((args.out / 'observed-plate.npz').read_bytes()).hexdigest()},
                   camera_matrices_sha256=hashlib.sha256(matrices.tobytes()).hexdigest(),
                   source_manifest_verified_against_analysis_report=True,
                   semantic_exclusion_sha256=hashlib.sha256(args.semantic_analysis.read_bytes()).hexdigest()
                   if args.extend_neutral else None,
                   source_manifest=manifest, source_indices=selected.tolist(), spacing=args.spacing,
                   camera_sha256=hashlib.sha256(args.analysis.read_bytes()).hexdigest(),
                   donor_evidence=rows, known_pixels=int(known.sum()),
                   complete_operand_pixels=int(operand_support.sum()), total_pixels=int(known.size),
                   evaluation_regions=evaluated,
                   limitations=[('Neutral support requires spaced color agreement, clean donor masks, and WORLD-seeded connectivity.'
                                 if args.extend_neutral else 'Only textured camera-consistent evidence is accepted.'),
                                'Unknown pixels have no proposed RGB and cannot be rendered.',
                                'Repeated contaminants can agree; consensus is not ground truth.',
                                'Low support does not establish that background was never visible.',
                                'No opacity or additive-layer hypothesis has been fitted.'])
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('source_manifest', 'donor_evidence')}), flush=True)


if __name__ == '__main__':
    main()
