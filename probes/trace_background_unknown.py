#!/usr/bin/env python3
"""Posthoc point diagnostics for missing observed background, never inference."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes.recover_observed_backgrounds import (
    WorldObservations, digest, read_exclusions, transport_known, warp,
)
from tools.layered import load_frames


def at(image, point):
    return cv2.remap(image.astype(np.float32), np.array([[point[0]]], np.float32),
                     np.array([[point[1]]], np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT)[0, 0]


def point(matrix, xy):
    return (matrix @ np.r_[xy, 1])[:2]


def run(args):
    cv2.setNumThreads(4)
    if args.out.exists():
        raise ValueError('choose a new output')
    render = json.loads((args.render / 'report.json').read_text())
    ledger = render['frame_ledger'][args.output]
    camera = np.asarray(render['camera']['matrices'])
    source = ledger['donor']
    target_camera = np.asarray(ledger['transforms'][0]) @ camera[source]
    points = np.asarray(args.points, int).reshape(-1, 2)
    manifest = []
    frames, _ = load_frames(Path(render['source']), manifest=manifest)
    if manifest != render['source_manifest']:
        raise ValueError('source changed')
    classical = read_exclusions(args.classical, frames.shape[:3])
    semantic = read_exclusions(args.semantic, frames.shape[:3])
    observations = WorldObservations(frames, camera, classical | semantic)
    with np.load(args.backgrounds / 'reference-support.npz') as data:
        reference = data['reference']
        indices = data['source_indices']
        supports = data['candidate_support']
        selected = data['donor']
    rows = [[] for _ in points]
    sheets = [np.zeros((1000, 1280, 3), np.uint8) for _ in points]
    unknown = cv2.imread(str(args.render / f'unknown-{args.output:03d}.png'), 0)
    video = cv2.VideoCapture(str(args.render / 'candidate-rgb8.mp4'))
    video.set(cv2.CAP_PROP_POS_FRAMES, args.output)
    decoded, candidate = video.read()
    video.release()
    if not decoded:
        raise ValueError('candidate frame cannot be decoded')
    args.out.mkdir(parents=True)
    for index in range(len(frames)):
        smooth, clean = observations.prepared(index)
        status = {}
        if 0 < index < len(frames) - 1:
            compatible = clean.copy()
            color_fit = np.ones(clean.shape, bool)
            positive = clean.copy()
            positive_without_masks = np.ones(clean.shape, bool)
            for neighbor in (index - 1, index + 1):
                other, other_clean = observations.prepared(neighbor)
                matrix = camera[index] @ np.linalg.inv(camera[neighbor])
                complete = clean & transport_known(other_clean, matrix, clean.shape)
                world = np.abs(smooth - warp(other, matrix, clean.shape)).mean(axis=2)
                raw = np.abs(frames[index] - warp(frames[neighbor], matrix, clean.shape)).mean(axis=2)
                mean = cv2.blur(world, (5, 5))
                maximum = cv2.dilate(world, np.ones((5, 5), np.uint8))
                fit = (mean <= 2.5) & (maximum <= 7.5) & (raw <= 12)
                screen = np.abs(smooth - other).mean(axis=2)
                raw_screen = np.abs(frames[index] - frames[neighbor]).mean(axis=2)
                compatible &= complete & fit
                color_fit &= fit
                photometric_positive = (fit & (screen >= 3) & (screen >= 3 * world + .8)
                                        & (raw_screen >= 3) & (raw_screen >= 1.5 * raw + 1))
                positive &= complete & other_clean & photometric_positive
                positive_without_masks &= photometric_positive
                status[neighbor] = dict(complete=complete, world=world, raw=raw,
                                        mean=mean, maximum=maximum, screen=screen, raw_screen=raw_screen)
        transform = camera[index] @ np.linalg.inv(target_camera)
        for slot, output_xy in enumerate(points):
            xy = point(transform, output_xy)
            inside = bool(0 <= xy[0] < frames.shape[2] - 1 and 0 <= xy[1] < frames.shape[1] - 1)
            row = dict(source=index, source_xy=xy.tolist(), inside=inside,
                       sampled_in_plate=bool(index in indices),
                       classical_clear=bool(at(~classical[index], xy) == 1),
                       semantic_clear=bool(at(~semantic[index], xy) == 1),
                       clean_13px=bool(at(clean, xy) == 1),
                       bgr=at(frames[index], xy).tolist(), smooth_bgr=at(smooth, xy).tolist())
            if status:
                row.update(compatible=bool(at(compatible, xy) == 1),
                           positive=bool(at(positive, xy) == 1),
                           positive_ignoring_masks=bool(inside and at(positive_without_masks, xy) == 1),
                           color_fit_ignoring_masks=bool(at(color_fit, xy) == 1),
                           neighbors={str(n): {key: float(at(value, xy)) for key, value in maps.items()}
                                      for n, maps in status.items()})
            rows[slot].append(row)
            # Evaluation coordinates only. Crops show the same camera point in
            # every original observation, including frames excluded by masks.
            xx, yy = np.meshgrid(np.arange(96, dtype=np.float32) - 48 + xy[0],
                                 np.arange(64, dtype=np.float32) - 32 + xy[1])
            crop = cv2.remap(frames[index], xx.astype(np.float32), yy.astype(np.float32), cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT)
            crop = cv2.resize(np.rint(crop).astype(np.uint8), (128, 80))
            cv2.drawMarker(crop, (64, 40), (230, 40, 230), cv2.MARKER_CROSS, 7, 1)
            tile = np.zeros((100, 128, 3), np.uint8)
            tile[:80] = crop
            label = '%02d C%d S%d W%d' % (index, row['classical_clear'], row['semantic_clear'], row.get('compatible', False))
            cv2.putText(tile, label, (2, 94), cv2.FONT_HERSHEY_SIMPLEX, .32, (220, 220, 220), 1)
            sheets[slot][(index // 10) * 100:(index // 10 + 1) * 100,
                         (index % 10) * 128:(index % 10 + 1) * 128] = tile
        if index % 10 == 0:
            print('scanned %d/100' % index, flush=True)
    report = dict(scope='posthoc missing-pixel diagnostic; coordinates never select inference support',
                  render=str(args.render), output=args.output, source_time=ledger['source_time'],
                  background_source=source, background_directory=str(args.backgrounds),
                  source_manifest=manifest, camera_report_sha256=digest(args.render / 'report.json'),
                  producer_sha256=digest(__file__), points=[])
    for slot, xy in enumerate(points):
        ref_xy = point(reference @ np.linalg.inv(target_camera), xy)
        supported = [int(index) for index, mask in zip(indices, supports) if at(mask > 0, ref_xy) == 1]
        values = rows[slot]
        summary = {key: [row['source'] for row in values if row.get(key)]
                   for key in ('inside', 'classical_clear', 'semantic_clear', 'clean_13px',
                               'compatible', 'positive', 'color_fit_ignoring_masks')}
        summary['positive_ignoring_masks'] = [row['source'] for row in values if row.get('positive_ignoring_masks')]
        entry = dict(output_xy=xy.tolist(), unknown=bool(unknown[xy[1], xy[0]]),
                     candidate_bgr=candidate[xy[1], xy[0]].tolist(),
                     background_source_xy=point(np.linalg.inv(np.asarray(ledger['transforms'][0])), xy).tolist(),
                     reference_xy=ref_xy.tolist(), fully_supported_atlas_candidates=supported,
                     summary=summary, observations=values)
        report['points'].append(entry)
        cv2.imwrite(str(args.out / f'point-{xy[0]}-{xy[1]}-all100.png'), sheets[slot])
        print(json.dumps({key: value for key, value in entry.items() if key != 'observations'}), flush=True)
    (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render', type=Path, default=Path('work/video-review/battle-placement-coarse-relaxed-v1'))
    parser.add_argument('--backgrounds', type=Path, default=Path('work/observed-background/street-control-camera-relaxed-v1'))
    parser.add_argument('--classical', type=Path, default=Path('work/layered/street-classical-v2/analysis.npz'))
    parser.add_argument('--semantic', type=Path, default=Path('work/layered/street-semantic-large-v1/analysis.npz'))
    parser.add_argument('--output', type=int, default=6)
    parser.add_argument('--points', type=int, nargs='+', default=[535, 850, 1870, 1010, 1880, 850, 570, 960, 200, 1000])
    parser.add_argument('--out', type=Path, default=Path('work/observed-background/street-disocclusion-diagnostic-v2'))
    run(parser.parse_args())
