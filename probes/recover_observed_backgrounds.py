#!/usr/bin/env python3
"""Recover camera-bound observed background operands, never inpainted RGB.

Coarse masks only veto contaminated donors. Positive WORLD evidence and spaced
color agreement establish conditional support; mask complements alone never do.
RGB is sampled directly from one original donor at each requested source time.
"""
import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.camera import CameraPath
from tools.layered import load_frames, output16


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def warp(image, matrix, shape, *, nearest=False, border=0):
    return cv2.warpAffine(image, np.asarray(matrix)[:2], shape[::-1],
                          flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def transport_known(known, matrix, shape):
    return warp(known.astype(np.float32), matrix, shape) == 1


class WorldObservations:
    """Camera-positive donor witnesses with explicit smoothing-footprint support."""

    def __init__(self, frames, camera, excluded):
        self.frames, self.camera, self.excluded = frames, np.asarray(camera), np.asarray(excluded)
        if (frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.float32
                or self.camera.shape != (len(frames), 3, 3) or self.excluded.shape != frames.shape[:3]
                or self.excluded.dtype != bool):
            raise ValueError('native float32 BGR, camera and boolean exclusions must agree')
        CameraPath.from_matrices(self.camera)
        self.cache = OrderedDict()

    def prepared(self, index):
        if index not in self.cache:
            image = self.frames[index]
            smooth = cv2.GaussianBlur(image, (9, 9), 1, borderType=cv2.BORDER_CONSTANT)
            # The 9x9 Gaussian and 5x5 aggregation both need clean source support.
            clean = cv2.erode((~self.excluded[index]).astype(np.uint8), np.ones((13, 13), np.uint8),
                              borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
            self.cache[index] = smooth, clean
        self.cache.move_to_end(index)
        while len(self.cache) > 12:
            self.cache.popitem(last=False)
        return self.cache[index]

    def measure(self, index):
        if not 0 < index < len(self.frames) - 1:
            raise ValueError('a donor needs observations on both temporal sides')
        smooth, clean = self.prepared(index)
        compatible, positive = clean.copy(), clean.copy()
        for neighbor in (index - 1, index + 1):
            other, other_clean = self.prepared(neighbor)
            matrix = self.camera[index] @ np.linalg.inv(self.camera[neighbor])
            complete = clean & transport_known(other_clean, matrix, clean.shape)
            world = np.abs(smooth - warp(other, matrix, clean.shape)).mean(axis=2)
            raw_world = np.abs(self.frames[index] - warp(self.frames[neighbor], matrix, clean.shape)).mean(axis=2)
            fit = (complete & (cv2.blur(world, (5, 5)) <= 2.5)
                   & (cv2.dilate(world, np.ones((5, 5), np.uint8)) <= 7.5) & (raw_world <= 12))
            screen = np.abs(smooth - other).mean(axis=2)
            raw_screen = np.abs(self.frames[index] - self.frames[neighbor]).mean(axis=2)
            compatible &= fit
            positive &= (fit & other_clean & (screen >= 3) & (screen >= 3 * world + .8)
                         & (raw_screen >= 3) & (raw_screen >= 1.5 * raw_world + 1))
        return positive, compatible, smooth


def consensus_donors(colors, smooth, valid, seeds, indices, *, minimum_spacing=8,
                     minimum_support=3, color_tolerance=3., raw_tolerance=12., seed_radius=24,
                     neutral_mode='nearby', return_candidates=False):
    """Choose one observed color with nearby positive witnesses from spaced donors.

    Neutral pixels must remain near camera-positive samples in each observation;
    a huge matching flat component cannot borrow a remote forest seed. Support
    for a candidate counts a greedily spaced subset, rather than counting every
    frame from a repeated exposure as an independent witness.
    """
    colors, smooth, valid, seeds = map(np.asarray, (colors, smooth, valid, seeds))
    indices = np.asarray(indices)
    if (colors.ndim != 4 or colors.shape[-1] != 3 or smooth.shape != colors.shape
            or valid.shape != colors.shape[:3] or seeds.shape != valid.shape
            or valid.dtype != bool or seeds.dtype != bool or indices.shape != (len(colors),)
            or len(colors) < 2 or np.any(np.diff(indices) <= 0) or minimum_spacing < 2 or minimum_support < 2
            or neutral_mode not in ('nearby', 'connected')):
        raise ValueError('matching ordered observed donors, validity and positive witnesses required')
    near = np.stack([cv2.dilate(seed.astype(np.uint8), np.ones((2 * seed_radius + 1,) * 2, np.uint8)) > 0
                     for seed in seeds])
    eligible = valid & near if neutral_mode == 'nearby' else valid
    best_count = np.zeros(valid.shape[1:], np.uint16)
    donor = np.full(valid.shape[1:], -1, np.int16)
    candidate_counts = []
    # Earliest-source ties keep one consistent donor across all requested times.
    for a, index in enumerate(indices):
        count = eligible[a].astype(np.uint16)
        last = np.full(valid.shape[1:], int(index), np.int32)
        for b in range(a + 1, len(indices)):
            spaced = indices[b] - last >= minimum_spacing
            match = (eligible[a] & eligible[b] & spaced
                     & (np.abs(smooth[a] - smooth[b]).max(axis=2) <= color_tolerance)
                     & (np.abs(colors[a] - colors[b]).max(axis=2) <= raw_tolerance))
            if neutral_mode == 'connected':
                components, labels = cv2.connectedComponents(match.astype(np.uint8), connectivity=4)
                first = np.bincount(labels[match & seeds[a]], minlength=components)
                second = np.bincount(labels[match & seeds[b]], minlength=components)
                anchored = (first >= 4) & (second >= 4)
                anchored[0] = False
                match &= anchored[labels]
            count += match
            last[match] = indices[b]
        take = (count >= minimum_support) & (count > best_count)
        donor[take], best_count[take] = index, count[take]
        if return_candidates:
            candidate_counts.append(np.where(count >= minimum_support, count, 0).astype(np.uint16))
    return (donor, best_count, np.asarray(candidate_counts)) if return_candidates else (donor, best_count)


def reference_geometry(camera, targets):
    h, w = targets[1:]
    corners = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], np.float64)
    points = []
    for matrix in camera[:targets[0]]:
        inverse = np.linalg.inv(matrix)
        points.append(corners @ inverse[:2, :2].T + inverse[:2, 2])
    points = np.concatenate(points)
    lower, upper = np.floor(points.min(axis=0)) - 3, np.ceil(points.max(axis=0)) + 3
    matrix = np.eye(3)
    matrix[:2, 2] = -lower
    shape = tuple((upper - lower + 1).astype(int)[::-1])
    return matrix, shape


def recover_target(frames, camera, reference, donors, support, index, *, candidate_support=None, donor_indices=None):
    """Preserve direct original-donor sampling and refuse donor-switch footprints."""
    shape = frames.shape[1:3]
    to_target = camera[index] @ np.linalg.inv(reference)
    background = np.zeros((*shape, 3), np.float32)
    known = np.zeros(shape, bool)
    selected = np.full(shape, -1, np.int16)
    target_support = np.zeros(shape, np.uint16)
    if candidate_support is not None:
        if donor_indices is None or candidate_support.shape != (len(donor_indices), *donors.shape):
            raise ValueError('candidate support must bind each original donor to reference geometry')
        preferred = warp(donors, to_target, shape, nearest=True, border=-1)
        available = list(zip(donor_indices, candidate_support))
    else:
        preferred = None
        available = [(donor, np.where(donors == donor, support, 0)) for donor in np.unique(donors[donors >= 0])]
    for fallback in range(2 if candidate_support is not None else 1):
        for donor, observed_support in available:
            complete = transport_known(observed_support > 0, to_target, shape)
            transform = camera[index] @ np.linalg.inv(camera[donor])
            complete &= transport_known(np.ones(shape, bool), transform, shape) & ~known
            if preferred is not None and not fallback:
                complete &= preferred == donor
            if not complete.any():
                continue
            sample = warp(frames[donor], transform, shape)
            background[complete] = sample[complete]
            known[complete], selected[complete] = True, donor
            target_support[complete] = warp(observed_support, to_target, shape, nearest=True)[complete]
    return background, known, selected, target_support


def read_exclusions(path, expected_shape):
    with np.load(path, allow_pickle=False) as archive:
        shape = tuple(archive['shape'])
        if shape != tuple(expected_shape):
            raise ValueError('donor exclusion masks have different source geometry')
        return np.unpackbits(archive['screen'], axis=-1)[..., :shape[2]].astype(bool)


def run(args):
    if args.out.exists():
        raise ValueError('choose a new output directory')
    cv2.setNumThreads(4)
    report_path = args.camera_run / 'report.json'
    original_report = report_path.read_bytes()
    control = json.loads(original_report)
    if control['status'] != 'complete':
        raise ValueError('native camera control must be complete')
    manifest = []
    frames, scale = load_frames(Path(control['source']), manifest=manifest)
    camera = np.asarray(control['camera']['matrices'], np.float64)
    if manifest != control['source_manifest'] or scale != (1., 1.) or len(camera) != len(frames):
        raise ValueError('camera and native source provenance differ')
    excluded = read_exclusions(args.classical, frames.shape[:3])
    excluded |= read_exclusions(args.semantic, frames.shape[:3])
    exclusion_provenance = {}
    with np.load(args.classical, allow_pickle=False) as archive:
        exclusion_camera = archive['camera']
    for path in (args.classical, args.semantic):
        other = json.loads(path.with_name('report.json').read_text())
        if other.get('source_manifest') is not None:
            if other['source_manifest'] != manifest:
                raise ValueError('cached donor exclusions have different source pixels: ' + str(path))
            binding = 'historical decoded-source manifest matches'
        else:
            with np.load(path, allow_pickle=False) as archive:
                same_camera = np.array_equal(archive['camera'], exclusion_camera)
            if (Path(other['input']).resolve() != Path(control['source']).resolve()
                    or other['input_frames'] != len(frames) or other['size'] != list(frames.shape[1:3][::-1])
                    or not same_camera):
                raise ValueError('legacy exclusion routing or camera differs: ' + str(path))
            binding = 'legacy input path, geometry and classical camera match; historical pixel binding absent'
        exclusion_provenance[str(path)] = dict(role='rejection only, never positive evidence',
                                              binding=binding, report_sha256=digest(path.with_name('report.json')))
    args.out.mkdir(parents=True)
    producers = ('probes/recover_observed_backgrounds.py', 'cadence/camera.py', 'tools/layered.py', 'cadence/io.py')
    hashes = {name: digest(ROOT / name) for name in producers}
    for name in producers:
        destination = args.out / 'producer' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / name).read_bytes())
    report = dict(status='running', camera_run=str(args.camera_run.resolve()),
                  camera_report_sha256=hashlib.sha256(original_report).hexdigest(),
                  camera_matrices_sha256=hashlib.sha256(camera.tobytes()).hexdigest(), source_manifest=manifest,
                  code_sha256=hashes, exclusions={str(path): digest(path) for path in (args.classical, args.semantic)},
                  exclusion_provenance=exclusion_provenance,
                  mask_complement_is_background=False, rgb_inpainted=False, rgb_averaged=False,
                  assumption_enabled_neutral_extension=args.neutral_mode == 'connected',
                  candidate_donor_fallback=args.candidate_fallback,
                  camera=control['camera'], donors=[], cohorts={})
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    reference, shape = reference_geometry(camera, (12, *frames.shape[1:3]))
    observations = WorldObservations(frames, camera, excluded)
    indices = np.arange(1, len(frames) - 1, args.donor_step)
    colors, smooth, valid, seeds = [], [], [], []
    started = time.monotonic()
    for index in indices:
        positive, compatible, filtered = observations.measure(int(index))
        transform = reference @ np.linalg.inv(camera[index])
        colors.append(warp(frames[index], transform, shape))
        smooth.append(warp(filtered, transform, shape))
        valid.append(transport_known(compatible, transform, shape))
        seeds.append(transport_known(positive, transform, shape))
        row = dict(source=int(index), positive_world_pixels=int(positive.sum()), compatible_pixels=int(compatible.sum()))
        report['donors'].append(row)
        print(json.dumps(row), flush=True)
    donors, support, candidate_support = consensus_donors(
        np.asarray(colors), np.asarray(smooth), np.asarray(valid), np.asarray(seeds), indices,
        minimum_support=args.minimum_support, neutral_mode=args.neutral_mode, return_candidates=True)
    del colors, smooth, valid, seeds
    np.savez_compressed(args.out / 'reference-support.npz', donor=donors, support=support, reference=reference,
                        camera=camera, source_indices=indices, candidate_support=candidate_support)
    outputs = {}
    for cohort in ((1, 2, 3), (4, 5, 6), (7, 8, 9), (0, 10, 11)):
        backgrounds, known, maps, counts = [], [], [], []
        for index in cohort:
            options = dict(candidate_support=candidate_support, donor_indices=indices) if args.candidate_fallback else {}
            values = recover_target(frames, camera, reference, donors, support, index, **options)
            for collection, value in zip((backgrounds, known, maps, counts), values):
                collection.append(value)
            cv2.imwrite(str(args.out / f'background-{index:03d}.png'), output16(values[0]))
            cv2.imwrite(str(args.out / f'known-{index:03d}.png'), values[1].astype(np.uint8) * 255)
            print(json.dumps(dict(source=index, known_pixels=int(values[1].sum()), total_pixels=int(values[1].size))), flush=True)
        name = f'cohort-{cohort[0]:03d}-{cohort[-1]:03d}.npz'
        destination = args.out / name
        np.savez_compressed(destination, backgrounds=np.asarray(backgrounds), known=np.asarray(known),
                            donor=np.asarray(maps), support=np.asarray(counts), source_indices=np.asarray(cohort),
                            camera=camera[list(cohort)], full_camera=camera)
        metadata = dict(artifact_sha256=digest(destination), source_indices=list(cohort),
                        known_pixels=[int(mask.sum()) for mask in known], source_manifest=manifest,
                        camera_report_sha256=report['camera_report_sha256'],
                        camera_matrices_sha256=report['camera_matrices_sha256'],
                        exclusions=report['exclusions'], color_order='BGR', value_scale='float32 0..255',
                        exclusion_provenance=exclusion_provenance,
                        unknown_rgb_placeholder=0, conditional_world_consensus=True,
                        assumption_enabled_neutral_extension=args.neutral_mode == 'connected',
                        candidate_donor_fallback=args.candidate_fallback,
                        source_time_background_truth_proven=False)
        destination.with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n')
        report['cohorts'][name] = metadata
        (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(dict(cohort=name, complete=True)), flush=True)
    if report_path.read_bytes() != original_report or any(digest(ROOT / name) != value for name, value in hashes.items()):
        raise ValueError('camera or producer changed during reconstruction')
    report.update(status='complete', seconds=time.monotonic() - started,
                  parameters=dict(donor_step=args.donor_step, minimum_spacing=8, minimum_support=args.minimum_support,
                                  neutral_mode=args.neutral_mode, candidate_fallback=args.candidate_fallback,
                                  neutral_seed_radius=24, color_tolerance=3., raw_tolerance=12.),
                  limitations=['Observed WORLD consensus is conditional evidence, not a clean-background truth certificate.',
                               'Cached exclusions can omit objects; positive WORLD samples and repeated colors do not establish semantics.',
                               'Unknown RGB stays zero and must never enter a fit or compositor.',
                               'Donor-switch interpolation footprints are withheld rather than mixing separately observed RGB.',
                               'Low support can reflect masking or incomplete observations, not physical unobservability.'])
    report['artifact_sha256'] = {str(path.relative_to(args.out)): digest(path) for path in args.out.rglob('*')
                                if path.is_file() and path.name != 'report.json'}
    (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera-run', type=Path, default=Path('work/video-review/exposure-control-v1/street-busy'))
    parser.add_argument('--classical', type=Path, default=Path('work/layered/street-classical-v2/analysis.npz'))
    parser.add_argument('--semantic', type=Path, default=Path('work/layered/street-semantic-large-v1/analysis.npz'))
    parser.add_argument('--donor-step', type=int, default=4)
    parser.add_argument('--minimum-support', type=int, default=3)
    parser.add_argument('--neutral-mode', choices=('nearby', 'connected'), default='nearby')
    parser.add_argument('--candidate-fallback', action='store_true')
    parser.add_argument('--out', type=Path, default=Path('work/observed-background/street-control-camera-v1'))
    run(parser.parse_args())
