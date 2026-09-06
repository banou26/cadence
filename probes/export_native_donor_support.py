"""Export unchanged WORLD compatibility masks in original donor coordinates.

This adds no evidence model or background color. A compatible native footprint
must still be intersected with the separate plate's selected donor evidence.
Boundary sources lack two-sided witnesses and are explicitly unsupported.
"""
import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.io import load16
from probes.recover_observed_backgrounds import WorldObservations, read_exclusions


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class NativeFrames:
    """Manifest-checked native float32 observations with a small read cache."""

    def __init__(self, directory, manifest, *, cache_size=4):
        if not manifest or cache_size < 1:
            raise ValueError('nonempty native manifest and positive cache size required')
        shape = tuple(manifest[0]['shape'])
        if len(shape) != 3 or shape[-1] != 3 or any(tuple(item['shape']) != shape for item in manifest):
            raise ValueError('manifest must describe equal-size BGR images')
        self.directory, self.manifest = Path(directory), manifest
        self.shape, self.ndim, self.dtype = (len(manifest), *shape), 4, np.dtype(np.float32)
        self.cache_size, self.cache, self.verified = cache_size, OrderedDict(), set()

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, index):
        if not isinstance(index, (int, np.integer)) or not 0 <= index < len(self):
            raise IndexError('native source index outside manifest')
        index = int(index)
        if index not in self.cache:
            item = self.manifest[index]
            raw = load16(str(self.directory / item['name']))
            actual = dict(name=item['name'], shape=list(raw.shape), dtype=str(raw.dtype),
                          pixel_sha256=hashlib.sha256(raw.tobytes()).hexdigest())
            if actual != item:
                raise ValueError('native source differs from camera manifest: ' + item['name'])
            self.cache[index] = raw.astype(np.float32) / 257
            self.cache[index].setflags(write=False)
            self.verified.add(index)
        self.cache.move_to_end(index)
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return self.cache[index]


def collect_native_support(frames, camera, excluded, *, progress=None):
    """Keep precisely the compatibility output of the unchanged witness model."""
    observations = WorldObservations(frames, camera, excluded)
    known = np.zeros(frames.shape[:3], bool)
    records = []
    for index in range(len(frames)):
        if index in (0, len(frames) - 1):
            records.append(dict(source=index, measured=False, native_known_pixels=0,
                                reason='two_sided_observation_unavailable'))
            continue
        positive, compatible, _ = observations.measure(index)
        known[index] = compatible
        row = dict(source=index, measured=True, native_known_pixels=int(compatible.sum()),
                   positive_world_pixels=int(positive.sum()))
        records.append(row)
        if progress is not None:
            progress(row)
    return known, records


def export(parent_report, out):
    if out.exists():
        raise ValueError('use a new output directory')
    parent_bytes = parent_report.read_bytes()
    parent = json.loads(parent_bytes)
    control_path = Path(parent['camera_run']) / 'report.json'
    control = json.loads(control_path.read_text())
    if control['status'] != 'complete' or digest(control_path) != parent['camera_report_sha256']:
        raise ValueError('camera control differs from parent background producer')
    if control['source_manifest'] != parent['source_manifest']:
        raise ValueError('parent and camera source manifests differ')
    matrices = np.asarray(control['camera']['matrices'], np.float64)
    if hashlib.sha256(matrices.tobytes()).hexdigest() != parent['camera_matrices_sha256']:
        raise ValueError('parent camera matrices differ')
    frames = NativeFrames(control['source'], control['source_manifest'])
    excluded = np.zeros(frames.shape[:3], bool)
    exclusions = {}
    for name, expected in parent['exclusions'].items():
        path = Path(name)
        if not path.is_absolute():
            path = ROOT / path
        if digest(path) != expected:
            raise ValueError('exclusion archive changed: ' + str(path))
        excluded |= read_exclusions(path, frames.shape[:3])
        exclusions[str(path.resolve())] = expected
    producer_names = ['probes/export_native_donor_support.py', 'probes/recover_observed_backgrounds.py',
                      'cadence/camera.py', 'cadence/io.py', 'tools/layered.py']
    hashes = {name:digest(ROOT / name) for name in producer_names}
    for name, expected in parent['code_sha256'].items():
        if digest(ROOT / name) != expected:
            raise ValueError('parent witness implementation changed: ' + name)
    out.mkdir(parents=True)
    (out / 'parent-report-at-start.json').write_bytes(parent_bytes)
    for name in producer_names:
        target = out / 'producer' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    report = dict(status='running', quality_accepted=False,
                  scope='Native compatibility footprints for separately selected observed background donors.',
                  method='unchanged WorldObservations.measure compatible output; no added fitting or mask growth',
                  compatibility_is_positive_background_evidence=False,
                  must_intersect_plate_selected_donor_support=True,
                  parent_report=str(parent_report.resolve()),
                  parent_report_sha256_at_start=hashlib.sha256(parent_bytes).hexdigest(),
                  camera_report=str(control_path.resolve()), camera_report_sha256=digest(control_path),
                  camera_matrices_sha256=parent['camera_matrices_sha256'],
                  source_manifest=control['source_manifest'], exclusions=exclusions,
                  exclusion_provenance=parent.get('exclusion_provenance'), code_sha256=hashes)
    report_path = out / 'report.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    try:
        def progress(row):
            if row['source'] % 10 == 0:
                print(json.dumps(row), flush=True)
        known, records = collect_native_support(frames, matrices, excluded, progress=progress)
        if frames.verified != set(range(len(frames))):
            raise ValueError('not all declared source pixels were checked')
        archive = out / 'native-support.npz'
        np.savez_compressed(archive, native_known=known, source_indices=np.arange(len(frames)), full_camera=matrices)
        for name, expected in hashes.items():
            if digest(ROOT / name) != expected:
                raise ValueError('producer changed during native support export')
        for name, expected in exclusions.items():
            if digest(Path(name)) != expected:
                raise ValueError('exclusion archive changed during export')
        latest = json.loads(parent_report.read_text())
        for key in ('source_manifest', 'camera_report_sha256', 'camera_matrices_sha256', 'exclusions', 'code_sha256'):
            if latest[key] != parent[key]:
                raise ValueError('parent input binding changed during export: ' + key)
        report.update(status='complete', archive_sha256=digest(archive), archive_name=archive.name,
                      source_indices=list(range(len(frames))), records=records,
                      source_pixels_verified=list(sorted(frames.verified)),
                      native_known_pixels=int(known.sum()),
                      native_known_array_sha256=hashlib.sha256(known.tobytes()).hexdigest())
    except BaseException as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent_report', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    import cv2
    cv2.setNumThreads(4)
    result = export(args.parent_report, args.out)
    print(json.dumps(dict(status=result['status'], archive_sha256=result.get('archive_sha256'))))


if __name__ == '__main__':
    main()
