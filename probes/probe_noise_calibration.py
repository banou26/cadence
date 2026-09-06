"""Calibrate only archived HD training observations, without fixture/oracle access."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.inverse_drawing import CompositeObservation
from cadence.noise_calibration import calibrate_noise


def _hash_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _observation_hash(observation):
    digest = hashlib.sha256()
    digest.update(json.dumps(dict(source_id=int(observation.source_id), drawing_id=observation.drawing_id,
                                 time=float(observation.time)), sort_keys=True).encode('ascii'))
    for name in ('image', 'background', 'unoccluded', 'local_to_screen', 'known_opaque', 'known_transparent'):
        value = np.ascontiguousarray(getattr(observation, name))
        digest.update(name.encode('ascii'))
        digest.update(value.dtype.str.encode('ascii'))
        digest.update(str(value.shape).encode('ascii'))
        digest.update(memoryview(value).cast('B'))
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_case', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('use a new output directory')
    metadata_path = args.source_case / 'report.json'
    metadata = json.loads(metadata_path.read_text())
    training = sorted(metadata['partitions']['training']['source_ids'])
    manifest = {row['source_id']: row for row in metadata['source_manifest']}
    args.out.mkdir(parents=True)
    cv2.setNumThreads(4)
    paths = ['cadence/noise_calibration.py', 'cadence/inverse_drawing.py',
             'cadence/drawing_recovery.py', 'probes/probe_noise_calibration.py']
    code_hashes = {}
    for name in paths:
        path = ROOT / name
        destination = args.out / 'producers' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())
        code_hashes[name] = _hash_file(path)
    archive_hashes = []

    def observations():
        for index in training:
            path = args.source_case / 'observations' / f'{index:05d}.npz'
            row = manifest[index]
            with np.load(path, allow_pickle=False) as archive:
                observation = CompositeObservation(index, row['drawing_id'], row['time'],
                    archive['image'], archive['background'], archive['local_to_screen'], archive['unoccluded'],
                    archive['known_opaque'], archive['known_transparent'])
            digest = _observation_hash(observation)
            if digest != row['sha256']:
                raise ValueError('archived training observation differs from the original fitted source')
            archive_hashes.append(dict(source_id=index, path=str(path.resolve()),
                                       file_sha256=_hash_file(path), observation_sha256=digest))
            yield observation
            print(f'Calibrated training source {index}', flush=True)

    calibration = calibrate_noise(observations())
    if any(_hash_file(ROOT / name) != digest for name, digest in code_hashes.items()):
        raise RuntimeError('calibration producer changed during the run')
    report = dict(status='complete', source_metadata=str(metadata_path.resolve()),
                  source_metadata_sha256=_hash_file(metadata_path),
                  source_metadata_fields_used=['partitions.training.source_ids', 'source_manifest'],
                  source_archives=archive_hashes, producer_sha256=code_hashes,
                  calibration=calibration.summary(), holdout_observations_read=False,
                  fixture_imported=False, fixture_noise_level_used=False,
                  fitted_alpha_or_artwork_used=False)
    (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(out=str(args.out), reliable=calibration.reliable,
        status=calibration.status, bgr_sigma=calibration.bgr_sigma.tolist(),
        pooled_sigma=calibration.pooled_sigma, covariance=calibration.bgr_covariance.tolist()), indent=2))


if __name__ == '__main__':
    main()
