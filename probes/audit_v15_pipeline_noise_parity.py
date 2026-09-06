"""Independently compare fresh calibration and complete temporal model bytes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes.v15_scene_pipeline import _file_hash, _write


def entry_hashes(path):
    """NPY headers bind dtype/shape; streaming payload hashes include all values."""
    result = {}
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names) or any(not name.endswith('.npy') for name in names):
            raise ValueError('unique NumPy array entries required')
        for name in sorted(names):
            digest, size = hashlib.sha256(), 0
            with archive.open(name) as stream:
                for block in iter(lambda: stream.read(1024*1024), b''):
                    digest.update(block)
                    size += len(block)
            result[name] = dict(sha256=digest.hexdigest(), uncompressed_bytes=size)
    return result


def run(fresh, out):
    fresh, out = Path(fresh).resolve(), Path(out).resolve()
    complete = json.loads((fresh/'report.json').read_text())
    if complete.get('status') != 'complete':
        raise ValueError('completed fresh parity run required')
    out.mkdir(parents=True, exist_ok=False)
    producer = Path(__file__).resolve()
    (out/'audit-producer.py').write_bytes(producer.read_bytes())
    bound = {str(fresh/'report.json'): _file_hash(fresh/'report.json'),
             str(producer): _file_hash(producer)}
    results = {}
    for condition in ('clean', 'grain'):
        old = ROOT/'work/decomposition-v11/conditioned-grain-review'/condition
        new = fresh/condition
        metadata = {}
        for label, directory in (('old', old), ('new', new)):
            path = directory/'fit-frozen.json'
            metadata[label] = json.loads(path.read_text())
            bound[str(path)] = _file_hash(path)
            for key in ('grain-model', 'grain-model-report'):
                record = metadata[label]['files'][key]
                path = directory/record['path']
                if _file_hash(path) != record['sha256']:
                    raise ValueError('changed bound model artifact')
                bound[str(path)] = record['sha256']
        current_cal = new/metadata['new']['files']['calibration']['path']
        bound[str(current_cal)] = _file_hash(current_cal)
        if bound[str(current_cal)] != metadata['new']['files']['calibration']['sha256']:
            raise ValueError('changed fresh calibration artifact')
        arrays = {label: entry_hashes(directory/metadata[label]['files']['grain-model']['path'])
                  for label, directory in (('old', old), ('new', new))}
        reports = {label: json.loads((directory/metadata[label]['files']['grain-model-report']['path']).read_text())
                   for label, directory in (('old', old), ('new', new))}
        result = dict(all_model_npy_bytes_exact=arrays['old'] == arrays['new'],
            model_report_json_exact=reports['old'] == reports['new'],
            calibration_json_exact=metadata['old']['calibration'] == json.loads(current_cal.read_text()),
            source_hashes_exact=metadata['old']['source_hashes'] == metadata['new']['source_hashes'],
            array_entries=arrays, source_count=len(metadata['new']['source_hashes']))
        result['exact'] = all(result[key] for key in ('all_model_npy_bytes_exact',
            'model_report_json_exact', 'calibration_json_exact', 'source_hashes_exact'))
        results[condition] = result
    for path, digest in bound.items():
        if _file_hash(path) != digest:
            raise ValueError('input or producer changed during independent model audit')
    report = dict(status='complete', exact=all(row['exact'] for row in results.values()),
        cases=results, bound_files=bound, original_source_pixels_rehashed_by_parent_parity=True,
        all_noise_model_array_bytes_compared=True, npz_compression_metadata_ignored=True,
        truth_access=False, fitting=False, rendering=False)
    _write(out/'report.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fresh', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = run(args.fresh, args.out)
    print(json.dumps(dict(status=report['status'], exact=report['exact'])), flush=True)
