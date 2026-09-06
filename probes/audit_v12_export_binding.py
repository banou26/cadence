"""Verify an archive-only export adapter separately from its frozen fitter."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes.audit_v11_conditioned_grain import read, write, sha


def run(args):
    output = args.out/'export-binding-audit.json'
    if output.exists():
        raise ValueError('completed export binding audit is never overwritten')
    binding_path = args.run/'export-frozen.json'
    binding = read(binding_path)
    assert not binding['fitting_repeated']
    assert not binding['candidate_arrays_rewritten']
    assert not binding['fitter_marker_rewritten']
    assert sha(args.run/'all-fits-frozen.json') == binding['fitter_marker_sha256']
    frozen = read(args.run/'all-fits-frozen.json')
    assert frozen['all_candidates_fixed_before_any_oracle_scoring']
    assert frozen['producers'] == binding['fitter_producers']
    checked = {}
    def verify(path, expected):
        path = str(Path(path).resolve())
        if path not in checked:
            checked[path] = sha(path)
        assert checked[path] == expected, path
    for relative, expected in binding['export_producers'].items():
        verify(ROOT/relative, expected)
    for path, expected in binding['export_producer_copies'].items():
        verify(path, expected)
    for name in ('clean', 'grain'):
        fit_path = args.run/name/'fit-frozen.json'
        verify(fit_path, frozen['cases'][name]['fit_sha256'])
        fit = read(fit_path)
        assert {str(k): v for k, v in binding['cases'][name]['source_hashes'].items()} == fit['source_hashes']
        for path, expected in binding['cases'][name]['files'].items():
            verify(path, expected)
    report = read(args.run/'report.json')
    assert report['status'] == 'complete'
    assert report['export_binding_sha256'] == sha(binding_path)
    assert report['export_producers'] == binding['export_producers']
    assert report['producers'] == frozen['producers']
    write(output, dict(status='complete', producer_sha256=sha(__file__),
        export_binding_sha256=sha(binding_path), fitter_marker_sha256=binding['fitter_marker_sha256'],
        current_export_producers=len(binding['export_producers']),
        archived_export_producers=len(binding['export_producer_copies']),
        checked_files=checked, runtime_source_key_normalization=binding['runtime_source_key_normalization'],
        fitting_repeated=False, candidate_arrays_rewritten=False,
        scope='separate archive-export provenance; pixel/video quality audited independently'))
    print(dict(status='complete', files=len(checked), producers=len(binding['export_producers'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())

