"""Check portable null-stage bytes against v14 using only archived source fits."""
from dataclasses import replace
import argparse
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes.audit_v12_candidate import verify_pair
from probes.probe_hd_occupancy_graph import write_json
from probes.probe_v8_full_input_covariance import _hash_file
from probes.v12_frozen_inputs import import_reference, verify_inputs
from probes.v15_null_stage import apply_null_stage, FIELDS
from probes.probe_v14_null_domain import PRODUCERS as PRIOR_PRODUCERS


def load(path):
    with np.load(path, allow_pickle=False) as values:
        return {key: values[key] for key in values.files}


def run(out):
    current_path = ROOT/'work/decomposition-v12/endpoint-preserving-review-v2'
    reference_path = ROOT/'work/decomposition-v11/complexity-review'
    expected_path = ROOT/'work/decomposition-v14/empirical-null-review-v1'
    current_meta, prior_meta, checked = verify_pair(current_path, reference_path)
    expected_meta, _, extra = verify_pair(expected_path, current_path)
    checked.update(extra)
    inputs = import_reference(reference_path/'grain')
    checked.update(inputs.imported_files)
    current, base, diagnostics, old_diagnostics = {}, {}, {}, {}
    for identity in inputs.case.drawing_ids:
        current[identity] = replace(inputs.baseline[identity],
            report=current_meta['grain']['drawings'][identity]['drawing'],
            **load(current_path/'grain'/current_meta['grain']['files'][identity]['path']))
        diagnostics[identity] = load(current_path/'grain'/current_meta['grain']['files']['diagnostics-'+identity]['path'])
        old_diagnostics[identity] = load(reference_path/'grain'/prior_meta['grain']['files']['diagnostics-'+identity]['path'])
        drawing = replace(inputs.baseline[identity],
            report=prior_meta['grain']['drawings'][identity]['drawing'],
            **load(reference_path/'grain'/prior_meta['grain']['files'][identity]['path']))
        base[identity] = SimpleNamespace(drawing=drawing, stats=dict(
            noise_energy_sum=old_diagnostics[identity]['noise_energy_sum'],
            precision=np.asarray(drawing.report['covariance_metric']['precision'])))
    fit = SimpleNamespace(case=inputs.case, original=inputs.original, temporal=inputs.temporal,
        source_hashes=inputs.binding['source_hashes'], baseline_complexity=base,
        current_color=current, diagnostics_color=diagnostics, diagnostics_complexity=old_diagnostics)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    producers = {}
    for name in (*PRIOR_PRODUCERS, 'probes/v15_null_stage.py', 'eval/test_v15_null_stage.py',
                 'probes/probe_v15_null_parity.py'):
        target = out/'producers'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT/name).read_bytes())
        producers[name] = _hash_file(target)
    write_json(out/'parity-inputs-frozen.json', dict(imported_files=checked, producers=producers,
        source_only=True, oracle_access=False, expected_output='frozen v14 fitted arrays, not target artwork'))
    result, state, report = apply_null_stage(fit, out/'null', progress=lambda row: print(row, flush=True))
    rows = {}
    for identity in inputs.case.drawing_ids:
        expected = load(expected_path/'grain'/expected_meta['grain']['files'][identity]['path'])
        original_state = load(expected_path/'grain'/expected_meta['grain']['files']['diagnostics-'+identity]['path'])['state']
        equal = {field: getattr(result[identity], field).dtype == expected[field].dtype
            and getattr(result[identity], field).shape == expected[field].shape
            and getattr(result[identity], field).tobytes() == expected[field].tobytes() for field in FIELDS}
        equal['state'] = state[identity]['state'].tobytes() == original_state.tobytes()
        if not all(equal.values()):
            raise ValueError('portable null stage does not reproduce v14 bytes: '+str(equal))
        rows[identity] = equal
    verify_inputs(inputs)
    for path, expected in checked.items():
        if _hash_file(path) != expected:
            raise ValueError('parity source input changed: '+path)
    for name, expected in producers.items():
        if _hash_file(ROOT/name) != expected or _hash_file(out/'producers'/name) != expected:
            raise ValueError('parity producer changed: '+name)
    write_json(out/'report.json', dict(status='complete', byte_exact=rows,
        changed_pixels=report['changed_pixels'], classes=report['classes'], oracle_access=False,
        inputs_sha256=_hash_file(out/'parity-inputs-frozen.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args().out)
