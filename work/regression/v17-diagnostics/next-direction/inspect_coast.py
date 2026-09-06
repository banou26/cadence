"""Post-freeze, error-selected source-evidence diagnosis; no candidate fitting."""
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path('/home/banou/dev/cadence')
sys.path.insert(0, str(ROOT))
from eval.regression_fixture import make_regression_case
from probes.probe_hd_drawing import _observation_hash
from probes.regression_profile_stage import read, sha, _arrays, verify_profile_bindings
from probes.run_regression import atomic_json


def run():
    out = Path(__file__).resolve().parent/'replay-v2'
    out.mkdir(exist_ok=False)
    run = ROOT/'work/regression/runs/v17-profile-v1'
    case_path = run/'cases/coast-grain/fit-frozen.json'
    report_path = run/'review/coast-grain/report.json'
    meta, report = read(case_path), read(report_path)
    assert report['status'] == 'complete'
    assert read(run/'all-fits-frozen.json')['status'] == 'complete'
    verify_profile_bindings(case_path.parent, meta)
    rows = [row for row in report['error_rows'] if row['newly_bad_vs_baseline']]
    selected = [max(rows, key=lambda r: r['max_error']),
        max((r for r in rows if r['mechanism'] == 'two_subthreshold_terms'), key=lambda r: r['max_error']),
        next(r for r in rows if r['query_alpha'] == r['baseline_query_alpha'] and r['donor_alpha'] != r['baseline_donor_alpha'])]
    centers = []
    for row in selected:
        for side in ('query', 'donor'):
            point = (row['drawing_id'], *row[side+'_local_xy'])
            if point not in centers:
                centers.append(point)
    points = sorted({(identity, x+dx, y+dy) for identity, x, y in centers
        for dy in range(-3, 4) for dx in range(-3, 4)})
    helper = ROOT/'work/decomposition-v15/source-preservation-audit/audit.py'
    spec = importlib.util.spec_from_file_location('readonly_mapping', helper)
    mapping = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mapping)
    pipeline_path = Path(meta['profile_recovery']['pipeline_path'])
    pipeline = read(pipeline_path)
    def pipeline_file(key):
        item = pipeline['files'][key]
        path = pipeline_path.parent/item['path']
        assert sha(path) == item['sha256']
        return path
    model_path = pipeline_file('grain-model')
    model_report_path = pipeline_file('grain-model-report')
    model_report = read(model_report_path)
    prediction = mapping.mapped_array(model_path, 'predictions')
    pattern = mapping.mapped_array(model_path, 'pattern_ids')
    available = mapping.mapped_array(model_path, 'available_by_pattern')
    bindings = {str(case_path): sha(case_path), str(report_path): sha(report_path),
        str(pipeline_path): sha(pipeline_path), str(model_path): sha(model_path),
        str(model_report_path): sha(model_report_path), str(helper): sha(helper),
        str(Path(__file__).resolve()): sha(__file__),
        **{str(ROOT/name): digest for name, digest in read(run/'all-fits-frozen.json')['producers'].items()
           if name.startswith('eval/') and 'fixture' in name}}
    arrays, diagnostics, colors, precision = {}, {}, {}, {}
    for identity in ('a', 'b'):
        arrays[identity] = {}
        for label, prefix in [('incoming', 'profile-input-current-'), ('independent', 'profile-input-independent-'), ('current', 'current-')]:
            item = meta['files'][prefix+identity]
            path = case_path.parent/item['path']
            bindings[str(path)] = item['sha256']
            arrays[identity][label] = _arrays(path)
        diagnostics[identity] = _arrays(pipeline_file('complexity-diagnostics-'+identity))
        color_path = pipeline_file('color-diagnostics-'+identity)
        colors[identity] = _arrays(color_path)
        bindings[str(color_path)] = sha(color_path)
        precision[identity] = np.asarray(meta['profile_recovery']['precision'][identity])
    for path, digest in bindings.items():
        assert sha(path) == digest
    atomic_json(out/'selection.json', dict(scope='post-freeze error-selected diagnosis, not independent quality estimate',
        selection='largest sampled NEW; largest sampled two-subthreshold NEW; first sampled unchanged-query/changed-donor NEW',
        selected_postfreeze_oracle_rows=selected, centers=centers, radius=3, source_evidence_uses_truth_alpha=False,
        bindings=bindings))
    case = make_regression_case(**meta['fixture_kwargs'])
    b = np.zeros((len(points), 49, 3), np.float64)
    image, corrected = b.copy(), b.copy()
    visibility, applied = np.zeros(b.shape[:2], bool), np.zeros(b.shape[:2], bool)
    verified = {}
    for sid in range(49):
        observation = case.source_observation(sid)
        verified[str(sid)] = _observation_hash(observation)
        assert verified[str(sid)] == meta['source_hashes'][str(sid)]
        tx, ty = observation.local_to_screen[:2, 2].astype(int)
        assert np.array_equal(observation.local_to_screen[:2, :2], np.eye(2))
        t = model_report['source_ids'].index(sid)
        for index, (identity, x, y) in enumerate(points):
            sx, sy = x+tx, y+ty
            if identity != observation.drawing_id or not (0 <= sx < case.screen_shape[1] and 0 <= sy < case.screen_shape[0]):
                continue
            if not observation.unoccluded[sy, sx]:
                continue
            visibility[index, sid] = True
            b[index, sid] = observation.background[sy, sx]
            image[index, sid] = observation.image[sy, sx]
            corrected[index, sid] = image[index, sid]-prediction[t, sy, sx].astype(float)
            applied[index, sid] = available[pattern[sy, sx], t]
        print('verified source', sid, flush=True)
    summaries = []
    for index, (identity, x, y) in enumerate(points):
        valid = visibility[index]
        bg, ci = b[index, valid], corrected[index, valid]
        w = precision[identity]
        centered = bg-bg.mean(axis=0)
        excitation = np.einsum('ni,ij,nj->n', centered, w, centered)
        source_cost = {}
        coefficients = {}
        for label, values in arrays[identity].items():
            p, a = values['premultiplied'][y, x].astype(float), float(values['alpha'][y, x])
            residual = p+(1-a)*bg-ci
            source_cost[label] = float(np.einsum('ni,ij,nj->', residual, w, residual))
            coefficients[label] = dict(alpha=a, premultiplied_bgr=p.tolist(), inferred_foreground_bgr=(p/a).tolist() if a else None)
        d, color = diagnostics[identity], colors[identity]
        keep, profile = float(d['penalized_endpoint_sse'][y, x, 1]), float(d['penalized_continuous_sse'][y, x])
        fields = {name: np.asarray(d[name][y, x]).tolist() for name in ['endpoint_sse', 'continuous_sse', 'noise_energy_sum', 'allowance', 'complexity_charge', 'raw_endpoint_excess', 'effective_endpoint_allowance']}
        summaries.append(dict(identity=identity, canonical_xy=[x, y], center=(identity, x, y) in centers,
            source_ids=np.flatnonzero(valid).tolist(), observed_count=int(valid.sum()),
            archived_count=int(arrays[identity]['current']['observation_count'][y, x]),
            supported=bool(arrays[identity]['current']['supported'][y, x]),
            information_ratio=float(arrays[identity]['current']['information_ratio'][y, x]),
            corrected_all=bool(applied[index, valid].all()), unique_backgrounds=int(len(np.unique(bg, axis=0))),
            background_min_bgr=bg.min(axis=0).tolist(), background_max_bgr=bg.max(axis=0).tolist(),
            centered_background_excitation=float(excitation.sum()), maximum_excitation_fraction=float(excitation.max()/excitation.sum()) if excitation.sum() else None,
            source_cost=source_cost, coefficients=coefficients, archived_source_fields=fields,
            penalized_opaque_sse=keep, penalized_profile_sse=profile,
            color_segment_reason=int(color['color_segment_reasons'][y, x]),
            color_segment_interval=[float(v) if np.isfinite(v) else None for v in color['color_segment_alpha_interval'][y, x]],
            color_segment_donor=color['color_segment_donor'][y, x].tolist(),
            donor_metric_radius=(float(color['donor_metric_radius'][y, x]) if np.isfinite(color['donor_metric_radius'][y, x]) else None)))
    np.savez_compressed(out/'source-sequences.npz', identities=np.asarray([p[0] for p in points]),
        canonical_xy=np.asarray([p[1:] for p in points]), background=b, original=image,
        corrected=corrected, visible=visibility, conditioning_applied=applied)
    for path, digest in bindings.items():
        assert sha(path) == digest
    atomic_json(out/'source-evidence.json', dict(status='complete', selection_sha256=sha(out/'selection.json'),
        source_hashes=verified, sequence_sha256=sha(out/'source-sequences.npz'), points=summaries,
        no_candidate_fits_or_updates=True, no_oracle_in_source_evidence=True,
        oracle_row_scope='only post-freeze error selection and physical interpretation; no estimator rerun'))


if __name__ == '__main__':
    run()
