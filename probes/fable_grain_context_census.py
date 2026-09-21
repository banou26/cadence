"""Census of same-context evidence behind every unknown output pixel.

Original evidence plus supplied query context, all twelve cases. For each
output frame the census asks, per unknown pixel, why the accepted output is
unknown (query texel, held-source texel, or both unsupported) and how many
originals observed the needed texel over exactly the needed background. It
reads accepted canonical support read-only and hash-bound, never fitted
colors, alpha, state codes, target artwork or error maps. Every source context
table is frozen and hashed before the first query frame is visited.

Control: the census must reproduce the accepted unknown occurrence count of
every grain case and the canonical-only unknown count of every case, or its
support replication is wrong and the report says so with exit status 1.

    OPENBLAS_NUM_THREADS=1 ./py -m probes.fable_grain_context_census \
      --out work/fable/grain-context-census-v1 --workers 3
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.fable_grain_context import classify_occurrences, collect_context_tables, merge_counts, support_mask
from probes.audit_occupancy_graph import array_sha
from probes.audit_v15_scenes import geometry
from probes.probe_v15_multiscene import source_only
from probes.v15_scene_pipeline import SceneStream, observation_hash

SCENES = ('entry', 'platform', 'desk', 'coast', 'forest-scout', 'courtyard-lift')
CASE_KEYS = tuple(scene+'-'+condition for scene in SCENES for condition in ('clean', 'grain'))
PRODUCERS = ('probes/fable_grain_context_census.py', 'cadence/fable_grain_context.py',
    'eval/test_fable_grain_context.py', 'eval/regression_fixture.py', 'eval/multiscene_fixture.py',
    'eval/hd_drawing_fixture.py', 'eval/hd_entry_fixture.py', 'probes/audit_v15_scenes.py',
    'probes/v15_scene_pipeline.py', 'probes/probe_v15_multiscene.py')
DEFAULT_RUN = 'work/regression/runs/v23-clean-null-prior-v1'
DEFAULT_CONTROL = 'work/regression/runs/v16-context-v2-gates/review/report.json'


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    with open(path) as handle:
        return json.load(handle)


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=1, sort_keys=True))


def bind_cases(run, control):
    """Resolve every case's accepted support archive through the run marker."""
    marker = read(run/'all-fits-frozen.json')
    if set(marker['cases']) != set(CASE_KEYS):
        raise ValueError('run marker does not cover the twelve standing cases')
    review = read(run/'review'/'report.json')
    control_report = read(control)
    bindings = {str(run/'all-fits-frozen.json'): sha(run/'all-fits-frozen.json'),
                str(run/'review'/'report.json'): sha(run/'review'/'report.json'), str(control): sha(control)}
    cases = {}
    for key in CASE_KEYS:
        fit_path = Path(marker['cases'][key]['fit_path'])
        if sha(fit_path) != marker['cases'][key]['fit_sha256']:
            raise ValueError('case fit changed after its freeze: '+key)
        fit = read(fit_path)
        base_path = Path(fit['base_fit_path'])
        if sha(base_path) != fit['base_fit_sha256']:
            raise ValueError('base fit changed after its freeze: '+key)
        base = read(base_path)
        if base['key'] != key or base['fixture_kwargs']['scene_id'] != key.rsplit('-', 1)[0]:
            raise ValueError('base fit identity differs from case key: '+key)
        files = {}
        for identity in ('a', 'b'):
            item = base['files']['current-'+identity]
            path = base_path.parent/item['path']
            if sha(path) != item['sha256']:
                raise ValueError('accepted canonical archive changed: '+key)
            files[identity] = str(path)
            bindings[str(path)] = item['sha256']
        bindings[str(fit_path)] = marker['cases'][key]['fit_sha256']
        bindings[str(base_path)] = fit['base_fit_sha256']
        accepted = review['cases'][key]['baseline_comparison']
        accepted_report = run/'review'/review['cases'][key]['report_path']
        if sha(accepted_report) != review['cases'][key]['report_sha256']:
            raise ValueError('accepted case report changed after its review: '+key)
        canonical_report = control.parent/control_report['cases'][key]['report_path']
        if sha(canonical_report) != control_report['cases'][key]['report_sha256']:
            raise ValueError('canonical control case report changed after its review: '+key)
        bindings[str(accepted_report)] = review['cases'][key]['report_sha256']
        bindings[str(canonical_report)] = control_report['cases'][key]['report_sha256']
        accepted_frames = read(accepted_report)['frames']
        canonical_frames = read(canonical_report)['frames']
        if [f['output_index'] for f in accepted_frames] != list(range(121)) or [f['output_index'] for f in canonical_frames] != list(range(121)):
            raise ValueError('case reports must carry all 121 output frames in order: '+key)
        cases[key] = dict(key=key, condition=key.rsplit('-', 1)[1], fixture_kwargs=base['fixture_kwargs'],
            outside_known=base['outside_known'], source_hashes=base['source_hashes'], support_files=files,
            expected_accepted_unknown=int(accepted['current_unknown']),
            expected_accepted_supported=int(accepted['current_supported']),
            expected_canonical_unknown=int(control_report['cases'][key]['baseline_comparison']['previous_unknown']),
            expected_accepted_support_hashes=[f['support_sha256'] for f in accepted_frames],
            expected_canonical_support_hashes=[f['baseline_support_sha256'] for f in canonical_frames])
    return cases, bindings


def census_case(task):
    import cv2
    from eval.regression_fixture import make_regression_case
    spec, output = task
    cv2.setNumThreads(2)
    started = time.time()
    output.mkdir(parents=True, exist_ok=False)
    case = make_regression_case(**spec['fixture_kwargs'])
    if list(case.source_ids) != list(range(49)) or case.source_fps != 24:
        raise ValueError('fixed original source clock differs')
    facade = source_only(case)
    stream = SceneStream(facade)
    stream.freeze()
    if {str(i): value for i, value in stream.expected.items()} != spec['source_hashes']:
        raise ValueError('original source fingerprints differ from the accepted fit: '+spec['key'])
    supported = {}
    for identity in ('a', 'b'):
        with np.load(spec['support_files'][identity], allow_pickle=False) as archive:
            supported[identity] = archive['supported']
    tables = {identity: collect_context_tables(stream(identity), case.local_shape, fingerprints=stream.expected)
              for identity in case.drawing_ids}
    stream.verify()
    frozen = dict(key=spec['key'], tables={i: t.summary() for i, t in tables.items()},
        canonical_support={i: dict(supported_texels=int(supported[i].sum()),
            unsupported_texels=int((~supported[i]).sum()),
            unsupported_ever_observed=int((~supported[i] & (tables[i].observed > 0)).sum()),
            unsupported_never_observed=int((~supported[i] & (tables[i].observed == 0)).sum()))
            for i in case.drawing_ids},
        frozen_before_any_query_context=True, frozen_at=time.time())
    write(output/'context-frozen.json', frozen)
    # Supplied query context only: background and occluder placement. No
    # rendered truth, alpha or premultiplied artwork is read below.
    matrices = [case.source_local_to_screen(i) for i in range(49)]
    identities = [case.drawing_id_at_source(i) for i in range(49)]
    front_p, front_a = case.truth._occluder
    visibility = front_a == 0
    screen_shape = tuple(case.screen_shape)
    totals, frames, held, source_side = {}, [], None, None
    unknown_total, supported_total, canonical_hash_matches, accepted_hash_matches = 0, 0, 0, 0
    for index in range(121):
        source_id, identity, position = geometry(index, matrices, identities)
        if source_id != held:
            held = source_id
            source = case.source_observation(source_id)
            if observation_hash(source) != spec['source_hashes'][str(source_id)]:
                raise ValueError('original source changed during the census: '+spec['key'])
            translation = matrices[source_id][:2, 2]
            known, inside, fitted = support_mask(supported[identity], translation, screen_shape, front_a, spec['outside_known'][identity])
            count, censored = tables[identity].count(source.background, translation, unoccluded=source.unoccluded)
            source_side = dict(known=known, inside=inside, fitted=fitted, count=count, censored=censored)
        background = case.truth.background_at(index/60)
        known, inside, fitted = support_mask(supported[identity], position, screen_shape, front_a, spec['outside_known'][identity])
        count, censored = tables[identity].count(background, position, unoccluded=visibility)
        query_side = dict(known=known, inside=inside, fitted=fitted, count=count, censored=censored)
        counts = classify_occurrences(query_side, source_side)
        combined = known & source_side['known']
        support_hash = array_sha(combined)
        canonical_hash_matches += support_hash == spec['expected_canonical_support_hashes'][index]
        accepted_hash_matches += support_hash == spec['expected_accepted_support_hashes'][index]
        unknown_total += counts['unknown']
        supported_total += int(combined.sum())
        merge_counts(totals, counts)
        frames.append(dict(output_index=index, source_id=source_id, drawing_id=identity,
            query_translation=[int(v) for v in position], support_sha256=support_hash,
            **{k: v for k, v in counts.items() if not isinstance(v, dict)}))
    controls = dict(
        accepted_unknown=dict(expected=spec['expected_accepted_unknown'], actual=unknown_total,
            applies=spec['condition'] == 'grain', passed=(unknown_total == spec['expected_accepted_unknown']) if spec['condition'] == 'grain' else None),
        accepted_supported=dict(expected=spec['expected_accepted_supported'], actual=supported_total,
            applies=spec['condition'] == 'grain', passed=(supported_total == spec['expected_accepted_supported']) if spec['condition'] == 'grain' else None),
        canonical_unknown=dict(expected=spec['expected_canonical_unknown'], actual=unknown_total, applies=True,
            passed=unknown_total == spec['expected_canonical_unknown']),
        canonical_support_hash_frames=dict(expected=121, actual=canonical_hash_matches, applies=True,
            passed=canonical_hash_matches == 121),
        accepted_support_hash_frames=dict(expected=121, actual=accepted_hash_matches, applies=spec['condition'] == 'grain',
            passed=(accepted_hash_matches == 121) if spec['condition'] == 'grain' else None))
    report = dict(key=spec['key'], condition=spec['condition'], fixture_kwargs=spec['fixture_kwargs'],
        outside_known=spec['outside_known'], context_frozen=frozen, totals=totals, controls=controls,
        controls_passed=all(c['passed'] for c in controls.values() if c['applies']),
        frames=frames, elapsed_seconds=time.time()-started,
        supplied_query_context_accessed=['truth.background_at', 'truth._occluder'],
        target_artwork_accessed=False, error_maps_accessed=False, fitted_colors_or_alpha_accessed=False)
    write(output/'report.json', report)
    return report


def run(args):
    out = Path(args.out)
    if out.exists():
        raise ValueError('census output directory must be fresh: '+str(out))
    started = time.time()
    run_dir = Path(args.run).resolve()
    cases, bindings = bind_cases(run_dir, Path(args.control).resolve())
    producers = {name: sha(ROOT/name) for name in PRODUCERS}
    out.mkdir(parents=True)
    write(out/'inputs-frozen.json', dict(schema='fable_grain_context_census_inputs_v1', run=str(run_dir),
        control=str(Path(args.control).resolve()), bindings=bindings, producers=producers,
        cases={key: {k: v for k, v in spec.items() if k not in ('source_hashes', 'expected_accepted_support_hashes', 'expected_canonical_support_hashes')} for key, spec in cases.items()},
        expected_support_hashes={key: dict(accepted=spec['expected_accepted_support_hashes'], canonical=spec['expected_canonical_support_hashes']) for key, spec in cases.items()},
        source_hashes={key: spec['source_hashes'] for key, spec in cases.items()}, frozen_at=started))
    reports = {}
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        futures = {pool.submit(census_case, (spec, out/key)): key for key, spec in cases.items()}
        for future in as_completed(futures):
            report = future.result()
            reports[report['key']] = report
            print(report['key'], 'unknown', report['totals'].get('unknown', 0), 'resolvable',
                  report['totals'].get('resolvable', 0), 'controls', report['controls_passed'], flush=True)
    for name, expected in producers.items():
        if sha(ROOT/name) != expected:
            raise ValueError('producer changed during the census: '+name)
    grain_totals, clean_totals = {}, {}
    for key, report in reports.items():
        merge_counts(grain_totals if report['condition'] == 'grain' else clean_totals, report['totals'])
    summary = dict(schema='fable_grain_context_census_v1', status='complete', run=str(run_dir),
        elapsed_seconds=time.time()-started, producers=producers,
        cases={key: dict(report_path=key+'/report.json', report_sha256=sha(out/key/'report.json'),
            totals=reports[key]['totals'], controls=reports[key]['controls'], controls_passed=reports[key]['controls_passed'],
            context_tables={i: dict(digest=t['digest'], observed_texels=t['observed_texels'])
                for i, t in reports[key]['context_frozen']['tables'].items()},
            canonical_support=reports[key]['context_frozen']['canonical_support']) for key in CASE_KEYS},
        grain_totals=grain_totals, clean_totals=clean_totals,
        all_controls_passed=all(reports[key]['controls_passed'] for key in CASE_KEYS),
        scope='original evidence plus supplied query context; no target artwork, RGB truth, fitted RGBA or error maps',
        limitations=['Counts describe availability of same-context originals, not estimator accuracy.',
            'Supported/unsupported canonical flags come from the accepted fit; they are inputs to the census, not evidence.',
            'Clean cases are counted with canonical-only support; their accepted overlays are not replayed here.'])
    write(out/'report.json', summary)
    print('all controls passed:', summary['all_controls_passed'], 'elapsed', round(summary['elapsed_seconds'], 1), flush=True)
    return 0 if summary['all_controls_passed'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', required=True)
    parser.add_argument('--run', default=DEFAULT_RUN)
    parser.add_argument('--control', default=DEFAULT_CONTROL)
    parser.add_argument('--workers', type=int, default=3)
    sys.exit(run(parser.parse_args()))


if __name__ == '__main__':
    main()
