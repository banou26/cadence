"""Collect all twelve source-only clean component priors, without rendering."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from cadence.clean_null_components import fit_clean_null_components
from probes.audit_bucket_regression import verify_suite as verify_input_suite
from probes.probe_v15_multiscene import source_only
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import case_contract, freeze_producers, verify_files, verify_producers
from probes.run_regression import atomic_json, validate_pack
from probes.v15_scene_pipeline import SceneStream


FIELDS = {'premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio'}
HELPER_SETTINGS = dict(minimum_views=2, maximum_pixels=4_194_304, maximum_sources=128)
PROTOCOL = 'probes/clean_null_component_protocol.md'
NEW_PRODUCERS = {
    'cadence/clean_null_components.py', 'eval/test_clean_null_components.py', PROTOCOL,
    'probes/collect_clean_null_components.py', 'eval/test_clean_null_component_collection.py',
}
POLICY = dict(schema='clean_null_component_source_collection_v1',
    helper_settings=HELPER_SETTINGS,
    population='all twelve fixed scenes; every original; every eligible canonical texel',
    inputs='verified V21 source archive and its bound V16 canonical inputs',
    clean_contract='existing independent clean declaration plus original calibration',
    source_roster='complete original IDs and per-art bucket fingerprints, checked before and after fitting',
    collection='source-only immutable shape-prior proposals, not recovered or proven transparency',
    existing_coefficients_and_support_unchanged=True, grain_no_proposals=True,
    target_query_geometry_background_artwork_or_errors_accessed=False,
    native_renderer_invoked=False, acceptance_claim=False)


def source_roster(meta, fit):
    """Recover the complete archived source ownership, not a caller subset."""
    hashes = fit['source_hashes']
    if meta['source_hashes'] != hashes or set(meta['reports']) != {'a', 'b'}:
        raise ValueError('matching original fingerprints and both art records required')
    roster = {}
    for identity, report in sorted(meta['reports'].items()):
        ids, fingerprints = report['source_ids'], report['source_fingerprints']
        if (report['drawing_id'] != identity or not ids or len(ids) != len(fingerprints)
                or any(type(value) is not int or value < 0 for value in ids)
                or any(a >= b for a, b in zip(ids, ids[1:]))):
            raise ValueError('strict complete per-art source roster required')
        for source_id, digest in zip(ids, fingerprints, strict=True):
            if source_id in roster or hashes.get(str(source_id)) != digest:
                raise ValueError('duplicated or mismatched original art fingerprints')
            roster[source_id] = identity
    if set(hashes) != {str(source_id) for source_id in roster}:
        raise ValueError('archived artwork roster omits an original')
    return dict(sorted(roster.items()))


def collect_sources(case, *, expected_hashes, expected_roster, canonical,
                    outside_known, clean_confirmed, clean_provenance):
    """Bounded source facade entry point, independently testable without files."""
    expected_ids = tuple(sorted(expected_roster))
    if (tuple(case.source_ids) != expected_ids
            or set(case.drawing_ids) != set(expected_roster.values())
            or set(canonical) != set(case.drawing_ids)
            or set(outside_known) != set(case.drawing_ids)
            or set(expected_hashes) != {str(value) for value in expected_ids}
            or any(case.drawing_id_at_source(value) != expected_roster[value] for value in expected_ids)):
        raise ValueError('source facade differs from complete archived original roster')
    stream = SceneStream(case)
    stream.freeze()
    if {str(key): value for key, value in stream.expected.items()} != expected_hashes:
        raise ValueError('original source replay differs from bound archive')
    result = {}
    for identity in case.drawing_ids:
        old = canonical[identity]
        result[identity] = fit_clean_null_components(stream(identity), tuple(case.local_shape),
            existing_supported=old['supported'], existing_alpha=old['alpha'],
            existing_premultiplied=old['premultiplied'], outside_known=outside_known[identity],
            zero_noise_confirmed=clean_confirmed, zero_noise_provenance=clean_provenance,
            **HELPER_SETTINGS)
        report = result[identity].report
        ids = [source_id for source_id in expected_ids if expected_roster[source_id] == identity]
        if (report['source_ids'] != ids or report['drawing_id'] != identity
                or report['source_fingerprints'] != [expected_hashes[str(value)] for value in ids]
                or np.any(result[identity].proposal & old['supported'])
                or (not clean_confirmed and result[identity].proposal.any())):
            raise ValueError('prior evidence differs from complete protected source contract')
    stream.verify()
    return result


def _source_case(fit):
    from eval.regression_fixture import make_regression_case
    return source_only(make_regression_case(**fit['fixture_kwargs']))


def collect_case(task):
    key, path, meta, base_path, fit, output = task
    path, base_path, output = map(Path, (path, base_path, output))
    cv2.setNumThreads(1)
    if (meta['key'] != key or meta['source_hashes'] != fit['source_hashes']
            or meta['fixture_kwargs'] != fit['fixture_kwargs']
            or sha(base_path) != meta['base_fit_sha256']):
        raise ValueError('case source/canonical metadata changed')
    roster = source_roster(meta, fit)
    confirmed, provenance = case_contract(base_path, fit)
    if (confirmed != meta['independent_clean_confirmed']
            or confirmed != (fit['condition'] == 'clean')
            or any(report['zero_noise_confirmed'] != confirmed for report in meta['reports'].values())):
        raise ValueError('independent clean or grain declaration differs')
    if len(roster) != 49 or set(roster) != set(range(49)):
        raise ValueError('all 49 fixed original source IDs required')
    case = _source_case(fit)
    canonical, input_files = {}, {}
    for identity in ('a', 'b'):
        item = fit['files']['current-'+identity]
        current_path = base_path.parent/item['path']
        verify_files({str(current_path): item['sha256']})
        with np.load(current_path, allow_pickle=False) as archive:
            if set(archive.files) != FIELDS:
                raise ValueError('all five unchanged canonical fields required')
            canonical[identity] = {name: archive[name] for name in archive.files}
        if list(case.local_shape) != meta['reports'][identity]['shape']:
            raise ValueError('source and archived canonical shapes differ')
        input_files[identity] = dict(path=str(current_path.resolve()), sha256=item['sha256'])
    result = collect_sources(case, expected_hashes=fit['source_hashes'], expected_roster=roster,
        canonical=canonical, outside_known=fit['outside_known'],
        clean_confirmed=confirmed, clean_provenance=provenance)
    output.mkdir(parents=True, exist_ok=False)
    files, summaries = {}, {}
    for identity in ('a', 'b'):
        files[identity] = {}
        prior = result[identity]
        target = output/('evidence-'+identity+'.npz')
        np.savez_compressed(target, **prior.to_arrays())
        files[identity]['evidence'] = dict(path=target.name, sha256=sha(target))
        target = output/('evidence-'+identity+'.json')
        atomic_json(target, prior.report, exclusive=True)
        files[identity]['report'] = dict(path=target.name, sha256=sha(target))
        target = output/('canonical-input-'+identity+'.npz')
        shutil.copyfile(input_files[identity]['path'], target)
        if sha(target) != input_files[identity]['sha256']:
            raise ValueError('canonical snapshot differs from original bytes')
        files[identity]['canonical_input'] = dict(path=target.name, sha256=sha(target))
        summaries[identity] = {name: prior.report[name] for name in (
            'observed_pixels', 'observed_exact_null_pixels', 'eligible_pixels',
            'component_count', 'seeded_component_count', 'proposal_pixels',
            'direct_excitation_proposals', 'direct_exterior_contact_proposals',
            'propagated_shape_prior_proposals', 'retained_evidence_bytes')}
        union = summaries[identity]['proposal_pixels']-summaries[identity]['propagated_shape_prior_proposals']
        summaries[identity]['direct_seed_union_proposals'] = union
        summaries[identity]['direct_seed_overlap_proposals'] = (
            summaries[identity]['direct_excitation_proposals']
            + summaries[identity]['direct_exterior_contact_proposals']-union)
    verify_files({item['path']: item['sha256'] for item in input_files.values()})
    if sha(base_path) != meta['base_fit_sha256']:
        raise ValueError('original canonical metadata changed during collection')
    report = dict(status='source_prior_collected_no_render', key=key, policy=POLICY,
        source_only_observation_facade=True, query_or_error_access=False,
        prior_not_proven_transparency=True, acceptance_claim=False,
        input_fit_path=str(path.resolve()), input_fit_sha256=sha(path),
        base_fit_path=str(base_path.resolve()), base_fit_sha256=sha(base_path),
        fixture_kwargs=fit['fixture_kwargs'], source_hashes=fit['source_hashes'],
        source_roster={str(source_id): identity for source_id, identity in roster.items()},
        original_sources_verified_passes=3, all49_originals_in_each_pass=True,
        clean_confirmed=confirmed, clean_provenance=provenance,
        outside_known=fit['outside_known'], canonical_inputs=input_files,
        files=files, summaries=summaries, coefficient_arrays_modified=False,
        renderer_support_modified=False)
    atomic_json(output/'report.json', report, exclusive=True)
    print(key+': source-only prior proposals='+str(sum(row['proposal_pixels'] for row in summaries.values())), flush=True)
    return key, dict(key=key, report_path=str((output/'report.json').resolve()),
                    report_sha256=sha(output/'report.json'), summaries=summaries)


def verify_case_outputs(item, expected=None):
    path = Path(item['report_path'])
    verify_files({str(path): item['report_sha256']})
    report = read(path)
    if (report['status'] != 'source_prior_collected_no_render' or report['policy'] != POLICY
            or report['key'] != item['key']
            or report['summaries'] != item['summaries']
            or set(report['files']) != {'a', 'b'} or set(report['summaries']) != {'a', 'b'}
            or set(report['canonical_inputs']) != {'a', 'b'}
            or set(report['source_roster']) != set(report['source_hashes'])
            or set(report['source_roster'].values()) != {'a', 'b'}
            or report['renderer_support_modified'] or report['coefficient_arrays_modified']
            or report['acceptance_claim']):
        raise ValueError('complete non-rendering case output required')
    if expected is not None and any(report[name] != expected[name] for name in (
            'input_fit_path', 'input_fit_sha256', 'base_fit_path', 'base_fit_sha256',
            'source_hashes', 'source_roster', 'outside_known', 'clean_confirmed', 'canonical_inputs')):
        raise ValueError('case output differs from frozen original registry')
    result = {str(path): item['report_sha256']}
    for identity, drawing in report['files'].items():
        if set(drawing) != {'evidence', 'report', 'canonical_input'}:
            raise ValueError('complete canonical, evidence and report roles required')
        names = dict(evidence='evidence-'+identity+'.npz', report='evidence-'+identity+'.json',
                     canonical_input='canonical-input-'+identity+'.npz')
        for role, row in drawing.items():
            target = (path.parent/row['path']).resolve()
            if not target.is_relative_to(path.parent.resolve()):
                raise ValueError('case output path escapes its archive')
            if row['path'] != names[role] or set(row) != {'path', 'sha256'}:
                raise ValueError('case artifact role or identity substituted')
            if role == 'canonical_input' and row['sha256'] != report['canonical_inputs'][identity]['sha256']:
                raise ValueError('canonical input snapshot is not byte-identical')
            result[str(target)] = row['sha256']
    verify_files(result)
    return result


def freeze_design(input_directory, output, marker, input_design, cases, bindings):
    """Freeze source archive and producer bytes before any source generation."""
    validate_pack(cases)
    output.mkdir(parents=True, exist_ok=False)
    producers = freeze_producers(output, set(marker['producers']) | NEW_PRODUCERS)
    if any(producers[name] != digest for name, digest in marker['producers'].items()):
        raise ValueError('input producer changed before source collection freeze')
    design = dict(status='frozen_before_source_collection', policy=POLICY,
        input_run=str(input_directory.resolve()), input_files=bindings,
        corpus_sha256=input_design['corpus_sha256'], producers=producers,
        protocol=dict(path=PROTOCOL, sha256=sha(ROOT/PROTOCOL)),
        cases={key: dict(input_fit_path=str(row[0].resolve()), input_fit_sha256=sha(row[0]),
            base_fit_path=str(row[2].resolve()), base_fit_sha256=sha(row[2]),
            clean_confirmed=row[1]['independent_clean_confirmed'], outside_known=row[3]['outside_known'],
            canonical_inputs={identity: dict(
                path=str((row[2].parent/row[3]['files']['current-'+identity]['path']).resolve()),
                sha256=row[3]['files']['current-'+identity]['sha256']) for identity in ('a', 'b')},
            source_hashes=row[3]['source_hashes'], source_roster={str(i): identity
                for i, identity in source_roster(row[1], row[3]).items()})
            for key, row in sorted(cases.items())},
        source_only=True, target_query_access=False, renderer_invoked=False,
        all_twelve_inputs_fixed_before_collection=True)
    atomic_json(output/'suite-design.json', design, exclusive=True)
    return design, sha(output/'suite-design.json')


def run(args):
    if type(args.workers) is not int or args.workers not in (1, 2):
        raise ValueError('one or two workers required')
    start = time.monotonic()
    directory, output = args.run.resolve(), args.out.resolve()
    if output.exists():
        raise ValueError('fresh source-only output directory required')
    marker, input_design, cases, bindings = verify_input_suite(directory)
    design, design_hash = freeze_design(directory, output, marker, input_design, cases, bindings)
    tasks = [(key, path, meta, base_path, fit, output/'cases'/key)
             for key, (path, meta, base_path, fit) in sorted(cases.items())]
    completed = {}
    with ProcessPoolExecutor(max_workers=args.workers,
            mp_context=multiprocessing.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(collect_case, task) for task in tasks]):
            key, item = future.result()
            completed[key] = item
    validate_pack(completed)
    outputs = {}
    for key, item in sorted(completed.items()):
        if item['key'] != key:
            raise ValueError('worker returned a different case identity')
        outputs.update(verify_case_outputs(item, design['cases'][key]))
    verify_files(bindings)
    verify_producers(output, design['producers'])
    if sha(output/'suite-design.json') != design_hash:
        raise ValueError('frozen source study design changed')
    atomic_json(output/'report.json', dict(status='complete', policy=POLICY,
        suite_design_sha256=design_hash, cases=completed, output_bindings=outputs,
        all_twelve_inputs_fixed_before_collection=True, all_original_rosters_verified=True,
        source_only=True, native_renderer_invoked=False, acceptance_claim=False,
        elapsed_seconds=time.monotonic()-start), exclusive=True)
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path,
        default=ROOT/'work/regression/runs/v21-context-buckets-v2')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
