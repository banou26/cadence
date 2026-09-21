"""Collect all twelve exact-clean opaque continuity priors from originals only."""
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

from cadence.clean_opaque_components import _array_sha, fit_clean_opaque_components
from probes.audit_v15_scenes import inside
from probes.collect_clean_null_components import source_roster as bucket_source_roster
from probes.probe_v15_multiscene import source_only
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import case_contract, freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings, verify_suite as verify_input_suite
from probes.run_regression import atomic_json, validate_pack
from probes.v15_scene_pipeline import SceneStream


FIELDS = {'premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio'}
EVIDENCE_FIELDS = {'proposal', 'source_rgb', 'first_image', 'first_source', 'observation_count',
    'same_image', 'constant_observed', 'existing_supported', 'accepted_opaque_seed',
    'protected_supported', 'eligible', 'horizontal_joint_count', 'vertical_joint_count',
    'horizontal_used', 'vertical_used', 'component_id'}
HELPER_SETTINGS = dict(minimum_views=2, maximum_pixels=4_194_304, maximum_sources=128)
METHOD_PROTOCOL = 'probes/clean_opaque_component_protocol.md'
PROTOCOL = 'probes/clean_opaque_collection_protocol.md'
NEW_PRODUCERS = {'cadence/clean_opaque_components.py', 'eval/test_clean_opaque_components.py',
    METHOD_PROTOCOL, PROTOCOL, 'probes/collect_clean_opaque_components.py',
    'eval/test_clean_opaque_component_collection.py'}
SUMMARY_FIELDS = ('observed_pixels', 'constant_observed_pixels', 'source_varying_pixels',
    'eligible_pixels', 'accepted_seed_pixels', 'protected_supported_pixels', 'component_count',
    'seeded_component_count', 'proposal_pixels', 'positive_horizontal_edges',
    'positive_vertical_edges', 'retained_evidence_bytes')
POLICY = dict(schema='clean_opaque_component_source_collection_v1', helper_settings=HELPER_SETTINGS,
    population='all twelve fixed scenes and every original-visible eligible same-art canonical component',
    inputs='verified V23 source archive with unchanged V16 canonical P/alpha/support',
    seeds='accepted supported exact-alpha1 with constant original RGB matching accepted P bits',
    source_roster='all49 original hashes and complete per-art ownership; three full passes',
    prior='explicit constant-opaque-material continuity, not identified opacity or material',
    clean_contract='independent source clean declaration and calibration, never inferred from RGB',
    existing_coefficients_and_support_unchanged=True, grain_no_proposals=True,
    source_rgb_copied_not_fitted=True, no_exterior_seeds=True,
    target_query_geometry_background_artwork_or_errors_accessed=False,
    native_renderer_invoked=False, acceptance_claim=False)


def _canonical(path, fit):
    result, bindings = {}, {}
    for identity in ('a', 'b'):
        item = fit['files']['current-'+identity]
        target = inside(item['path'], path.parent)
        verify_files({str(target): item['sha256']})
        with np.load(target, allow_pickle=False) as archive:
            if set(archive.files) != FIELDS:
                raise ValueError('all five unchanged accepted canonical fields required')
            result[identity] = {name: archive[name] for name in archive.files}
        bindings[identity] = dict(path=str(target), sha256=item['sha256'])
    return result, bindings


def case_design(key, row):
    """Verify one complete input contract without constructing a source fixture."""
    path, meta, bucket_path, bucket_meta, base_path, fit = row
    path, bucket_path, base_path = map(Path, (path, bucket_path, base_path))
    if read(path) != meta or read(bucket_path) != bucket_meta or read(base_path) != fit:
        raise ValueError('source metadata differs from bound case objects')
    roster = bucket_source_roster(bucket_meta, fit)
    confirmed, provenance = case_contract(base_path, fit)
    if (set(roster) != set(range(49)) or meta['key'] != key or bucket_meta['key'] != key
            or meta['source_hashes'] != fit['source_hashes']
            or meta['source_roster'] != {str(i): art for i, art in roster.items()}
            or meta['fixture_kwargs'] != fit['fixture_kwargs']
            or bucket_meta['fixture_kwargs'] != fit['fixture_kwargs']
            or Path(meta['accepted_fit_path']).resolve() != bucket_path.resolve()
            or meta['accepted_fit_sha256'] != sha(bucket_path)
            or Path(meta['base_fit_path']).resolve() != base_path.resolve()
            or meta['base_fit_sha256'] != sha(base_path)
            or bucket_meta['base_fit_sha256'] != sha(base_path)
            or type(confirmed) is not bool or confirmed is not meta['clean_confirmed']
            or confirmed is not bucket_meta['independent_clean_confirmed']
            or confirmed is not (fit['condition'] == 'clean')
            or any(report['zero_noise_confirmed'] is not confirmed
                or report['zero_noise_provenance'] != provenance
                or report['shape'] != fit['local_shape']
                for report in bucket_meta['reports'].values())):
        raise ValueError('complete original, artwork, clean or canonical contract differs')
    _, canonical = _canonical(base_path, fit)
    return dict(input_fit_path=str(path.resolve()), input_fit_sha256=sha(path),
        accepted_bucket_fit_path=str(bucket_path.resolve()), accepted_bucket_fit_sha256=sha(bucket_path),
        base_fit_path=str(base_path.resolve()), base_fit_sha256=sha(base_path),
        fixture_kwargs=fit['fixture_kwargs'], local_shape=fit['local_shape'], screen_shape=fit['screen_shape'],
        source_hashes=fit['source_hashes'], source_roster={str(i): art for i, art in roster.items()},
        clean_confirmed=confirmed, clean_provenance=provenance, canonical_inputs=canonical,
        outside_known=fit['outside_known'])


def collect_sources(case, *, expected_hashes, expected_roster, canonical,
                    clean_confirmed, clean_provenance):
    """Replay every original three times through a restricted source-only facade."""
    expected_ids = tuple(sorted(expected_roster))
    if (any(hasattr(case, name) for name in ('truth', 'render', 'background_at'))
            or tuple(case.source_ids) != expected_ids
            or set(case.drawing_ids) != set(expected_roster.values())
            or set(canonical) != set(case.drawing_ids)
            or set(expected_hashes) != {str(i) for i in expected_ids}
            or any(case.drawing_id_at_source(i) != expected_roster[i] for i in expected_ids)):
        raise ValueError('restricted source facade and complete archived original roster required')
    before = {}
    for identity, arrays in canonical.items():
        if (set(arrays) != FIELDS or arrays['observation_count'].shape != tuple(case.local_shape)
                or arrays['information_ratio'].shape != tuple(case.local_shape)):
            raise ValueError('complete original canonical fields and matching geometry required')
        before[identity] = {name: _array_sha(value) for name, value in arrays.items()}
    stream = SceneStream(case)
    stream.freeze()
    if {str(i): digest for i, digest in stream.expected.items()} != expected_hashes:
        raise ValueError('original source fingerprints differ from bound archive')
    result = {}
    for identity in case.drawing_ids:
        old = canonical[identity]
        expected = {i: expected_hashes[str(i)] for i in expected_ids if expected_roster[i] == identity}
        result[identity] = fit_clean_opaque_components(stream(identity), tuple(case.local_shape),
            drawing_id=identity, expected_source_hashes=expected,
            existing_supported=old['supported'], existing_alpha=old['alpha'],
            existing_premultiplied=old['premultiplied'], zero_noise_confirmed=clean_confirmed,
            zero_noise_provenance=clean_provenance, **HELPER_SETTINGS)
        value = result[identity]
        if (value.report['source_ids'] != list(expected)
                or value.report['source_hashes'] != {str(i): digest for i, digest in expected.items()}
                or value.report['drawing_id'] != identity
                or np.any(value.proposal & old['supported'])
                or (not clean_confirmed and (value.proposal.any() or value.source_rgb.any()))):
            raise ValueError('opaque prior differs from complete protected original evidence')
    stream.verify()
    if before != {identity: {name: _array_sha(value) for name, value in arrays.items()}
                  for identity, arrays in canonical.items()}:
        raise ValueError('canonical input changed during complete source replay')
    return result


def _source_case(fit):
    from eval.regression_fixture import make_regression_case
    return source_only(make_regression_case(**fit['fixture_kwargs']))


def collect_case(task):
    key, row, expected, output = task
    output = Path(output)
    cv2.setNumThreads(1)
    if case_design(key, row) != expected:
        raise ValueError('case differs from all-twelve pre-source frozen registry')
    path, meta, bucket_path, bucket_meta, base_path, fit = row
    canonical, canonical_inputs = _canonical(Path(base_path), fit)
    case = _source_case(fit)
    if (tuple(case.local_shape) != tuple(expected['local_shape'])
            or tuple(case.screen_shape) != tuple(expected['screen_shape'])):
        raise ValueError('original source geometry differs from canonical archive')
    result = collect_sources(case, expected_hashes=expected['source_hashes'],
        expected_roster={int(i): art for i, art in expected['source_roster'].items()},
        canonical=canonical, clean_confirmed=expected['clean_confirmed'],
        clean_provenance=expected['clean_provenance'])
    output.mkdir(parents=True, exist_ok=False)
    files, summaries = {}, {}
    for identity in ('a', 'b'):
        files[identity] = {}
        prior = result[identity]
        target = output/('evidence-'+identity+'.npz')
        np.savez_compressed(target, **prior.to_arrays())
        with np.load(target, allow_pickle=False) as archive:
            if (set(archive.files) != EVIDENCE_FIELDS or any(
                    archive[name].dtype != value.dtype or archive[name].shape != value.shape
                    or archive[name].tobytes() != value.tobytes()
                    for name, value in prior.to_arrays().items())):
                raise ValueError('written evidence differs from immutable source result')
        files[identity]['evidence'] = dict(path=target.name, sha256=sha(target))
        target = output/('evidence-'+identity+'.json')
        atomic_json(target, prior.report, exclusive=True)
        files[identity]['report'] = dict(path=target.name, sha256=sha(target))
        target = output/('canonical-input-'+identity+'.npz')
        shutil.copyfile(canonical_inputs[identity]['path'], target)
        if sha(target) != canonical_inputs[identity]['sha256']:
            raise ValueError('canonical snapshot differs from original bytes')
        files[identity]['canonical_input'] = dict(path=target.name, sha256=sha(target))
        summaries[identity] = {name: prior.report[name] for name in SUMMARY_FIELDS}
    if case_design(key, row) != expected:
        raise ValueError('original input closure changed during collection')
    report = dict(expected, status='source_prior_collected_no_render', key=key, policy=POLICY,
        files=files, summaries=summaries, original_sources_verified_passes=3,
        all49_originals_in_each_pass=True, source_only_observation_facade=True,
        query_or_error_access=False, acceptance_claim=False,
        opaque_material_continuity_is_assumed=True, opacity_or_material_certified=False,
        coefficient_arrays_modified=False, renderer_support_modified=False,
        outside_known_used_for_inference=False, source_rgb_valid_only_on_proposal=True)
    atomic_json(output/'report.json', report, exclusive=True)
    item = dict(key=key, report_path=str((output/'report.json').resolve()),
        report_sha256=sha(output/'report.json'), summaries=summaries)
    verify_case_outputs(item, expected)
    print(key+': source-only opaque continuity proposals='+str(
        sum(row['proposal_pixels'] for row in summaries.values())), flush=True)
    return key, item


def verify_case_outputs(item, expected):
    """Verify complete output roles against the unchanged pre-source registry."""
    path = Path(item['report_path']).resolve()
    verify_files({str(path): item['report_sha256']})
    report = read(path)
    if (report['status'] != 'source_prior_collected_no_render' or report['policy'] != POLICY
            or report['key'] != item['key'] or report['summaries'] != item['summaries']
            or any(report[name] != value for name, value in expected.items())
            or set(report['files']) != {'a', 'b'} or set(report['summaries']) != {'a', 'b'}
            or report['original_sources_verified_passes'] != 3
            or report['all49_originals_in_each_pass'] is not True
            or report['source_only_observation_facade'] is not True
            or report['opaque_material_continuity_is_assumed'] is not True
            or any(report[name] is not False for name in ('query_or_error_access', 'acceptance_claim',
                'opacity_or_material_certified', 'coefficient_arrays_modified', 'renderer_support_modified'))):
        raise ValueError('complete source-only output differs from frozen original registry')
    result = {str(path): item['report_sha256']}
    for identity, drawing in report['files'].items():
        names = dict(evidence='evidence-'+identity+'.npz', report='evidence-'+identity+'.json',
            canonical_input='canonical-input-'+identity+'.npz')
        if set(drawing) != set(names):
            raise ValueError('complete evidence, helper report and canonical snapshot roles required')
        for role, row in drawing.items():
            target = inside(row['path'], path.parent)
            if row['path'] != names[role] or set(row) != {'path', 'sha256'}:
                raise ValueError('case artifact role or identity substituted')
            if role == 'canonical_input' and row['sha256'] != expected['canonical_inputs'][identity]['sha256']:
                raise ValueError('canonical snapshot is not byte-identical to original input')
            result[str(target)] = row['sha256']
        verify_files(result)
        detail = read(path.parent/names['report'])
        ids = [int(i) for i, art in expected['source_roster'].items() if art == identity]
        ids.sort()
        if (detail['schema'] != 'clean_constant_opaque_component_prior_v1'
                or detail['drawing_id'] != identity or detail['source_ids'] != ids
                or detail['source_fingerprints'] != [expected['source_hashes'][str(i)] for i in ids]
                or detail['source_hashes'] != {str(i): expected['source_hashes'][str(i)] for i in ids}
                or detail['zero_noise_confirmed'] is not expected['clean_confirmed']
                or detail['zero_noise_provenance'] != expected['clean_provenance']
                or detail['shape'] != expected['local_shape'] or detail['screen_shape'] != expected['screen_shape']
                or any(detail[name] != value for name, value in HELPER_SETTINGS.items())
                or any(detail[name] != report['summaries'][identity][name] for name in SUMMARY_FIELDS)
                or detail['all_expected_sources_verified'] is not True
                or detail['opacity_or_pixel_perfect_certificate'] is not False):
            raise ValueError('helper evidence report differs from complete original source contract')
    verify_files(result)
    return result


def freeze_design(directory, output, marker, input_design, cases, bindings):
    """Freeze all twelve source/producer registries before constructing observations."""
    validate_pack(cases)
    verify_files(bindings)
    case_registry = {key: case_design(key, row) for key, row in sorted(cases.items())}
    output.mkdir(parents=True, exist_ok=False)
    producers = freeze_producers(output, set(marker['producers']) | NEW_PRODUCERS)
    if any(producers[name] != digest for name, digest in marker['producers'].items()):
        raise ValueError('accepted source producer changed before collection freeze')
    design = dict(status='frozen_before_source_collection', policy=POLICY,
        input_run=str(directory.resolve()), input_files=bindings, cases=case_registry,
        corpus_sha256=input_design['corpus_sha256'], producers=producers,
        protocol=dict(path=PROTOCOL, sha256=sha(ROOT/PROTOCOL)),
        method_protocol=dict(path=METHOD_PROTOCOL, sha256=sha(ROOT/METHOD_PROTOCOL)),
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
    tasks = [(key, row, design['cases'][key], output/'cases'/key) for key, row in sorted(cases.items())]
    completed = {}
    with ProcessPoolExecutor(max_workers=args.workers,
            mp_context=multiprocessing.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(collect_case, task) for task in tasks]):
            key, item = future.result()
            if key in completed or key not in cases or item['key'] != key:
                raise ValueError('worker returned duplicate or different case identity')
            completed[key] = item
    validate_pack(completed)
    outputs = {}
    for key, item in sorted(completed.items()):
        outputs = merge_bindings(outputs, verify_case_outputs(item, design['cases'][key]))
    verify_files(bindings)
    verify_producers(output, design['producers'])
    if sha(output/'suite-design.json') != design_hash:
        raise ValueError('frozen source study design changed')
    verify_files(outputs)
    atomic_json(output/'report.json', dict(status='complete', policy=POLICY,
        suite_design_sha256=design_hash, cases=completed, output_bindings=outputs,
        all_twelve_inputs_fixed_before_collection=True, all_original_rosters_verified=True,
        source_only=True, native_renderer_invoked=False, acceptance_claim=False,
        elapsed_seconds=time.monotonic()-start), exclusive=True)
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path,
        default=ROOT/'work/regression/runs/v23-clean-null-prior-v1')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=(1, 2), default=2)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
