"""Collect the complete fixed source-only clean display equation-family census."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import shutil
import time

import cv2
import numpy as np

from cadence.clean_display_families import collect_clean_display_families
from cadence.clean_opaque_components import _array_sha
from probes.audit_v15_scenes import inside
from probes.collect_clean_null_components import source_roster
from probes.probe_v15_multiscene import source_only
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import case_contract, freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import atomic_json, validate_pack
from probes.v15_scene_pipeline import SceneStream


ROOT = Path(__file__).resolve().parents[1]
ACCEPTED = ROOT/'work/regression/runs/v25-clean-opaque-prior-v1'
INDEPENDENT = ROOT/'work/regression/v25-diagnostics/independent-v1/report.json'
BUCKETS = ROOT/'work/regression/runs/v21-context-buckets-v2'
PINS = {
    str(ACCEPTED/'review/report.json'): '95d313ff6057851d011a236b3d77ef320ee0a006c08779145c183d90adfbcbc6',
    str(INDEPENDENT): '740ea071c053a12077882643a22ce52e6d09422bdd2aed9c41a246cce2a06eb2',
}
FIELDS = {'premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio', 'state'}
EVIDENCE_FIELDS = {'candidate_mask', 'candidate_flat_indices', 'state', 'family_id',
    'equation_bits', 'equation_clipped_channels', 'family_offsets', 'family_equation_ids',
    'family_pixel_count', 'source_equation_ids', 'source_membership_bits', 'observation_count',
    'source_ids', 'source_times', 'translations'}
SETTINGS = dict(maximum_pixels=4_194_304, maximum_candidate_samples=67_108_864)
PROTOCOL = 'probes/clean_display_family_collection_protocol.md'
METHOD_PROTOCOL = 'probes/clean_display_families_protocol.md'
NEW_PRODUCERS = {'cadence/clean_display_families.py', 'eval/test_clean_display_families.py',
    'cadence/observed_context_means.py', 'eval/test_observed_context_means.py',
    'probes/observed_context_means_protocol.md',
    METHOD_PROTOCOL, PROTOCOL, 'probes/collect_clean_display_families.py',
    'eval/test_clean_display_family_collection.py'}
POLICY = dict(schema='clean_display_family_source_census_v1', population='all twelve fixed cases',
    candidate_mask='complement of unchanged accepted V25 canonical support',
    equality='complete visible per-texel exact float32-bit (B,I) equation sets',
    provenance='complete same-art original roster and per-source equation assignments retained',
    source_passes=3, original_frames_per_pass=49, helper_settings=SETTINGS,
    independent_clean_contract_required=True, grain_complete_source_noop=True,
    source_dependency_closure_reverified=True, old_rendered_pixels_replayed=False,
    all_twelve_source_contracts_frozen_before_original_access=True,
    existing_canonical_arrays_unchanged=True, archive_equation_sets_compared=True,
    query_access=False, lp_access=False, renderer_invoked=False, acceptance_claim=False)


def canonical_arrays(spec):
    result = {}
    for art, item in spec['canonical_inputs'].items():
        verify_files({item['path']: item['sha256']})
        with np.load(item['path'], allow_pickle=False) as archive:
            if set(archive.files) != FIELDS:
                raise ValueError('all unchanged canonical fields required')
            arrays = {name: archive[name] for name in archive.files}
        if (arrays['supported'].dtype != bool
                or arrays['supported'].shape != tuple(spec['local_shape'])):
            raise ValueError('bound canonical support geometry differs')
        result[art] = arrays
    return result


def load_inputs(accepted=ACCEPTED, independent=INDEPENDENT, buckets=BUCKETS, *, pins=PINS):
    """Authenticate source dependencies without constructing any original fixture.

    The pinned reviews establish prior acceptance. This is not a replay or fresh
    verification of their native output pixels, exports, or error measurements.
    """
    accepted, independent, buckets = map(lambda p: Path(p).resolve(), (accepted, independent, buckets))
    native_path = accepted/'review/report.json'
    for path in (native_path, independent):
        if str(path) not in pins or sha(path) != pins[str(path)]:
            raise ValueError('fixed V25 acceptance receipt changed')
    native, audit = read(native_path), read(independent)
    validate_pack(native['cases']); validate_pack(audit['cases'])
    if (native['status'] != 'complete' or native['cases_with_regressions']
            or native['cases_with_nonexact_additions'] or audit['status'] != 'complete'
            or audit['review'] != str(accepted/'review')
            or audit['quality_passed'] is not True or audit['all_added_support_exact'] is not True
            or audit['all_bound_files_unchanged'] is not True):
        raise ValueError('pinned accepted V25 status differs')
    bindings = {str(native_path): pins[str(native_path)], str(independent): pins[str(independent)]}

    def bind(path, expected=None):
        path = Path(path).resolve()
        authenticated = audit['bindings'].get(str(path))
        if authenticated is None or (expected is not None and expected != authenticated):
            raise ValueError('source dependency is not bound by accepted independent review: '+str(path))
        verify_files({str(path): authenticated})
        bindings[str(path)] = authenticated
        return path

    def document(path, expected=None):
        return read(bind(path, expected))

    native_freeze = document(accepted/'review/audit-inputs-frozen.json', native['audit_inputs_sha256'])
    design = document(accepted/'suite-design.json')
    registry = document(buckets/'all-fits-frozen.json')
    document(buckets/'suite-design.json', registry['suite_design_sha256'])
    replay = document(accepted/'all-sources-replayed.json')
    validate_pack(design['cases']); validate_pack(registry['cases']); validate_pack(replay['cases'])
    if (registry['status'] != 'complete' or replay['status'] != 'complete_before_any_query'
            or design['corpus_sha256'] != native['corpus_sha256']
            or native_freeze['all_twelve_sources_replayed'] is not True):
        raise ValueError('complete accepted source registry required')
    # The accepted producer manifest is a conservative dependency superset. No
    # rendered-output file is read just because its producer is retained here.
    for name, digest in design['producers'].items():
        bind(inside(name, ROOT), digest)
        bind(inside(name, accepted/'producers'), digest)
    cases = {}
    for key in sorted(registry['cases']):
        initial = set(bindings)
        fit_item = registry['cases'][key]
        bucket_path = inside(fit_item['fit_path'], buckets)
        meta = document(bucket_path, fit_item['fit_sha256'])
        base_path = Path(meta['base_fit_path']).resolve()
        fit = document(base_path, meta['base_fit_sha256'])
        pre_item = replay['cases'][key]
        pre_path = inside(pre_item['path'], accepted/'source-preflight')
        pre = document(pre_path, pre_item['sha256'])
        roster = source_roster(meta, fit)
        cache_path = Path(fit['upstream_cache']['current']).resolve()
        cache = document(cache_path)
        calibration = cache['files']['calibration']
        calibration_path = inside(calibration['path'], cache_path.parent)
        bind(calibration_path, calibration['sha256'])
        confirmed, provenance = case_contract(base_path, fit)
        if (set(roster) != set(range(49)) or pre != pre_item['report']
                or pre['status'] != 'complete_source_only_replay'
                or pre['query_target_access'] is not False or pre['original_frames_per_pass'] != 49
                or meta['key'] != key or fit['key'] != key or pre['key'] != key
                or meta['fixture_kwargs'] != fit['fixture_kwargs']
                or pre['source_hashes'] != fit['source_hashes']
                or pre['source_roster'] != {str(i): art for i, art in roster.items()}
                or type(confirmed) is not bool or confirmed is not meta['independent_clean_confirmed']
                or confirmed is not (fit['condition'] == 'clean')
                or any(r['zero_noise_confirmed'] is not confirmed
                    or r['zero_noise_provenance'] != provenance or r['shape'] != fit['local_shape']
                    for r in meta['reports'].values())):
            raise ValueError('complete original, clean, artwork or calibration contract differs')
        spec = dict(key=key, fixture_kwargs=fit['fixture_kwargs'], local_shape=fit['local_shape'],
            screen_shape=fit['screen_shape'], source_hashes=fit['source_hashes'],
            source_roster={str(i): art for i, art in roster.items()}, clean_confirmed=confirmed,
            clean_provenance=provenance, canonical_inputs={}, bucket_inputs={},
            calibration_input=dict(path=str(calibration_path), sha256=sha(calibration_path)))
        for art in ('a', 'b'):
            cp = accepted/'review'/key/('current-'+art+'.npz')
            expected = native['verified_output_bindings'].get(str(cp))
            if expected is None:
                raise ValueError('current canonical NPZ missing from accepted native closure')
            bind(cp, expected)
            spec['canonical_inputs'][art] = dict(path=str(cp), sha256=expected)
            item = meta['files'][art]
            bp = inside(item['path'], bucket_path.parent)
            bind(bp, item['sha256'])
            spec['bucket_inputs'][art] = dict(path=str(bp), sha256=item['sha256'])
        for art, arrays in canonical_arrays(spec).items():
            with np.load(spec['bucket_inputs'][art]['path'], allow_pickle=False) as archive:
                if not np.array_equal(archive['candidate_mask'], ~arrays['supported']):
                    raise ValueError('V21 candidate mask differs from current V25 canonical support')
        spec['input_bindings'] = {name: value for name, value in bindings.items() if name not in initial}
        # Shared calibration files can have been bound by a preceding case.
        spec['input_bindings'].update({str(cache_path): sha(cache_path), str(calibration_path): sha(calibration_path)})
        cases[key] = spec
    verify_files(bindings)
    return dict(cases=cases, bindings=bindings, producers=design['producers'],
        corpus_sha256=design['corpus_sha256'], accepted_run=str(accepted),
        accepted_receipts={str(native_path): pins[str(native_path)], str(independent): pins[str(independent)]})


def compare_archive_equations(result, archive, *, clean_confirmed):
    """Independently compare every canonical-pixel equation, not family counts."""
    a = result.to_arrays()
    if not np.array_equal(a['candidate_mask'], archive['candidate_mask']):
        raise ValueError('source archive candidate mask differs')
    if not clean_confirmed:
        if (len(archive['pixel_index']) or len(a['equation_bits'])
                or np.any(a['source_equation_ids'] != -1)):
            raise ValueError('grain must remain a complete-source disabled control')
        return dict(status='disabled_clean_contract', compared_pixel_equations=0)
    if not np.all(archive['same_image']):
        raise ValueError('inconsistent archive buckets cannot represent complete equation sets')
    pixel = np.flatnonzero(a['family_id'].ravel() >= 0)
    family = a['family_id'].ravel()[pixel]
    starts = a['family_offsets'][family]
    lengths = a['family_offsets'][family+1] - starts
    offsets = np.repeat(starts, lengths)
    if len(offsets):
        offsets += np.arange(len(offsets)) - np.repeat(np.cumsum(lengths)-lengths, lengths)
    equation_ids = a['family_equation_ids'][offsets]
    current = np.column_stack((np.repeat(pixel, lengths), a['equation_bits'][equation_ids]))
    old = np.column_stack((archive['pixel_index'], archive['background'].view(np.uint32),
                           archive['image'].view(np.uint32)))
    if not np.array_equal(np.unique(current, axis=0), np.unique(old, axis=0)):
        raise ValueError('complete per-texel original (B,I) equation sets differ from archive')
    return dict(status='exact_complete_pixel_equation_sets_equal',
        compared_pixel_equations=len(current), observed_candidate_pixels=len(pixel),
        equality='canonical index and six exact uint32 B/I words; multiplicity not used')


def collect_sources(case, spec, canonical):
    ids = tuple(range(49))
    roster = {int(i): art for i, art in spec['source_roster'].items()}
    if (any(hasattr(case, name) for name in ('truth', 'render', 'background_at'))
            or tuple(case.source_ids) != ids or set(roster) != set(ids)
            or set(case.drawing_ids) != {'a', 'b'} or set(canonical) != {'a', 'b'}
            or tuple(case.local_shape) != tuple(spec['local_shape'])
            or tuple(case.screen_shape) != tuple(spec['screen_shape'])
            or set(spec['source_hashes']) != {str(i) for i in ids}
            or any(case.drawing_id_at_source(i) != roster[i] for i in ids)):
        raise ValueError('complete source-only original identity and geometry required')
    before = {art: {k: _array_sha(v) for k, v in arrays.items()} for art, arrays in canonical.items()}
    stream = SceneStream(case)
    stream.freeze()
    if {str(i): digest for i, digest in stream.expected.items()} != spec['source_hashes']:
        raise ValueError('original source fingerprint differs from accepted source archive')
    result = {}
    for art in ('a', 'b'):
        expected = {i: spec['source_hashes'][str(i)] for i in ids if roster[i] == art}
        result[art] = collect_clean_display_families(stream(art), tuple(case.local_shape),
            drawing_id=art, expected_fingerprints=expected, candidate_mask=~canonical[art]['supported'],
            zero_noise_confirmed=spec['clean_confirmed'], zero_noise_provenance=spec['clean_provenance'],
            **SETTINGS)
    stream.verify()
    if before != {art: {k: _array_sha(v) for k, v in arrays.items()} for art, arrays in canonical.items()}:
        raise ValueError('canonical arrays changed during source collection')
    return result


def _source_case(spec):
    from eval.regression_fixture import make_regression_case
    return source_only(make_regression_case(**spec['fixture_kwargs']))


def collect_case(task):
    key, spec, output = task
    output = Path(output)
    cv2.setNumThreads(1)
    if key != spec['key']:
        raise ValueError('case differs from frozen all-twelve contract')
    verify_files(spec['input_bindings'])
    canonical = canonical_arrays(spec)
    result = collect_sources(_source_case(spec), spec, canonical)
    comparisons = {}
    for art, value in result.items():
        item = spec['bucket_inputs'][art]
        verify_files({item['path']: item['sha256']})
        with np.load(item['path'], allow_pickle=False) as archive:
            comparisons[art] = compare_archive_equations(value, archive, clean_confirmed=spec['clean_confirmed'])
    output.mkdir(parents=True, exist_ok=False)
    files, summaries = {}, {}
    for art, value in result.items():
        arrays = value.to_arrays()
        target = output/('evidence-'+art+'.npz')
        np.savez_compressed(target, **arrays)
        with np.load(target, allow_pickle=False) as archived:
            if (set(archived.files) != EVIDENCE_FIELDS or any(
                    archived[name].dtype != array.dtype or archived[name].shape != array.shape
                    or archived[name].tobytes() != array.tobytes() for name, array in arrays.items())):
                raise ValueError('saved source evidence differs from complete immutable arrays')
        roles = dict(evidence=dict(path=target.name, sha256=sha(target)))
        target = output/('evidence-'+art+'.json')
        atomic_json(target, value.report, exclusive=True)
        roles['report'] = dict(path=target.name, sha256=sha(target))
        target = output/('canonical-input-'+art+'.npz')
        shutil.copyfile(spec['canonical_inputs'][art]['path'], target)
        if sha(target) != spec['canonical_inputs'][art]['sha256']:
            raise ValueError('canonical snapshot differs from accepted bytes')
        roles['canonical_input'] = dict(path=target.name, sha256=sha(target))
        files[art] = roles
        summaries[art] = {name: value.report[name] for name in
            ('candidate_pixels', 'observed_candidate_pixels', 'families', 'distinct_equations',
             'visible_source_occurrences', 'disabled_candidate_pixels', 'unseen_candidate_pixels')}
    verify_files(spec['input_bindings'])
    report = dict(status='complete_source_equation_census_no_queries', key=key, policy=POLICY,
        spec=spec, files=files, summaries=summaries, archive_comparison=comparisons,
        complete_original_passes=3, original_frames_per_pass=49,
        query_access=False, lp_access=False, renderer_invoked=False, acceptance_claim=False)
    atomic_json(output/'report.json', report, exclusive=True)
    item = dict(key=key, report_path=str((output/'report.json').resolve()),
        report_sha256=sha(output/'report.json'), summaries=summaries)
    verify_case_outputs(item, spec)
    print(key+': source equation families='+str(sum(v['families'] for v in summaries.values())), flush=True)
    return key, item


def verify_case_outputs(item, spec):
    path = Path(item['report_path']).resolve()
    bindings = {str(path): item['report_sha256']}
    verify_files(bindings)
    report = read(path)
    if (item['key'] != spec['key'] or report['key'] != spec['key'] or report['spec'] != spec
            or report['status'] != 'complete_source_equation_census_no_queries'
            or report['policy'] != POLICY or report['summaries'] != item['summaries']
            or report['complete_original_passes'] != 3 or report['original_frames_per_pass'] != 49
            or any(report[name] is not False for name in
                ('query_access', 'lp_access', 'renderer_invoked', 'acceptance_claim'))
            or set(report['files']) != {'a', 'b'} or set(report['archive_comparison']) != {'a', 'b'}):
        raise ValueError('complete source evidence output contract differs')
    for art, roles in report['files'].items():
        names = dict(evidence='evidence-'+art+'.npz', report='evidence-'+art+'.json',
                     canonical_input='canonical-input-'+art+'.npz')
        if set(roles) != set(names):
            raise ValueError('all source evidence roles required')
        for role, entry in roles.items():
            if entry['path'] != names[role] or set(entry) != {'path', 'sha256'}:
                raise ValueError('source evidence role differs')
            bindings[str(inside(entry['path'], path.parent))] = entry['sha256']
        if roles['canonical_input']['sha256'] != spec['canonical_inputs'][art]['sha256']:
            raise ValueError('canonical snapshot bytes changed')
        verify_files(bindings)
        detail = read(path.parent/names['report'])
        ids = [i for i in range(49) if spec['source_roster'][str(i)] == art]
        if (detail['drawing_id'] != art or detail['source_ids'] != ids
                or detail['source_hashes'] != {str(i): spec['source_hashes'][str(i)] for i in ids}
                or detail['zero_noise_confirmed'] is not spec['clean_confirmed']
                or detail['zero_noise_provenance'] != spec['clean_provenance']
                or detail['all_expected_originals_verified'] is not True
                or detail['local_shape'] != spec['local_shape'] or detail['screen_shape'] != spec['screen_shape']
                or any(detail[name] != value for name, value in SETTINGS.items())
                or any(detail[name] != count for name, count in item['summaries'][art].items())):
            raise ValueError('complete original provenance report differs')
        with np.load(path.parent/names['evidence'], allow_pickle=False) as arrays:
            if set(arrays.files) != EVIDENCE_FIELDS or arrays['source_ids'].tolist() != ids:
                raise ValueError('complete original evidence schema differs')
    verify_files(bindings)
    return bindings


def freeze_design(inputs, output):
    validate_pack(inputs['cases'])
    verify_files(inputs['bindings'])
    output.mkdir(parents=True, exist_ok=False)
    producers = freeze_producers(output, set(inputs['producers']) | NEW_PRODUCERS)
    if any(producers[name] != value for name, value in inputs['producers'].items()):
        raise ValueError('accepted source producer changed before census freeze')
    design = dict(status='frozen_all_twelve_before_original_access', policy=POLICY,
        cases=inputs['cases'], source_dependency_bindings=inputs['bindings'], producers=producers,
        accepted_run=inputs['accepted_run'], accepted_receipts=inputs['accepted_receipts'],
        corpus_sha256=inputs['corpus_sha256'], old_native_pixels_or_exports_replayed=False)
    atomic_json(output/'suite-design.json', design, exclusive=True)
    return design, sha(output/'suite-design.json')


def finish(output, design, design_hash, completed, started):
    validate_pack(completed)
    if set(completed) != set(design['cases']):
        raise ValueError('all twelve frozen cases must finish')
    bindings = {}
    for key, item in sorted(completed.items()):
        bindings = merge_bindings(bindings, verify_case_outputs(item, design['cases'][key]))
    verify_files(design['source_dependency_bindings'])
    verify_producers(output, design['producers'])
    if sha(output/'suite-design.json') != design_hash:
        raise ValueError('all-twelve source design changed')
    verify_files(bindings)
    report = dict(status='complete_source_only_census', policy=POLICY, cases=completed,
        suite_design_sha256=design_hash, output_bindings=bindings,
        all_twelve_source_contracts_frozen_before_original_access=True,
        all_original_rosters_verified=True, query_access=False, lp_access=False,
        renderer_invoked=False, acceptance_claim=False, elapsed_seconds=time.monotonic()-started)
    atomic_json(output/'report.json', report, exclusive=True)
    return report


def run(args):
    if type(args.workers) is not int or args.workers not in (1, 2):
        raise ValueError('one or two workers required')
    output = args.out.resolve()
    if output.exists():
        raise ValueError('fresh source census directory required; partial results are preserved')
    started = time.monotonic()
    inputs = load_inputs()
    design, design_hash = freeze_design(inputs, output)
    tasks = [(key, spec, output/'cases'/key) for key, spec in sorted(design['cases'].items())]
    completed = {}
    with ProcessPoolExecutor(max_workers=args.workers,
            mp_context=multiprocessing.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(collect_case, task) for task in tasks]):
            key, item = future.result()
            if key not in design['cases'] or key in completed or item['key'] != key:
                raise ValueError('duplicate or substituted source case completion')
            completed[key] = item
    return finish(output, design, design_hash, completed, started)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=(1, 2), default=1)
    run(parser.parse_args())
