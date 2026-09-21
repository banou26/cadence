"""Freeze exact-clean bucket evidence for the unchanged twelve-scene pack.

The accepted V16 coefficient/context archives are inputs, never modified.
No query artwork, intermediate truth, or output error coordinates enter fitting.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import multiprocessing
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np

from cadence.contextual_buckets import fit_contextual_buckets
from probes.diagnose_profile_contexts import _frozen_suite as _archived_suite
from probes.probe_v15_multiscene import source_only
from probes.regression_profile_stage import read, sha
from probes.run_regression import ROOT, atomic_json, validate_pack, zero_noise_contract
from probes.v15_scene_pipeline import SceneStream


POLICY = dict(schema='exact_clean_background_buckets_v1', minimum_views=2,
    candidate_mask='complement of accepted V16 canonical supported mask',
    evidence='same-art, unoccluded, exact float32 BGR background and image buckets',
    clean_contract='independent explicit clean declaration and reliable measured zero covariance',
    update='fill only V16 output-unsupported and currently unoccluded exact query buckets',
    held_composite='actual independently clean original image; exact zero residual',
    existing_supported_unchanged=True, grain_pixels_and_support_unchanged=True,
    coefficient_arrays_unchanged=True, source_only_fitting=True,
    contextual_rgb_not_rgba=True)
NEW_PRODUCERS = {
    'cadence/contextual_buckets.py', 'eval/test_contextual_buckets.py',
    'probes/run_bucket_regression.py', 'probes/audit_bucket_regression.py',
    'eval/test_bucket_regression.py', 'probes/diagnose_profile_contexts.py',
    'probes/source_context_diagnostic.py', 'probes/regression_profile_stage.py',
    'tools/layered.py',
}


def _frozen_suite(directory):
    """Verify archived inputs without exporting their import path to workers."""
    paths = sys.path.copy()
    try:
        return _archived_suite(directory)
    finally:
        sys.path[:] = paths


def verify_files(bindings):
    """Recheck immutable file bytes; duplicate conflicts are checked at assembly."""
    for name, expected in bindings.items():
        if sha(name) != expected:
            raise ValueError('bound file changed: '+name)


def freeze_producers(directory, names):
    """Copy the old runtime closure plus this experiment's explicit additions."""
    result = {}
    for name in sorted(names):
        source, target = ROOT/name, directory/'producers'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        expected = sha(source)
        shutil.copyfile(source, target)
        if sha(target) != expected or sha(source) != expected:
            raise ValueError('producer changed while being copied: '+name)
        result[name] = expected
    return result


def verify_producers(directory, producers):
    verify_files({str(ROOT/name): digest for name, digest in producers.items()})
    verify_files({str(directory/'producers'/name): digest for name, digest in producers.items()})


def case_contract(base_path, fit):
    """Recheck the existing clean declaration using its original source calibration."""
    cache_path = Path(fit['upstream_cache']['current'])
    cache = read(cache_path)
    calibration = cache['files']['calibration']
    path = cache_path.parent/calibration['path']
    if sha(path) != calibration['sha256']:
        raise ValueError('source noise calibration changed')
    confirmed = zero_noise_contract(fit, read(path))
    if confirmed != fit['contextual_zero_noise_confirmed']:
        raise ValueError('accepted clean contract differs from original calibration')
    return confirmed, fit['contextual_contract_provenance'] if confirmed else None


def fit_case(task):
    key, base_path, fit, output = task
    from eval.regression_fixture import make_regression_case
    cv2.setNumThreads(2)
    output.mkdir(parents=True, exist_ok=False)
    case = source_only(make_regression_case(**fit['fixture_kwargs']))
    stream = SceneStream(case)
    stream.freeze()
    if {str(key): value for key, value in stream.expected.items()} != fit['source_hashes']:
        raise ValueError('bucket original sources differ from accepted input')
    confirmed, provenance = case_contract(base_path, fit)
    files, reports = {}, {}
    for identity in case.drawing_ids:
        item = fit['files']['current-'+identity]
        current_path = base_path.parent/item['path']
        if sha(current_path) != item['sha256']:
            raise ValueError('accepted canonical drawing changed')
        with np.load(current_path, allow_pickle=False) as arrays:
            mask = ~arrays['supported']
        evidence = fit_contextual_buckets(stream(identity), case.local_shape,
            candidate_mask=mask, zero_noise_confirmed=confirmed,
            zero_noise_provenance=provenance, minimum_views=POLICY['minimum_views'])
        archive = output/('buckets-'+identity+'.npz')
        np.savez_compressed(archive, **evidence.to_arrays())
        files[identity] = dict(path=archive.name, sha256=sha(archive))
        reports[identity] = evidence.summary()
        del evidence, mask
    stream.verify()
    record = dict(status='frozen_before_any_target_scoring', key=key, policy=POLICY,
        base_fit_path=str(base_path), base_fit_sha256=sha(base_path),
        source_hashes=fit['source_hashes'], fixture_kwargs=fit['fixture_kwargs'],
        independent_clean_confirmed=confirmed, files=files, reports=reports,
        source_only_observation_facade=True, target_artwork_access_by_fitter=False)
    atomic_json(output/'fit-frozen.json', record, exclusive=True)
    print(key+': bucket evidence frozen', flush=True)
    del stream, case
    gc.collect()
    return key, dict(fit_path=str((output/'fit-frozen.json').resolve()),
                     fit_sha256=sha(output/'fit-frozen.json'))


def run(args):
    """Freeze every case before delegating rendering to the independent audit."""
    start = time.monotonic()
    output, base = args.out.resolve(), args.base.resolve()
    if output.exists() or type(args.workers) is not int or args.workers not in (1, 2, 3):
        raise ValueError('fresh output directory and one to three workers required')
    marker, cases, base_bindings = _frozen_suite(base)
    validate_pack(cases)
    output.mkdir(parents=True)
    producers = freeze_producers(output, set(marker['producers']) | NEW_PRODUCERS)
    design = dict(policy=POLICY, base=str(base), base_files=base_bindings,
        corpus_sha256=marker['corpus_sha256'], producers=producers,
        cases=sorted(cases), all_twelve_cases_required=True,
        reference=str((base/'review').resolve()), automatic_real_anime_decomposition=False)
    atomic_json(output/'suite-design.json', design, exclusive=True)
    design_hash = sha(output/'suite-design.json')
    tasks = [(key, path, fit, output/'cases'/key) for key, (path, fit) in sorted(cases.items())]
    completed = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(fit_case, task) for task in tasks]
        for future in as_completed(futures):
            key, result = future.result()
            completed[key] = result
    validate_pack(completed)
    verify_files(base_bindings)
    verify_producers(output, producers)
    if sha(output/'suite-design.json') != design_hash:
        raise ValueError('bucket design changed during source analysis')
    for result in completed.values():
        verify_files({result['fit_path']: result['fit_sha256']})
        fit = read(result['fit_path'])
        verify_files({str(Path(result['fit_path']).parent/item['path']): item['sha256']
                      for item in fit['files'].values()})
    atomic_json(output/'all-fits-frozen.json', dict(status='complete', cases=completed,
        suite_design_sha256=design_hash, producers=producers, policy=POLICY,
        all_candidates_fixed_before_any_oracle_scoring=True,
        elapsed_seconds=time.monotonic()-start), exclusive=True)
    print('All twelve bucket candidates frozen before rendering', flush=True)
    if not args.fit_only:
        from probes.audit_bucket_regression import run as audit
        audit(argparse.Namespace(run=output, out=output/'review', workers=args.workers, video=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--base', type=Path, default=ROOT/'work/regression/runs/v16-context-v2-gates')
    parser.add_argument('--workers', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument('--fit-only', action='store_true')
    run(parser.parse_args())
