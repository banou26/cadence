"""Freeze unchanged recovery policies on distinct HD scenes before evaluation."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import gc
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from probes.probe_hd_occupancy_graph import write_json
from probes.probe_v8_full_input_covariance import _hash_file
from probes.v15_null_stage import FIELDS, SETTINGS as NULL_SETTINGS, apply_null_stage


SCENES = ('platform', 'desk', 'coast')
ROLES = dict(platform='development', desk='heldout', coast='heldout')


@dataclass(frozen=True)
class SourceOnlyCase:
    """Only source observations and supplied geometry metadata cross into fitting."""
    source_ids: tuple
    drawing_ids: tuple
    local_shape: tuple
    screen_shape: tuple
    source_observation: object
    drawing_id_at_source: object


def source_only(case):
    return SourceOnlyCase(tuple(case.source_ids), tuple(case.drawing_ids),
        tuple(case.local_shape), tuple(case.screen_shape), case.source_observation,
        case.drawing_id_at_source)


def specs(screen_shape=(1080, 1920)):
    return [dict(key=scene+'-'+condition, scene_id=scene, condition=condition,
        role=ROLES[scene], fixture_kwargs=dict(scene_id=scene, noise_sigma=sigma,
            screen_shape=list(screen_shape)))
        for scene in SCENES for condition, sigma in (('clean', 0.), ('grain', 1.7))]


def producer_names():
    return sorted({str(path.relative_to(ROOT)) for folder in ('cadence', 'probes', 'eval')
                   for path in (ROOT/folder).rglob('*.py')} | {'tools/playback.py'})


def freeze_producers(out):
    records = {}
    for name in producer_names():
        target = out/'producers'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, target)
        records[name] = _hash_file(target)
        if _hash_file(ROOT/name) != records[name]:
            raise ValueError('producer changed during snapshot: '+name)
    return records


def verify_producers(out, records):
    for name, expected in records.items():
        if _hash_file(ROOT/name) != expected or _hash_file(out/'producers'/name) != expected:
            raise ValueError('producer changed during suite fitting: '+name)


def save_arrays(directory, name, content):
    path = directory/(name+'.npz')
    np.savez_compressed(path, **content)
    return dict(path=path.name, sha256=_hash_file(path))


def freeze_case(spec, directory, case, fit, current, diagnostics, null_report):
    files, reports, outside = {}, {'baseline': {}, 'current': {}}, {}
    for identity in case.drawing_ids:
        for label, drawings, states in (
                ('baseline', fit.current_color, fit.diagnostics_color),
                ('current', current, diagnostics)):
            drawing = drawings[identity]
            files[label+'-'+identity] = save_arrays(directory, label+'-'+identity,
                {name: getattr(drawing, name) for name in FIELDS})
            files[label+'-diagnostics-'+identity] = save_arrays(directory, label+'-diagnostics-'+identity,
                {name: value for name, value in states[identity].items() if isinstance(value, np.ndarray)})
            reports[label][identity] = drawing.report
            if label == 'baseline':
                outside[identity] = bool(drawing.outside_known)
            elif outside[identity] != bool(drawing.outside_known):
                raise ValueError('null stage changed exterior support')
    bound = {str(path.resolve()): _hash_file(path) for folder in ('pipeline', 'null')
             for path in (directory/folder).rglob('*') if path.is_file()}
    write_json(directory/'fit-frozen.json', dict(spec, status='frozen_before_any_target_scoring',
        source_hashes=fit.source_hashes, files=files, reports=reports, outside_known=outside,
        imported_files=bound, local_shape=list(case.local_shape), screen_shape=list(case.screen_shape),
        supplied_context='clean below-layer RGB, binary unoccluded support, canonical canvas, drawing IDs and integer geometry',
        all49_fit_inputs=True, heldout_source_ids=[],
        baseline_semantics='fresh v12 endpoint-preserving stage on this scene',
        current_semantics='same fresh pipeline plus unchanged v14 empirical null-domain stage',
        changed_pixels=null_report['changed_pixels'], target_artwork_access_by_fitter=False,
        source_only_observation_facade=True))


def run_case(spec, out, producers, design_hash):
    from eval.multiscene_fixture import make_multiscene_case
    from probes.v15_scene_pipeline import fit_scene

    cv2.setNumThreads(2)
    out = Path(out)
    key = spec['key']
    directory = out/'cases'/key
    directory.mkdir(parents=True)
    def progress(row):
        print(json.dumps(dict(case=key, **row)), flush=True)
    case = make_multiscene_case(**spec['fixture_kwargs'])
    progress(dict(stage='begin_fresh_scene', local_shape=list(case.local_shape)))
    fit = fit_scene(source_only(case), directory/'pipeline', scene_id=key, progress=progress)
    current, diagnostics, null_report = apply_null_stage(fit, directory/'null', progress=progress)
    freeze_case(spec, directory, case, fit, current, diagnostics, null_report)
    relative = str((directory/'fit-frozen.json').relative_to(out))
    binding = dict(fit_path=relative, fit_sha256=_hash_file(out/relative))
    verify_producers(out, producers)
    if _hash_file(out/'suite-design.json') != design_hash:
        raise ValueError('suite settings changed during fitting')
    progress(dict(stage='scene_frozen', changed_pixels=null_report['changed_pixels']))
    del fit, current, diagnostics, case
    gc.collect()
    return key, binding


def run(out, *, screen_shape=(1080, 1920), workers=3):
    from eval.multiscene_fixture import SCENE_SPECS
    from probes.v15_scene_pipeline import fit_scene, SETTINGS as PIPELINE_SETTINGS

    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    producers = freeze_producers(out)
    planned = specs(screen_shape)
    write_json(out/'suite-design.json', dict(cases=planned, scene_declarations=SCENE_SPECS,
        pipeline_settings=PIPELINE_SETTINGS, null_settings=NULL_SETTINGS, producers=producers,
        unchanged_policy_transfer=True, algorithm_tuned_on_new_scenes=False,
        development_scene='platform', heldout_scenes=['desk', 'coast'],
        target_scoring_begins_only_after_all_six_fits=True,
        all_source_observations_are_fit_inputs=True,
        scene_holdout_is_not_source_frame_holdout=True,
        concurrent_independent_cases=workers,
        automatic_real_anime_decomposition=False))
    design_hash = _hash_file(out/'suite-design.json')
    completed = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_case, spec, out, producers, design_hash) for spec in planned]
        for future in as_completed(futures):
            key, binding = future.result()
            completed[key] = binding
    for row in completed.values():
        if _hash_file(out/row['fit_path']) != row['fit_sha256']:
            raise ValueError('earlier scene changed before global candidate freeze')
    write_json(out/'all-fits-frozen.json', dict(status='complete', cases=completed,
        suite_design_path='suite-design.json', suite_design_sha256=design_hash, producers=producers,
        all_candidates_fixed_before_any_oracle_scoring=True,
        all_expected_scenes_present=len(completed) == 6))
    print(json.dumps(dict(stage='all_six_scene_candidates_frozen', directory=str(out))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.out)
