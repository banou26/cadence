from collections import Counter
from contextlib import ExitStack
from dataclasses import fields
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cadence.contextual_buckets import fit_contextual_buckets
from cadence.contextual_composite import ContextualCompositeEvidence
from cadence.inverse_drawing import CompositeObservation
from probes import accepted_context_stream as stream
from probes.audit_occupancy_graph import array_sha
from probes.probe_v15_multiscene import SourceOnlyCase
from probes.regression_profile_stage import sha


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))


class ControlledSources:
    """Tiny synthetic sources; no native fixture or evaluation archive is used."""
    source_ids = tuple(range(49))
    drawing_ids = ('a', 'b')
    local_shape = screen_shape = (1, 5)

    def __init__(self, clean=True):
        self.clean = clean
        self.calls = Counter()
        self.changed = None
        self._occluder = (np.zeros((1, 5, 3), np.float32), np.zeros((1, 5), np.float32))
        self.observations = {}
        for i in self.source_ids:
            background = self.background_at(i/24)
            image = self.render(i/24)+(np.float32(0) if clean else np.float32(.5))
            self.observations[i] = CompositeObservation(i, self.drawing_id_at_source(i), i/24,
                image, background, np.eye(3), np.ones((1, 5), bool))

    def drawing_id_at_source(self, i):
        return 'a' if i < 25 else 'b'

    def background_at(self, time):
        source_id = min(48, int(np.floor(time*24+1e-9)))
        return np.repeat(np.array([[10, 5, 10+24*time, 10+source_id, 5]], np.float32)[..., None], 3, axis=2)

    def render(self, time):
        value = np.repeat(np.array([[64, 20, 0, 30, 40]], np.float32)[..., None], 3, axis=2)
        value[0, 2] = self.background_at(time)[0, 2]
        return value

    def source_observation(self, i):
        self.calls[i] += 1
        obs = self.observations[i]
        if self.changed == i:
            image = obs.image.copy()
            image[0, 0, 0] += 1
            obs = CompositeObservation(i, obs.drawing_id, obs.time, image, obs.background,
                obs.local_to_screen, obs.unoccluded)
        return SimpleNamespace(**vars(obs))

    def facade(self):
        return SourceOnlyCase(self.source_ids, self.drawing_ids, self.local_shape,
            self.screen_shape, self.source_observation, self.drawing_id_at_source)


def resources(path, clean=True):
    sources = ControlledSources(clean)
    hashes = {str(i): stream.observation_hash(obs) for i, obs in sources.observations.items()}
    drawings, states, contexts, buckets = {}, {}, {}, {}
    for stage in ('baseline', 'current'):
        drawings[stage], states[stage] = {}, {}
        for art in ('a', 'b'):
            alpha, premultiplied, supported = np.zeros((1, 5), np.float32), np.zeros((1, 5, 3), np.float32), np.zeros((1, 5), bool)
            if stage == 'current':
                alpha[0, 4], premultiplied[0, 4], supported[0, 4] = 1, 40, True
            drawings[stage][art] = dict(alpha=alpha, premultiplied=premultiplied,
                supported=supported, observation_count=np.full((1, 5), 25 if art == 'a' else 24, np.int64),
                information_ratio=np.zeros((1, 5), np.float64))
            states[stage][art] = np.zeros((1, 5), np.uint8)
    for art in ('a', 'b'):
        obs = [value for value in sources.observations.values() if value.drawing_id == art]
        count, first = np.zeros((1, 5), np.int64), np.full((1, 5), -1, np.int64)
        count[0, 0], first[0, 0] = len(obs), obs[0].source_id
        background, image = np.zeros((1, 5, 3), np.float32), np.zeros((1, 5, 3), np.float32)
        background[0, 0], image[0, 0] = obs[0].background[0, 0], obs[0].image[0, 0]
        contexts[art] = ContextualCompositeEvidence(art, tuple(value.source_id for value in obs),
            tuple(hashes[str(value.source_id)] for value in obs), count, first,
            background, image, count > 0, count > 0, clean, 'controlled source declaration')
        buckets[art] = fit_contextual_buckets(obs, (1, 5),
            candidate_mask=~drawings['current'][art]['supported'], zero_noise_confirmed=clean,
            zero_noise_provenance='controlled source declaration')
    files = {}
    for stage in drawings:
        for art in ('a', 'b'):
            target = path/(stage+'-'+art+'.npz')
            np.savez_compressed(target, **drawings[stage][art])
            files[stage+'-'+art] = dict(path=target.name, sha256=sha(target))
            target = path/(stage+'-diagnostics-'+art+'.npz')
            np.savez_compressed(target, state=states[stage][art])
            files[stage+'-diagnostics-'+art] = dict(path=target.name, sha256=sha(target))
    fit = dict(scene_id='entry', condition='clean' if clean else 'grain',
        fixture_kwargs=dict(scene_id='entry', screen_shape=[1, 5], noise_sigma=0 if clean else 1),
        source_hashes=hashes, local_shape=[1, 5], screen_shape=[1, 5], files=files,
        outside_known=dict(a=False, b=False))
    context = dict(key='entry-'+fit['condition'], clean_confirmed=clean,
        clean_provenance='controlled source declaration',
        source_roster={str(i): sources.drawing_id_at_source(i) for i in range(49)})
    prior, bucket = {'kind': 'prior'}, dict(independent_clean_confirmed=clean)
    paths = [path/(name+'.json') for name in ('context', 'prior', 'bucket', 'fit')]
    for target, value in zip(paths, (context, prior, bucket, fit)):
        write_json(target, value)
    row = paths[0], context, paths[1], prior, paths[2], bucket, paths[3], fit
    masks = {art: np.array([[False, False, True, False, False]]) for art in ('a', 'b')}
    return SimpleNamespace(sources=sources, row=row, drawings=drawings, states=states,
        contexts=contexts, buckets=buckets, prior=masks)


def prepare_control(data, *, context_passes=1):
    def prior_replay(_path, _meta, _base, _fit, facade):
        for _ in range(3):
            for i in facade.source_ids:
                assert isinstance(facade.source_observation(i), CompositeObservation)
        return data.prior, dict(status='controlled original replay')

    def bucket_replay(_path, _meta, _drawings, original):
        for art, evidence in data.buckets.items():
            evidence.verify_sources(original(art))
        return data.buckets

    def context_replay(facade, _fit, _contexts, identities):
        for _ in range(context_passes):
            for i in facade.source_ids:
                assert facade.source_observation(i).drawing_id == identities[i]

    with ExitStack() as stack:
        for name, value in dict(case_metadata=lambda *args: data.row[1],
                verify_prior_sources=prior_replay, load_arrays=lambda *args: (data.drawings, data.states),
                load_context=lambda *args: data.contexts, replay_buckets=bucket_replay,
                replay_context_sources=context_replay).items():
            stack.enter_context(patch.object(stream, name, value))
        return stream.prepare_accepted_context(data.row, data.sources.facade())


def references(path, data):
    """Direct expected float32 images/support; not produced by the stream."""
    result, bindings = {}, {}
    clean = data.sources.clean
    for stage in stream.REFERENCE_STAGES:
        target = path/stage
        target.mkdir()
        frames = []
        for index in range(121):
            source_id = index*24//60
            source = data.sources.observations[source_id]
            background = data.sources.background_at(index/60)
            baseline = np.clip(background.astype(np.float64)
                +(source.image.astype(np.float64)-source.background.astype(np.float64)), 0, 255).astype(np.float32)
            image = baseline.copy()
            known = np.array([[clean, False, False, False, True]])
            if clean and stage in ('v21', 'v23', 'v24'):
                known[0, 1] = True
            if clean and stage in ('v23', 'v24'):
                known[0, 2] = True
            if clean and stage == 'v24':
                known[0, 3] = True
            baseline_known = np.zeros((1, 5), bool)
            oracle = data.sources.render(index/60)+(np.float32(0) if clean else np.float32(.5))
            error = np.abs(image-oracle).max(-1)
            map_path = target/f'{index:05d}.npz'
            np.savez_compressed(map_path, error=error, known=known)
            bindings[str(map_path.resolve())] = sha(map_path)
            frames.append(dict(output_index=index, source_id=source_id,
                drawing_id=data.sources.drawing_id_at_source(source_id), query_translation=[0, 0],
                current_sha256=array_sha(image), support_sha256=array_sha(known),
                baseline_sha256=array_sha(baseline), baseline_support_sha256=array_sha(baseline_known),
                error_map=dict(path=map_path.name, sha256=sha(map_path))))
        report = dict(status='complete', scene_id='entry', condition=data.row[-1]['condition'],
            source_hashes=data.row[-1]['source_hashes'], fixture_kwargs=data.row[-1]['fixture_kwargs'],
            clock=dict(source_fps=24, source_frames=49, output_fps=60, output_frames=121), frames=frames)
        report_path = target/'report.json'
        write_json(report_path, report)
        bindings[str(report_path.resolve())] = sha(report_path)
        result[stage] = report_path, report
    return result, bindings


class AcceptedContextStreamTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.data = resources(self.path)

    def test_source_preparation_normalizes_all49_in_seven_passes_without_target(self):
        prepared = prepare_control(self.data)
        self.assertEqual(set(self.data.sources.calls.values()), {7})
        self.assertEqual(len(self.data.sources.calls), 49)
        self.assertEqual(prepared.source_report['inherited_original_passes'], 7)
        self.assertFalse(prepared.source_report['target_capability_received'])
        self.assertEqual(prepared.identities, tuple(self.data.sources.drawing_id_at_source(i) for i in range(49)))
        for stage in prepared.drawings:
            for art in ('a', 'b'):
                for name, value in prepared.drawings[stage][art].items():
                    self.assertEqual(value.tobytes(), self.data.drawings[stage][art][name].tobytes())
                    with self.assertRaises(ValueError):
                        value.setflags(write=True)

    def test_all121_frames_match_direct_reference_and_candidate_has_no_oracle(self):
        prepared = prepare_control(self.data)
        refs, bindings = references(self.path, self.data)
        frames = list(stream.iter_accepted_context(prepared, self.data.sources, refs, reference_bindings=bindings))
        self.assertEqual(len(frames), 121)
        self.assertEqual(sum(frame.source_changed for frame in frames), 49)
        self.assertEqual(sum(frame.coincident_original for frame in frames), 25)
        for frame in frames:
            view = frame.candidate
            self.assertEqual(array_sha(view.image), refs['v24'][1]['frames'][view.output_index]['current_sha256'])
            self.assertTrue(view.supported.all())
            if frame.coincident_original:
                self.assertEqual(view.image.tobytes(), frame.original_rgb.tobytes())
            for name in ('oracle', 'accepted_error', 'baseline_rgb', 'truth', 'source', 'referee'):
                self.assertFalse(hasattr(view, name))
            for field in fields(view):
                value = getattr(view, field.name)
                self.assertFalse(callable(value))
                if isinstance(value, np.ndarray):
                    with self.assertRaises(ValueError):
                        value.setflags(write=True)
        self.assertEqual(set(self.data.sources.calls.values()), {8})

    def test_current_context_is_whole_composite_before_residual(self):
        prepared = prepare_control(self.data)
        source = self.data.sources.observations[0]
        front_p, front_a = self.data.sources._occluder
        image, known = stream._predict(prepared, 'current', 'a', np.array([0, 0]),
            source.background, source.unoccluded, front_p, front_a)
        self.assertEqual(image[0, 0].tobytes(), source.image[0, 0].tobytes())
        self.assertTrue(known[0, 0])
        self.assertEqual(prepared.drawings['current']['a']['alpha'][0, 0], 0)
        self.assertFalse(prepared.drawings['current']['a']['supported'][0, 0])

    def test_current_context_obeys_query_occlusion_and_integer_crop(self):
        prepared = prepare_control(self.data)
        source = self.data.sources.observations[0]
        front_p, front_a = (value.copy() for value in self.data.sources._occluder)
        front_p[0, 0], front_a[0, 0] = 15, .5
        image, known = stream._predict(prepared, 'current', 'a', np.array([0, 0]),
            source.background, front_a == 0, front_p, front_a)
        np.testing.assert_array_equal(image[0, 0], [20, 20, 20])
        self.assertFalse(known[0, 0])
        front_p[:], front_a[:] = 0, 0
        image, known = stream._predict(prepared, 'current', 'a', np.array([-1, 0]),
            source.background, front_a == 0, front_p, front_a)
        self.assertTrue(known[0, 3])
        np.testing.assert_array_equal(image[0, 3], [40, 40, 40])
        self.assertFalse(known[0, 4])

    def test_grain_chain_is_byte_exact_noop(self):
        self.data = resources(self.path, clean=False)
        prepared = prepare_control(self.data)
        refs, bindings = references(self.path, self.data)
        for frame in stream.iter_accepted_context(prepared, self.data.sources, refs, reference_bindings=bindings):
            index = frame.candidate.output_index
            self.assertEqual(array_sha(frame.candidate.image), refs['v16'][1]['frames'][index]['current_sha256'])
            self.assertEqual(array_sha(frame.candidate.supported), refs['v16'][1]['frames'][index]['support_sha256'])

    def test_each_inherited_frame_or_map_failure_stops_before_next_addition(self):
        prepared = prepare_control(self.data)
        refs, bindings = references(self.path, self.data)
        guards = dict(v16='apply_exact_bucket_fill', v21='overlay_clean_null_prior',
            v23='overlay_singleton_context')
        for stage, next_function in guards.items():
            path, report = refs[stage]
            original = report['frames'][0]['current_sha256']
            report['frames'][0]['current_sha256'] = '0'*64
            write_json(path, report)
            bindings[str(path.resolve())] = sha(path)
            with self.subTest(stage=stage), patch.object(stream, next_function,
                    side_effect=AssertionError('next addition must not run')) as called:
                with self.assertRaisesRegex(ValueError, 'accepted original/artwork/geometry/RGB/support'):
                    next(stream.iter_accepted_context(prepared, self.data.sources, refs, reference_bindings=bindings))
                called.assert_not_called()
            report['frames'][0]['current_sha256'] = original
            write_json(path, report)
            bindings[str(path.resolve())] = sha(path)
        path, report = refs['v24']
        item = report['frames'][0]['error_map']
        map_path = path.parent/item['path']
        np.savez_compressed(map_path, error=np.ones((1, 5), np.float32), known=np.ones((1, 5), bool))
        item['sha256'] = sha(map_path)
        bindings[str(map_path.resolve())] = sha(map_path)
        write_json(path, report)
        bindings[str(path.resolve())] = sha(path)
        with patch.object(stream, 'CandidateContextView', side_effect=AssertionError('candidate must not exist')) as called:
            with self.assertRaisesRegex(ValueError, 'accepted full error/support map'):
                next(stream.iter_accepted_context(prepared, self.data.sources, refs, reference_bindings=bindings))
            called.assert_not_called()

    def test_missing_or_changed_reference_binding_fails_before_target_access(self):
        prepared = prepare_control(self.data)
        refs, bindings = references(self.path, self.data)
        target_forbidden = SimpleNamespace()
        with self.assertRaisesRegex(ValueError, 'references are required'):
            next(stream.iter_accepted_context(prepared, target_forbidden,
                {key: value for key, value in refs.items() if key != 'v16'}, reference_bindings=bindings))
        bindings.pop(str(refs['v24'][0].resolve()))
        with self.assertRaises(ValueError):
            next(stream.iter_accepted_context(prepared, target_forbidden, refs, reference_bindings=bindings))

    def test_changed_source_and_canonical_input_fail_before_exposure(self):
        prepared = prepare_control(self.data)
        refs, bindings = references(self.path, self.data)
        self.data.sources.changed = 0
        with patch.object(stream, 'CandidateContextView', side_effect=AssertionError('no candidate')) as called:
            with self.assertRaisesRegex(ValueError, 'fingerprint differs'):
                next(stream.iter_accepted_context(prepared, self.data.sources, refs, reference_bindings=bindings))
            called.assert_not_called()
        self.data.sources.changed = None
        target = self.path/self.data.row[-1]['files']['current-a']['path']
        target.write_bytes(b'changed accepted input')
        with self.assertRaises(ValueError):
            next(stream.iter_accepted_context(prepared, SimpleNamespace(), refs, reference_bindings=bindings))

    def test_bad_source_metadata_roster_and_extra_target_api_rejected(self):
        with self.assertRaises(ValueError):
            stream.prepare_accepted_context(self.data.row, self.data.sources)
        self.data.row[1]['source_roster']['0'] = 'b'
        write_json(self.data.row[0], self.data.row[1])
        with self.assertRaisesRegex(ValueError, 'roster'):
            prepare_control(self.data)
        self.assertFalse(self.data.sources.calls)

    def test_source_hash_check_is_not_rebound_by_caller_metadata_mutation(self):
        prepared = prepare_control(self.data)
        self.data.sources.changed = 0
        changed = CompositeObservation(**vars(self.data.sources.source_observation(0)))
        self.data.row[-1]['source_hashes']['0'] = stream.observation_hash(changed)
        with self.assertRaisesRegex(ValueError, 'fingerprint differs'):
            prepared.source.source_observation(0)

    def test_wrong_bound_source_clock_and_incomplete_replay_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'seven-pass'):
            prepare_control(self.data, context_passes=0)
        old = self.data.sources.observations[0]
        changed = CompositeObservation(0, old.drawing_id, 1e-5, old.image,
            old.background, old.local_to_screen, old.unoccluded)
        self.data.sources.observations[0] = changed
        self.data.row[-1]['source_hashes']['0'] = stream.observation_hash(changed)
        write_json(self.data.row[-2], self.data.row[-1])
        with self.assertRaisesRegex(ValueError, 'clock or fingerprint'):
            prepare_control(self.data)

    def test_full_exhaustion_rechecks_frozen_reference_bytes(self):
        prepared = prepare_control(self.data)
        refs, bindings = references(self.path, self.data)
        iterator = stream.iter_accepted_context(prepared, self.data.sources, refs, reference_bindings=bindings)
        for _ in range(121):
            next(iterator)
        refs['v24'][0].write_bytes(b'changed after last frame')
        with self.assertRaises(ValueError):
            next(iterator)


if __name__ == '__main__':
    unittest.main()
