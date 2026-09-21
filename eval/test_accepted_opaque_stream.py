from dataclasses import fields, replace
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import MappingProxyType
import unittest
from unittest.mock import patch

import numpy as np

from cadence.clean_opaque_components import CleanOpaqueComponentResult
from cadence.contextual_composite import observation_fingerprint
from cadence.inverse_drawing import CompositeObservation, _readonly
from eval.test_accepted_context_stream import prepare_control, references, resources, write_json
from eval.test_post_accepted_overlay_audit import controlled_frames
from probes import accepted_opaque_stream as wrapper
from probes.accepted_context_stream import CandidateContextView, _immutable, _plain
from probes.audit_occupancy_graph import array_sha
from probes.regression_profile_stage import sha


def proposals():
    """Synthetic immutable proposals for wrapper controls, not source recovery."""
    mask = np.array([[True, False, False, False, False]])
    paint = np.zeros((1, 5, 3), np.float32)
    paint[0, 0] = 64
    value = CleanOpaqueComponentResult(MappingProxyType(dict(
        proposal=_readonly(mask), source_rgb=_readonly(paint))), '{}')
    return dict(a=value, b=value)


def direct_v25(path, data, frames):
    """Direct constant-original copy; never calls the V25 candidate or wrapper."""
    path.mkdir()
    report = dict(status='complete', scene_id='entry', condition=data.row[-1]['condition'],
        source_hashes=data.row[-1]['source_hashes'], fixture_kwargs=data.row[-1]['fixture_kwargs'],
        clock=dict(source_fps=24, source_frames=49, output_fps=60, output_frames=121), frames=[])
    bindings = {}
    for index, frame in enumerate(frames):
        view = frame.candidate
        image, known = view.image.copy(), view.supported.copy()
        added = int(data.sources.clean and not known[0, 0] and view.unoccluded[0, 0])
        if added:
            image[0, 0], known[0, 0] = data.sources.observations[view.source_id].image[0, 0], True
        target = path/f'{index:05d}.npz'
        np.savez_compressed(target, error=np.abs(image-frame.oracle).max(-1), known=known)
        bindings[str(target)] = sha(target)
        report['frames'].append(dict(output_index=index, source_id=view.source_id,
            drawing_id=view.drawing_id, query_translation=view.position.tolist(),
            current_sha256=array_sha(image), support_sha256=array_sha(known),
            baseline_sha256=array_sha(frame.baseline_rgb),
            baseline_support_sha256=array_sha(frame.baseline_supported),
            accepted_sha256=array_sha(view.image), accepted_support_sha256=array_sha(view.supported),
            added_pixels=added, coincident_original=frame.coincident_original,
            error_map=dict(path=target.name, sha256=sha(target))))
    target = path/'report.json'
    write_json(target, report)
    bindings[str(target)] = sha(target)
    return (target, report), bindings


def no_op_v25(path, v24):
    """Copy independently generated V24 expected bytes, without replay output."""
    path.mkdir()
    source_path, old = v24
    report, bindings = json.loads(json.dumps(old)), {}
    for row in report['frames']:
        target = path/row['error_map']['path']
        copyfile(source_path.parent/row['error_map']['path'], target)
        bindings[str(target)] = sha(target)
        row.update(accepted_sha256=row['current_sha256'],
            accepted_support_sha256=row['support_sha256'], added_pixels=0,
            coincident_original=row['output_index'] % 5 == 0)
    target = path/'report.json'
    write_json(target, report)
    bindings[str(target)] = sha(target)
    return (target, report), bindings


class AcceptedOpaqueStreamTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.data = resources(self.path)
        self.prepared = prepare_control(self.data)
        self.frames = list(controlled_frames(self.data))
        self.proposals = proposals()
        self.evidence = self.path/'opaque.npz'
        np.savez_compressed(self.evidence, **self.proposals['a'].to_arrays())
        self.opaque_bindings = {str(self.evidence): sha(self.evidence)}
        self.v25, self.bindings = direct_v25(self.path/'v25', self.data, self.frames)

    def iterator(self, *, prepared=None, refs=None):
        return wrapper.iter_accepted_opaque(self.prepared if prepared is None else prepared,
            self.data.sources, {} if refs is None else refs, reference_bindings=self.bindings,
            proposals=self.proposals, opaque_bindings=self.opaque_bindings, v25_reference=self.v25)

    def run_mocked(self, frames=None, *, prepared=None):
        with patch.object(wrapper, 'iter_accepted_context',
                return_value=iter(self.frames if frames is None else frames)):
            return list(self.iterator(prepared=prepared))

    def rebind_report(self):
        write_json(*self.v25)
        self.bindings[str(self.v25[0])] = sha(self.v25[0])

    def test_all121_guarded_pairs_keep_referee_fields_and_restrict_candidate(self):
        values = self.run_mocked()
        self.assertEqual(len(values), 121)
        self.assertEqual(set(self.data.sources.calls.values()), {8})
        for original, (frame, packet) in zip(self.frames, values, strict=True):
            self.assertIs(packet.accepted, frame.candidate)
            self.assertEqual({field.name for field in fields(packet)},
                {'accepted', 'source', 'source_fingerprint'})
            self.assertEqual(type(packet.source), CompositeObservation)
            self.assertEqual(packet.source_fingerprint, observation_fingerprint(packet.source))
            self.assertEqual(packet.source.image.tobytes(), original.original_rgb.tobytes())
            self.assertTrue(frame.candidate.supported[0, 0])
            for name in ('original_rgb', 'oracle', 'baseline_rgb', 'baseline_supported'):
                self.assertIs(getattr(frame, name), getattr(original, name))
                self.assertFalse(hasattr(packet, name))
            for obj in (packet, packet.accepted, packet.source):
                for field in fields(obj):
                    value = getattr(obj, field.name)
                    self.assertFalse(callable(value))
                    if isinstance(value, np.ndarray):
                        with self.assertRaises(ValueError):
                            value.setflags(write=True)
            with self.assertRaises((AttributeError, TypeError)):
                packet.oracle = frame.oracle

    def test_unchanged_real_v24_stream_matches_independent_v25_clean_and_grain(self):
        for clean in (True, False):
            with self.subTest(clean=clean), TemporaryDirectory() as directory:
                root = Path(directory)
                data = resources(root, clean=clean)
                prepared = prepare_control(data)
                refs, bindings = references(root, data)
                v25, extra = no_op_v25(root/'v25', refs['v24'])
                bindings.update(extra)
                pairs = list(wrapper.iter_accepted_opaque(prepared, data.sources, refs,
                    reference_bindings=bindings, proposals=self.proposals,
                    opaque_bindings=self.opaque_bindings, v25_reference=v25))
                self.assertEqual(len(pairs), 121)
                self.assertEqual(set(data.sources.calls.values()), {9})
                self.assertEqual(sum(frame.coincident_original for frame, _ in pairs), 25)
                for frame, packet in pairs:
                    row = v25[1]['frames'][frame.candidate.output_index]
                    self.assertEqual(array_sha(frame.candidate.image), row['current_sha256'])
                    self.assertEqual(array_sha(frame.candidate.supported), row['support_sha256'])
                    self.assertEqual(packet.source.source_id, frame.candidate.source_id)

    def test_updated_error_uses_v25_image_not_previous_error(self):
        frame = self.frames[1]
        image = frame.candidate.image.copy()
        image[0, 0] += np.float32(1)
        frame = replace(frame, candidate=replace(frame.candidate, image=_readonly(image)),
            accepted_error=_readonly(np.abs(image-frame.oracle).max(-1)))
        self.frames[1] = frame
        self.v25, self.bindings = direct_v25(self.path/'corrected', self.data, self.frames)
        pairs = self.run_mocked()
        self.assertEqual(frame.accepted_error[0, 0], 1)
        self.assertEqual(pairs[1][0].accepted_error[0, 0], 0)
        self.assertEqual(pairs[1][0].candidate.image[0, 0].tobytes(),
            self.data.sources.observations[0].image[0, 0].tobytes())

    def test_frozen_opaque_callback_receives_only_candidate_context(self):
        seen, actual = [], wrapper.opaque_candidate

        def record(*args, **kwargs):
            candidate = actual(*args, **kwargs)

            def apply(view):
                seen.append(view)
                self.assertEqual(type(view), CandidateContextView)
                self.assertFalse(hasattr(view, 'oracle'))
                self.assertFalse(hasattr(view, 'source'))
                return candidate(view)
            return apply

        with patch.object(wrapper, 'opaque_candidate', side_effect=record):
            self.run_mocked()
        self.assertEqual(len(seen), 121)

    def test_full_rgb_support_and_baseline_hashes_fail_before_first_yield(self):
        row = self.v25[1]['frames'][0]
        for field in ('current_sha256', 'support_sha256', 'baseline_sha256',
                'baseline_support_sha256', 'accepted_sha256', 'accepted_support_sha256'):
            with self.subTest(field=field):
                previous, row[field] = row[field], '0'*64
                self.rebind_report()
                with self.assertRaises(ValueError):
                    self.run_mocked()
                row[field] = previous
        self.rebind_report()

    def test_full_map_values_checked_even_when_changed_map_hash_is_rebound(self):
        row = self.v25[1]['frames'][0]
        target = self.v25[0].parent/row['error_map']['path']
        with np.load(target, allow_pickle=False) as archive:
            original = {name: archive[name] for name in archive.files}
        for name in ('error', 'known'):
            with self.subTest(array=name):
                arrays = {key: value.copy() for key, value in original.items()}
                arrays[name][0, 2] = 1 if name == 'error' else True
                np.savez_compressed(target, **arrays)
                row['error_map']['sha256'] = self.bindings[str(target)] = sha(target)
                self.rebind_report()
                with self.assertRaisesRegex(ValueError, 'full error/support map'):
                    self.run_mocked()

    def test_missing_or_out_of_order_map_binding_rejected_before_inherited_stream(self):
        row = self.v25[1]['frames'][120]
        target = self.v25[0].parent/row['error_map']['path']
        del self.bindings[str(target)]
        with patch.object(wrapper, 'iter_accepted_context') as inherited:
            with self.assertRaisesRegex(ValueError, 'ordered V25'):
                list(self.iterator())
            inherited.assert_not_called()
        self.bindings[str(target)] = sha(target)
        row['output_index'] = 119
        self.rebind_report()
        with self.assertRaisesRegex(ValueError, 'ordered'):
            self.run_mocked()

    def test_unbound_report_incomplete_report_and_foreign_source_metadata_refused(self):
        original = json.loads(json.dumps(self.v25[1]))
        for field, bad in (('status', 'running'), ('source_hashes', {}), ('frames', [])):
            with self.subTest(field=field):
                self.v25[1][field] = bad
                self.rebind_report()
                with self.assertRaises((ValueError, KeyError)):
                    self.run_mocked()
                self.v25[1][field] = original[field]
        self.rebind_report()
        del self.bindings[str(self.v25[0])]
        with self.assertRaises(ValueError):
            self.run_mocked()

    def test_changed_opaque_artifact_rejected_before_source_or_query(self):
        self.evidence.write_bytes(b'changed evidence')
        before = dict(self.data.sources.calls)
        with patch.object(wrapper, 'iter_accepted_context') as inherited:
            with self.assertRaises(ValueError):
                list(self.iterator())
            inherited.assert_not_called()
        self.assertEqual(before, dict(self.data.sources.calls))

    def test_all_proposal_arrays_must_be_immutable_and_art_roster_complete(self):
        self.proposals['a'] = CleanOpaqueComponentResult(
            dict(proposal=np.zeros((1, 5), bool)), '{}')
        with self.assertRaisesRegex(ValueError, 'immutable opaque'):
            self.run_mocked()
        self.proposals = {}
        with self.assertRaises(ValueError):
            self.run_mocked()

    def test_source_mutation_fails_before_restricted_view(self):
        self.data.sources.changed = 0
        with self.assertRaisesRegex(ValueError, 'fingerprint differs'):
            self.run_mocked()

    def test_source_clock_art_geometry_and_positive_labels_are_rechecked(self):
        obs = self.data.sources.observations[0]
        translated = obs.local_to_screen.copy()
        translated[0, 2] = 1
        for changes in (dict(time=.1), dict(drawing_id='b'), dict(local_to_screen=translated),
                dict(known_opaque=np.ones((1, 5), bool)),
                dict(known_transparent=np.ones((1, 5), bool))):
            with self.subTest(fields=list(changes)):
                changed = replace(obs, **changes)
                facade = replace(self.prepared.source, source_observation=lambda _: changed)
                fit = _plain(self.prepared.fit)
                fit['source_hashes']['0'] = observation_fingerprint(changed)
                prepared = replace(self.prepared, source=facade, fit=_immutable(fit))
                # Bind the changed source, so only geometry/art/clock/labels
                # checks (not a stale fingerprint) can reject its exposure.
                previous = self.v25[1]['source_hashes']['0']
                self.v25[1]['source_hashes']['0'] = fit['source_hashes']['0']
                self.rebind_report()
                with self.assertRaisesRegex(ValueError, 'held original'):
                    self.run_mocked(prepared=prepared)
                self.v25[1]['source_hashes']['0'] = previous
                self.rebind_report()

    def test_original_interval_rgb_and_frame_geometry_cannot_drift(self):
        frame = self.frames[1]
        altered = frame.original_rgb.copy()
        altered[0, 0, 0] += 1
        self.frames[1] = replace(frame, original_rgb=_readonly(altered))
        with self.assertRaisesRegex(ValueError, 'within its accepted source interval'):
            self.run_mocked()
        self.frames[1] = replace(frame, candidate=replace(frame.candidate,
            position=_readonly(np.array([1, 0], int))))
        with self.assertRaisesRegex(ValueError, 'packet clock, geometry'):
            self.run_mocked()

    def test_truncated_and_extra_inherited_stream_cannot_complete(self):
        with self.assertRaisesRegex(ValueError, 'all121'):
            self.run_mocked(self.frames[:-1])
        with self.assertRaisesRegex(ValueError, 'extra output'):
            self.run_mocked(self.frames+[self.frames[-1]])

    def test_final_opaque_and_reference_file_rechecks_are_mandatory(self):
        canonical = Path(next(path for path in self.prepared.input_bindings if path.endswith('.npz')))
        for target in (self.evidence, self.v25[0], canonical):
            with self.subTest(target=target.name):
                original = target.read_bytes()
                with patch.object(wrapper, 'iter_accepted_context', return_value=iter(self.frames)):
                    iterator = self.iterator()
                    for _ in range(121):
                        next(iterator)
                    target.write_bytes(original+b' ')
                    with self.assertRaises(ValueError):
                        next(iterator)
                target.write_bytes(original)

    def test_added_count_and_original_anchor_flags_are_bound(self):
        row = self.v25[1]['frames'][0]
        row['added_pixels'] = 0
        self.rebind_report()
        with self.assertRaisesRegex(ValueError, 'incoming frame or added support'):
            self.run_mocked()
        row['added_pixels'], row['coincident_original'] = 1, False
        self.rebind_report()
        with self.assertRaises(ValueError):
            self.run_mocked()


if __name__ == '__main__':
    unittest.main()
