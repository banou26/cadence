from dataclasses import fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from cadence.inverse_drawing import _readonly
from eval.test_accepted_context_stream import prepare_control, resources, write_json
from eval.test_composite_identity_audit import controlled_pairs
from probes import accepted_identity_stream as wrapper
from probes.audit_occupancy_graph import array_sha
from probes.regression_profile_stage import sha


def direct_identity(path, data, pairs):
    """Independent pixelwise identity selection; no candidate or replay helper."""
    path.mkdir()
    report = dict(status='complete', scene_id='entry', condition=data.row[-1]['condition'],
        source_hashes=data.row[-1]['source_hashes'], fixture_kwargs=data.row[-1]['fixture_kwargs'],
        clock=dict(source_fps=24, source_frames=49, output_fps=60, output_frames=121), frames=[])
    bindings = {}
    for index, (frame, packet) in enumerate(pairs):
        view, source = packet.accepted, packet.source
        image, known = view.image.copy(), view.supported.copy()
        added = 0
        for y, x in np.ndindex(known.shape):
            identical = (source.local_to_screen[:2, 2].tolist() == view.position.tolist()
                and source.background[y, x].tobytes() == view.background[y, x].tobytes()
                and bool(view.unoccluded[y, x]) and bool(source.unoccluded[y, x]))
            if not known[y, x] and (index % 5 == 0 or identical):
                known[y, x] = True
                image[y, x] = source.image[y, x]
                added += 1
        error = np.abs(image-frame.oracle).max(-1)
        target = path/f'{index:05d}.npz'
        np.savez_compressed(target, error=error, known=known)
        bindings[str(target)] = sha(target)
        report['frames'].append(dict(output_index=index, source_id=view.source_id,
            drawing_id=view.drawing_id, query_translation=view.position.tolist(),
            current_sha256=array_sha(image), support_sha256=array_sha(known),
            baseline_sha256=array_sha(frame.baseline_rgb),
            baseline_support_sha256=array_sha(frame.baseline_supported),
            accepted_sha256=array_sha(view.image), accepted_support_sha256=array_sha(view.supported),
            added_pixels=added, added_nonzero=0, added_max_error=0. if added else None,
            coincident_original=index % 5 == 0, error_map=dict(path=target.name, sha256=sha(target))))
    target = path/'report.json'
    write_json(target, report)
    bindings[str(target)] = sha(target)
    return (target, report), bindings


class AcceptedIdentityStreamTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.data = resources(self.path)
        self.prepared = prepare_control(self.data)
        self.pairs = list(controlled_pairs(self.data))
        self.reference, self.bindings = direct_identity(self.path/'v26', self.data, self.pairs)

    def iterator(self, pairs=None):
        return wrapper.iter_accepted_identity(self.prepared,
            iter(self.pairs if pairs is None else pairs), v26_reference=self.reference,
            reference_bindings=self.bindings)

    def rebind(self):
        write_json(*self.reference)
        self.bindings[str(self.reference[0])] = sha(self.reference[0])

    def test_all121_frames49_sources_keep_referee_fields_private_and_arrays_immutable(self):
        pairs = list(self.iterator())
        self.assertEqual(len(pairs), 121)
        self.assertEqual(sum(f.source_changed for f, _ in pairs), 49)
        for old, (frame, packet) in zip(self.pairs, pairs, strict=True):
            self.assertEqual({f.name for f in fields(packet)}, {'accepted', 'source', 'source_fingerprint'})
            self.assertIs(packet.accepted, frame.candidate)
            self.assertIs(packet.source, old[1].source)
            for name in ('oracle', 'original_rgb', 'baseline_rgb', 'baseline_supported'):
                self.assertIs(getattr(frame, name), getattr(old[0], name))
                self.assertFalse(hasattr(packet, name))
            self.assertEqual(array_sha(frame.candidate.image), self.reference[1]['frames'][frame.candidate.output_index]['current_sha256'])
            for value in (frame.candidate.image, frame.candidate.supported, frame.accepted_error):
                with self.assertRaises(ValueError): value.setflags(write=True)
            if frame.coincident_original:
                self.assertTrue(frame.candidate.supported.all())
                self.assertEqual(frame.candidate.image.tobytes(), packet.source.image.tobytes())

    def test_grain_replay_preserves_all_rgb_but_adds_support(self):
        data = resources(self.path, clean=False)
        self.prepared = prepare_control(data)
        self.pairs = list(controlled_pairs(data))
        self.reference, self.bindings = direct_identity(self.path/'grain', data, self.pairs)
        pairs = list(self.iterator())
        self.assertGreater(sum(int(f.candidate.supported.sum()) for f, _ in pairs), 121)
        for before, after in zip(self.pairs, pairs, strict=True):
            self.assertEqual(before[0].candidate.image.tobytes(), after[0].candidate.image.tobytes())

    def test_unbound_or_changed_maps_refuse_before_upstream_iteration(self):
        def forbidden():
            self.fail('upstream iterator entered before full reference binding')
            yield
        target = self.reference[0].parent/'00120.npz'
        del self.bindings[str(target)]
        with self.assertRaisesRegex(ValueError, 'bindings'):
            list(self.iterator(forbidden()))
        self.bindings[str(target)] = sha(target)
        target.write_bytes(b'changed')
        with self.assertRaises(ValueError): list(self.iterator(forbidden()))

    def test_rebound_wrong_incoming_metadata_or_quality_refused(self):
        for name, value in (('accepted_sha256', '0'*64), ('accepted_support_sha256', '0'*64),
                ('current_sha256', '0'*64), ('coincident_original', True),
                ('added_pixels', True), ('added_nonzero', 1), ('added_max_error', .5)):
            row = self.reference[1]['frames'][1]
            original = row[name]
            row[name] = value
            self.rebind()
            with self.subTest(name=name), self.assertRaises(ValueError): list(self.iterator())
            row[name] = original
        self.rebind()

    def test_rebound_full_error_map_mismatch_refused(self):
        row = self.reference[1]['frames'][1]
        path = self.reference[0].parent/row['error_map']['path']
        with np.load(path) as archive:
            known, error = archive['known'], archive['error']
        error[0, 4] = 1
        np.savez_compressed(path, known=known, error=error)
        row['error_map']['sha256'] = self.bindings[str(path)] = sha(path)
        self.rebind()
        with self.assertRaisesRegex(ValueError, 'full error/support map'): list(self.iterator())

    def test_source_fingerprint_and_detached_view_refused(self):
        frame, packet = self.pairs[0]
        for broken in (replace(packet, source_fingerprint='0'*64), replace(packet, accepted=replace(packet.accepted))):
            with self.assertRaises(ValueError): list(self.iterator([(frame, broken)]))

    def test_changed_referee_error_on_added_support_refused(self):
        frame, packet = self.pairs[1]
        oracle = frame.oracle.copy(); oracle[0, 0] += .5
        frame = replace(frame, oracle=_readonly(oracle),
            accepted_error=_readonly(np.abs(frame.candidate.image-oracle).max(-1)))
        pairs = self.pairs.copy(); pairs[1] = frame, packet
        with self.assertRaisesRegex(ValueError, 'zero-error'): list(self.iterator(pairs))

    def test_missing_duplicate_extra_or_reordered_frames_refused(self):
        for pairs in (self.pairs[:-1], self.pairs+[self.pairs[-1]], self.pairs[:1]+self.pairs,
                [self.pairs[1], self.pairs[0]]+self.pairs[2:]):
            with self.assertRaises(ValueError): list(self.iterator(pairs))

    def test_upstream_final_failure_not_swallowed(self):
        def incomplete():
            yield from self.pairs
            raise ValueError('upstream final closure failed')
        with self.assertRaisesRegex(ValueError, 'upstream final'): list(self.iterator(incomplete()))

    def test_reference_mutation_after_last_yield_is_detected_on_exhaustion(self):
        iterator = self.iterator()
        for _ in range(121): next(iterator)
        self.reference[0].write_bytes(b'changed after final yield')
        with self.assertRaises(ValueError): next(iterator)

    def test_wrong_identity_callback_output_cannot_be_exposed(self):
        actual = wrapper.identity_candidate
        def damaged(packet):
            result = actual(packet)
            image = result.image.copy(); image[0, 0] += 1
            return replace(result, image=image)
        with patch.object(wrapper, 'identity_candidate', side_effect=damaged):
            with self.assertRaisesRegex(ValueError, 'exact source bits'): next(self.iterator())


if __name__ == '__main__':
    unittest.main()
