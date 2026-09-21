from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cadence.contextual_composite import observation_fingerprint
from cadence.observed_context_means import ObservedContextMeans
from eval.test_paired_mean_membership import fixture
from probes import paired_mean_trial_stage as subject
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import atomic_json


def archive(data, output):
    path = data.root/'decisions.json'
    report = dict(status='complete_fixed_source_decisions', key=data.population['key'],
        decisions={str(i): [list(row) for row in sorted(keys)] for i, keys in data.admitted.items()})
    atomic_json(path, report, exclusive=True)
    decision = dict(path=str(path), sha256=subject.sha(path), report=report)
    provider = SimpleNamespace(visibility=data.queries[0][4], background=lambda i: data.queries[i][2])
    item = subject.collect_membership(data.prepared, data.tables, provider,
        population=(data.population_path, data.population),
        v26_reference=(data.native_path, data.native), bindings=data.bindings,
        decisions=data.admitted, decision_item=decision, output=output)
    return item, merge_bindings(data.bindings, item['report']['input_bindings'],
        item['report']['output_bindings'], {item['path']: item['sha256']})


def packet(data, index):
    _, source, background, position, visible = data.queries[index]
    path = data.native_path.parent/'maps'/f'{index:05d}.npz'
    with np.load(path, allow_pickle=False) as values:
        support = values['known']
    view = SimpleNamespace(output_index=index, source_id=source.source_id,
        drawing_id=source.drawing_id, position=position, background=background,
        unoccluded=visible, supported=support, image=source.image.copy())
    return SimpleNamespace(accepted=view, source=source, source_fingerprint=observation_fingerprint(source))


class PairedMeanTrialStageTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = fixture(self.root)

    def collect(self):
        # A source membership phase cannot call the image compositor.
        with patch.object(ObservedContextMeans, 'compose_pair', side_effect=AssertionError('target phase')):
            return archive(self.data, self.root/'membership')

    def candidate(self, item, bindings):
        return subject.SavedMembershipCandidate(self.data.tables, self.data.admitted, item, bindings=bindings)

    def test_complete_source_join_then_all121_payload_copies(self):
        item, bindings = self.collect()
        callback = self.candidate(item, bindings)
        added = 0
        for index in range(121):
            view = packet(self.data, index)
            result = callback(view)
            self.assertEqual(result.image[~result.applied].tobytes(), view.accepted.image[~result.applied].tobytes())
            self.assertFalse(np.any(result.applied & view.accepted.supported))
            if index % 5 == 0:
                self.assertEqual(result.image.tobytes(), view.source.image.tobytes())
                self.assertFalse(result.applied.any())
            if result.applied.any():
                expected = self.data.tables[view.accepted.drawing_id].compose_pair(view.source,
                    view.accepted.background, view.accepted.position, unoccluded=view.accepted.unoccluded)
                self.assertEqual(result.image[result.applied].tobytes(), expected.image[result.applied].tobytes())
            added += int(result.applied.sum())
        self.assertGreater(added, 0)
        self.assertEqual(callback.finish()['frames'], 121)
        with self.assertRaises(ValueError): callback.finish()

    def test_incomplete_native_stream_cannot_finish(self):
        item, bindings = self.collect(); callback = self.candidate(item, bindings)
        callback(packet(self.data, 0))
        with self.assertRaises(ValueError): callback.finish()

    def test_full_outer_binding_graph_required_before_callback(self):
        item, bindings = self.collect()
        del bindings[str(self.root/'membership/00120.npz')]
        with self.assertRaises(ValueError): self.candidate(item, bindings)

    def test_changed_decision_keys_refuse_before_native(self):
        item, bindings = self.collect()
        index = next(i for i, keys in self.data.admitted.items() if keys)
        self.data.admitted[index] = frozenset()
        with self.assertRaises(ValueError): self.candidate(item, bindings)

    def test_native_context_shift_and_support_changes_are_refused(self):
        item, bindings = self.collect()
        for fault in ('background', 'held_background', 'visibility', 'support', 'position', 'art', 'clock'):
            callback = self.candidate(item, bindings)
            callback(packet(self.data, 0))
            value = packet(self.data, 1)
            view = value.accepted
            if fault == 'background':
                view.background = view.background.copy(); view.background[0, 0, 0] += .5
            elif fault == 'held_background':
                from dataclasses import replace
                b = value.source.background.copy(); b[0, 0, 0] += .5
                value.source = replace(value.source, background=b)
            elif fault == 'visibility':
                view.unoccluded = ~view.unoccluded
            elif fault == 'support':
                view.supported = ~view.supported
            elif fault == 'position':
                view.position = view.position+1
            elif fault == 'art':
                view.drawing_id = 'b' if view.drawing_id == 'a' else 'a'
            else:
                view.output_index = 2
            with self.subTest(fault=fault), self.assertRaises(ValueError): callback(value)
            with self.assertRaises(ValueError): callback(packet(self.data, 1))

    def test_same_mass_different_saved_pixels_cannot_pass_native_mask_join(self):
        item, bindings = self.collect()
        index = next(i for i, row in enumerate(item['report']['frames']) if row['selected_occurrences'])
        path = self.root/'membership'/f'{index:05d}.npz'
        with np.load(path, allow_pickle=False) as source:
            arrays = {name: source[name] for name in source.files}
        ys, xs = np.where(arrays['admitted']); yn, xn = np.where(~arrays['admitted'])
        arrays['admitted'][ys[0], xs[0]] = False
        arrays['admitted'][yn[0], xn[0]] = True
        np.savez_compressed(path, **arrays)
        detail_path = path.with_suffix('.json')
        detail = subject.read(detail_path)
        detail['arrays']['admitted'] = subject.array_sha(arrays['admitted'])
        detail['archive']['sha256'] = subject.sha(path)
        atomic_json(detail_path, detail)
        item['report']['frames'][index]['sha256'] = subject.sha(detail_path)
        for changed in (path, detail_path):
            item['report']['output_bindings'][str(changed)] = subject.sha(changed)
            bindings[str(changed)] = subject.sha(changed)
        atomic_json(Path(item['path']), item['report'])
        item['sha256'] = subject.sha(item['path']); bindings[item['path']] = item['sha256']
        callback = self.candidate(item, bindings)
        for i in range(index): callback(packet(self.data, i))
        with self.assertRaisesRegex(ValueError, 'exact admitted membership'):
            callback(packet(self.data, index))

    def test_extra_or_duplicate_member_refuses_even_when_container_is_repinned(self):
        import zipfile
        item, bindings = self.collect()
        path = self.root/'membership/00000.npz'
        with zipfile.ZipFile(path, 'a') as archive_file:
            archive_file.writestr('unexpected.npy', b'not an array')
        detail_path = path.with_suffix('.json'); detail = subject.read(detail_path)
        detail['archive']['sha256'] = subject.sha(path); atomic_json(detail_path, detail)
        item['report']['frames'][0]['sha256'] = subject.sha(detail_path)
        for changed in (path, detail_path):
            item['report']['output_bindings'][str(changed)] = subject.sha(changed)
            bindings[str(changed)] = subject.sha(changed)
        atomic_json(Path(item['path']), item['report'])
        item['sha256'] = subject.sha(item['path']); bindings[item['path']] = item['sha256']
        callback = self.candidate(item, bindings)
        with self.assertRaisesRegex(ValueError, 'schema'): callback(packet(self.data, 0))

    def test_half_transparent_foreground_is_not_binary_visibility(self):
        case = SimpleNamespace(screen_shape=(2, 3), truth=SimpleNamespace(
            _occluder=(None, np.full((2, 3), .5)), background_at=lambda t: None))
        with self.assertRaises(ValueError): subject.query_inputs(case)

    def test_changed_source_binding_at_finish_refuses(self):
        item, bindings = self.collect(); callback = self.candidate(item, bindings)
        for index in range(121): callback(packet(self.data, index))
        (self.root/'source.json').write_text('changed')
        with self.assertRaises(ValueError): callback.finish()

    def test_unbound_same_bytes_decision_alias_refuses(self):
        item, bindings = self.collect()
        alias = self.root/'unbound-decision.json'
        decision = item['report']['decisions']
        atomic_json(alias, decision['report'])
        decision.update(path=str(alias), sha256=subject.sha(alias))
        atomic_json(Path(item['path']), item['report'])
        item['sha256'] = subject.sha(item['path']); bindings[item['path']] = item['sha256']
        self.assertNotIn(str(alias), bindings)
        with self.assertRaises(ValueError): self.candidate(item, bindings)

    def test_unbound_same_bytes_frame_detail_alias_refuses(self):
        item, bindings = self.collect()
        alias = self.root/'membership/unbound-frame.json'
        atomic_json(alias, subject.read(self.root/'membership/00000.json'))
        item['report']['frames'][0].update(path=alias.name, sha256=subject.sha(alias))
        atomic_json(Path(item['path']), item['report'])
        item['sha256'] = subject.sha(item['path']); bindings[item['path']] = item['sha256']
        self.assertNotIn(str(alias), bindings)
        callback = self.candidate(item, bindings)
        with self.assertRaises(ValueError): callback(packet(self.data, 0))

    def test_missing_overlay_context_plane_refuses(self):
        from dataclasses import replace
        item, bindings = self.collect(); callback = self.candidate(item, bindings)
        index = next(i for i, row in enumerate(item['report']['frames']) if row['selected_occurrences'])
        for i in range(index): callback(packet(self.data, i))
        overlay = subject.overlay_frame
        def incomplete(*args, **kwargs):
            result = overlay(*args, **kwargs)
            keys = dict(result.keys); del keys['query_bits']
            return replace(result, keys=keys)
        with patch.object(subject, 'overlay_frame', side_effect=incomplete):
            with self.assertRaises(ValueError): callback(packet(self.data, index))

    def test_overlay_pixels_outside_saved_mask_are_never_copied(self):
        from dataclasses import replace
        item, bindings = self.collect(); callback = self.candidate(item, bindings)
        index = next(i for i, row in enumerate(item['report']['frames']) if row['selected_occurrences'])
        for i in range(index): callback(packet(self.data, i))
        overlay = subject.overlay_frame
        def contaminated(*args, **kwargs):
            result = overlay(*args, **kwargs)
            image = result.image.copy(); image[~result.filled] = np.nan
            return replace(result, image=image)
        value = packet(self.data, index); original = value.accepted.image.tobytes()
        with patch.object(subject, 'overlay_frame', side_effect=contaminated): result = callback(value)
        self.assertTrue(result.applied.any())
        self.assertEqual(result.image[~result.applied].tobytes(),
            value.accepted.image[~result.applied].tobytes())
        self.assertEqual(value.accepted.image.tobytes(), original)
        self.assertTrue(np.isfinite(result.image).all())


if __name__ == '__main__':
    unittest.main()
