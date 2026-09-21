import gc
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace
import unittest
import weakref

import numpy as np

from cadence.inverse_drawing import CompositeObservation
from probes.source_fold_view import FoldSourceView
from probes.v15_scene_pipeline import observation_hash


def observation(source_id, drawing_id='a', time=None):
    matrix = np.eye(3)
    matrix[:2, 2] = [source_id, -source_id]
    return CompositeObservation(source_id, drawing_id, source_id / 24 if time is None else time,
        np.full((2, 3, 3), 80, np.float32), np.full((2, 3, 3), 120, np.float32),
        matrix, np.ones((2, 3), bool))


class SourceCase:
    def __init__(self, ids=(2, 7, 11, 19), arts=('a', 'b', 'a', 'b'), excluded=()):
        self.source_ids = list(ids)
        self.drawing_ids = ['b', 'a', 'absent']
        self.local_shape, self.screen_shape = [3, 4], [2, 3]
        self.values = {sid: observation(sid, art) for sid, art in zip(ids, arts, strict=True)}
        self.calls, self.excluded = [], set(excluded)

    def source_observation(self, source_id):
        self.calls.append(source_id)
        if source_id in self.excluded:
            raise AssertionError('held source reader was accessed')
        return self.values[source_id]

    def __getattr__(self, name):
        raise AssertionError('undeclared source-only capability accessed: '+name)


class FoldSourceViewTests(unittest.TestCase):
    def test_scene_wide_exclusion_precedes_all_reader_access(self):
        case = SourceCase(excluded={7, 19})
        view = FoldSourceView(case, {19, 7})
        self.assertEqual(case.calls, [2, 11])
        self.assertEqual(view.source_ids, (2, 11))
        self.assertEqual(view.excluded_source_ids, (7, 19))
        list(view())
        list(view('a'))
        view.verify()
        self.assertEqual(case.calls, [2, 11] * 4)
        before = list(case.calls)
        for sid in (7, 19, 100, -1, True, np.bool_(False), 2.0, '2', None, []):
            with self.subTest(sid=sid), self.assertRaises(ValueError):
                view.source_observation(sid)
        self.assertEqual(case.calls, before)

    def test_absolute_noncontiguous_ids_times_and_pixels_are_unchanged(self):
        case = SourceCase(ids=(np.int64(7), 14, 29, 61), excluded={14, 61})
        case.values[7] = replace(case.values[7], time=.125)
        case.values[29] = replace(case.values[29], time=1.2)
        view = FoldSourceView(case, (np.int64(61), 14))
        values = list(view())
        self.assertEqual([value.source_id for value in values], [7, 29])
        self.assertEqual([value.time for value in values], [.125, 1.2])
        for value in values:
            self.assertEqual(observation_hash(value), observation_hash(case.values[value.source_id]))
        self.assertEqual(view.source_hashes, {sid: observation_hash(case.values[sid]) for sid in (7, 29)})

    def test_present_and_missing_artwork_follow_declared_order(self):
        case = SourceCase(excluded={7, 19})
        view = FoldSourceView(case, {7, 19})
        self.assertEqual(view.drawing_ids, ('a',))
        self.assertEqual(view.missing_drawing_ids, ('b', 'absent'))
        before = list(case.calls)
        for identity in ('b', 'absent', 'unknown'):
            with self.subTest(identity=identity), self.assertRaises(ValueError):
                list(view(identity))
        self.assertEqual(case.calls, before)
        all_sources = FoldSourceView(SourceCase(), ())
        self.assertEqual(all_sources.drawing_ids, ('b', 'a'))

    def test_identity_filter_does_not_read_other_training_artwork(self):
        case = SourceCase()
        view = FoldSourceView(case, ())
        case.calls.clear()
        self.assertEqual([value.source_id for value in view('b')], [7, 19])
        self.assertEqual(case.calls, [7, 19])
        case.calls.clear()
        view.verify()
        self.assertEqual(case.calls, [2, 7, 11, 19])

    def test_tiny_and_empty_training_are_metadata_not_fit_refusals(self):
        for retained in (0, 1, 2):
            case = SourceCase()
            excluded = case.source_ids[retained:]
            case.excluded = set(excluded)
            view = FoldSourceView(case, excluded)
            self.assertEqual(len(view.source_ids), retained)
            self.assertEqual(len(list(view())), retained)
            view.verify()
            self.assertTrue(set(case.calls).isdisjoint(excluded))
            if not retained:
                self.assertEqual(view.drawing_ids, ())
                self.assertEqual(view.missing_drawing_ids, ('b', 'a', 'absent'))
                self.assertEqual(dict(view.source_hashes), {})
        empty = SourceCase(ids=(), arts=())
        self.assertEqual(FoldSourceView(empty, ()).source_ids, ())

    def test_invalid_rosters_exclusions_and_shapes_do_not_read_any_source(self):
        cases = [dict(source_ids=ids) for ids in ((2, 2), (7, 2), (-1,), (True,), (2.0,), ('2',))]
        cases += [dict(drawing_ids=arts) for arts in (('a', 'a'), ('bad/name',), (7,))]
        cases += [dict(local_shape=shape) for shape in ((0, 2), (True, 2), (1.5, 2), (2,), (2, 3, 4))]
        cases += [dict(screen_shape=(2, -1))]
        for changes in cases:
            case = SourceCase()
            for name, value in changes.items():
                setattr(case, name, value)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                FoldSourceView(case, ())
            self.assertEqual(case.calls, [])
        for excluded in ((100,), (2, 2), (True,), (2.0,), (-1,), ('2',)):
            case = SourceCase()
            with self.subTest(excluded=excluded), self.assertRaises(ValueError):
                FoldSourceView(case, excluded)
            self.assertEqual(case.calls, [])

    def test_wrong_training_owner_id_shape_or_translation_is_refused(self):
        case = SourceCase()
        original = case.values[2]
        fractional = np.eye(3)
        fractional[0, 2] = .25
        scaled = np.diag([2., 1., 1.])
        small = dict(image=original.image[:1], background=original.background[:1],
            unoccluded=original.unoccluded[:1], known_opaque=None, known_transparent=None)
        for change in (dict(source_id=3), dict(drawing_id='undeclared'), small,
                dict(local_to_screen=fractional), dict(local_to_screen=scaled),
                dict(known_opaque=np.ones((2, 3), bool))):
            case = SourceCase()
            case.values[2] = replace(original, **change)
            with self.subTest(change=tuple(change)), self.assertRaises(ValueError):
                FoldSourceView(case, ())

    def test_training_times_must_be_strictly_chronological(self):
        for time in (0., 2 / 24):
            case = SourceCase()
            case.values[7] = replace(case.values[7], time=time)
            with self.subTest(time=time), self.assertRaises(ValueError):
                FoldSourceView(case, ())

    def test_every_training_observation_field_is_rechecked(self):
        for field_name in ('source_id', 'drawing_id', 'time', 'image', 'background',
                'unoccluded', 'local_to_screen', 'known_opaque', 'known_transparent'):
            case = SourceCase()
            view = FoldSourceView(case, (19,))
            original = case.values[2]
            if field_name == 'source_id':
                changed = 3
            elif field_name == 'drawing_id':
                changed = 'b'
            elif field_name == 'time':
                changed = original.time + .01
            else:
                changed = getattr(original, field_name).copy()
                if field_name == 'local_to_screen':
                    changed[0, 2] += 1
                elif changed.dtype == bool:
                    changed.flat[0] = not changed.flat[0]
                else:
                    changed.flat[0] += 1
            case.values[2] = replace(original, **{field_name: changed})
            with self.subTest(field=field_name), self.assertRaises(ValueError):
                view.source_observation(2)
            with self.subTest(field=field_name), self.assertRaises(ValueError):
                list(view())
            with self.subTest(field=field_name), self.assertRaises(ValueError):
                view.verify()

    def test_verify_catches_mutation_in_artwork_not_last_iterated(self):
        case = SourceCase()
        view = FoldSourceView(case, ())
        list(view('a'))
        changed = case.values[7].image.copy()
        changed.flat[0] += 1
        case.values[7] = replace(case.values[7], image=changed)
        with self.assertRaises(ValueError):
            view.verify()

    def test_metadata_is_readonly_and_inputs_not_modified(self):
        case = SourceCase()
        excluded = [19, 7]
        before = {sid: observation_hash(value) for sid, value in case.values.items()}
        view = FoldSourceView(case, excluded)
        view.verify()
        self.assertEqual(excluded, [19, 7])
        self.assertEqual(case.source_ids, [2, 7, 11, 19])
        self.assertEqual(case.drawing_ids, ['b', 'a', 'absent'])
        self.assertEqual(case.local_shape, [3, 4])
        self.assertEqual(case.screen_shape, [2, 3])
        self.assertEqual(before, {sid: observation_hash(value) for sid, value in case.values.items()})
        with self.assertRaises(TypeError):
            view.source_hashes[2] = 'changed'
        with self.assertRaises(FrozenInstanceError):
            view.source_ids = (7,)
        case.source_ids[:] = [19]
        case.drawing_ids[:] = ['changed']
        excluded[:] = [2]
        self.assertEqual(view.source_ids, (2, 11))
        self.assertEqual(view.drawing_ids, ('a',))
        self.assertEqual(view.excluded_source_ids, (7, 19))

    def test_plain_observation_facade_uses_only_observation_fields(self):
        case = SourceCase(excluded={7, 19})
        for sid in (2, 11):
            case.values[sid] = SimpleNamespace(**vars(case.values[sid]))
        view = FoldSourceView(case, (7, 19))
        self.assertTrue(all(isinstance(value, CompositeObservation) for value in view()))

    def test_observation_sequence_is_not_retained(self):
        references = []

        def reader(sid):
            value = observation(sid)
            references.append(weakref.ref(value))
            return value

        case = SimpleNamespace(source_ids=(1, 5, 10, 23), drawing_ids=('a',),
            local_shape=(3, 4), screen_shape=(2, 3), source_observation=reader)
        view = FoldSourceView(case, (5,))
        gc.collect()
        self.assertTrue(all(reference() is None for reference in references))
        view.verify()
        gc.collect()
        self.assertTrue(all(reference() is None for reference in references))


if __name__ == '__main__':
    unittest.main()
