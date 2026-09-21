"""Own-endpoint fold groups drive the unchanged fixed six-condition toy study."""
import unittest

import numpy as np

from probes import probe_source_fold_controls as toy
from probes.source_fold_prefix import fit_source_fold_prefix
from probes.source_fold_scoring import score_fold_pair
from probes.source_fold_view import FoldSourceView
from probes.source_pair_folds import build_source_pair_folds


class SourcePairFoldIntegrationTests(unittest.TestCase):
    def original_context_packet(self, step, grain):
        endpoints = (toy._original(toy.QUERY_ID, step, grain),
            toy._original(toy.HELD_ID, step, grain))
        screen_xy = np.asarray(toy.SCREEN_XY, np.int64)
        canonical = np.stack([screen_xy - value.local_to_screen[:2, 2].astype(np.int64)
            for value in endpoints])
        source_ids = toy.SOURCE_IDS
        background = np.zeros((1, 2, len(source_ids), 3), np.float32)
        visible = np.zeros(background.shape[:-1], bool)
        censored = np.zeros_like(visible)
        identities = []
        for index, source_id in enumerate(source_ids):
            original = toy._original(source_id, step, grain)
            self.assertTrue(np.all((original.image > 0) & (original.image < 255)))
            identities.append(original.drawing_id)
            position = original.local_to_screen[:2, 2].astype(np.int64)
            for side, (x, y) in enumerate(canonical + position):
                in_local = (0 <= canonical[side, 0] < toy.LOCAL_SHAPE[1]
                    and 0 <= canonical[side, 1] < toy.LOCAL_SHAPE[0])
                if not (in_local and 0 <= x < toy.SCREEN_SHAPE[1] and 0 <= y < toy.SCREEN_SHAPE[0]):
                    continue
                background[0, side, index] = original.background[y, x]
                visible[0, side, index] = original.unoccluded[y, x]
                censored[0, side, index] = np.any((original.image[y, x] <= 0) | (original.image[y, x] >= 255))
        indices = np.array([[source_ids.index(value.source_id) for value in endpoints]], np.int64)
        packet = dict(background_bits=background.view(np.uint32), visible=visible, censored=censored,
            source_ids=source_ids, drawing_ids=identities, endpoint_indices=indices)
        return packet, endpoints, canonical

    def test_all_six_grouped_fits_and_scores_equal_the_fixed_toy_study(self):
        for step, grain in toy.CONDITIONS:
            with self.subTest(step=step, grain=grain):
                packet, endpoints, canonical = self.original_context_packet(step, grain)
                before = {name: packet[name].tobytes() for name in
                    ('background_bits', 'visible', 'censored', 'endpoint_indices')}
                grouped = build_source_pair_folds(**packet)
                arrays = grouped['arrays']
                self.assertEqual(grouped['counts']['rows'], 1)
                self.assertEqual(grouped['counts']['eligible'], 1)
                self.assertEqual(grouped['counts']['folds'], 1)
                self.assertEqual(arrays['fold_id'].tolist(), [0])
                self.assertEqual(arrays['fold_ptr'].tolist(), [0, 1])
                self.assertEqual(arrays['fold_members'].tolist(), [0])
                self.assertFalse(any(value.any() for value in grouped['reasons'].values()))
                key = int(arrays['fold_keys'][0])
                self.assertEqual(key, int(arrays['excluded_bits'][0]))
                excluded = tuple(sid for sid in packet['source_ids'] if key & (1 << sid))
                expected_groups, expected_excluded = toy.context_groups(step)
                self.assertEqual(excluded, expected_excluded)
                groups = {}
                for side, label in enumerate(('query', 'held')):
                    context_key = int(arrays['context_bits'][0, side])
                    source_index = packet['endpoint_indices'][0, side]
                    raw_bits = packet['background_bits'][0, side, source_index]
                    groups[label] = dict(endpoint_source_id=endpoints[side].source_id,
                        canonical_xy=canonical[side].tolist(),
                        background_bgr=raw_bits.view(np.float32).tolist(),
                        source_ids=[sid for sid in packet['source_ids'] if context_key & (1 << sid)])
                self.assertEqual(groups, expected_groups)
                self.assertEqual(before, {name: packet[name].tobytes() for name in before})

                training = toy.ToyTrainingSources(step, grain, excluded)
                fold = FoldSourceView(training, excluded)
                prefix = fit_source_fold_prefix(fold)
                score = score_fold_pair(prefix, *endpoints, toy.SCREEN_XY)
                stage_details = toy._stage_details(prefix, score)
                expected = toy.run_condition(step, grain)
                self.assertEqual(prefix.report, expected['prefix'])
                self.assertEqual(score, expected['score'])
                self.assertEqual(stage_details, expected['stage_details'])
                self.assertEqual(groups, expected['context_groups'])
                self.assertEqual(list(fold.source_ids), expected['training_source_ids'])
                self.assertEqual(list(fold.excluded_source_ids), expected['excluded_source_ids'])
                self.assertEqual(list(fold.missing_drawing_ids), expected['missing_drawing_ids'])
                self.assertEqual(len(training.reads), expected['training_reader_calls'])
                self.assertEqual(sorted(set(training.reads)), expected['training_ids_read'])
                self.assertTrue(set(training.reads).isdisjoint(excluded))
                if step == 0:
                    self.assertEqual(fold.source_ids, (4, 5, 6, 7))
                    self.assertEqual(fold.missing_drawing_ids, ('front',))
                    self.assertEqual(score['status'], 'unavailable')
                    self.assertEqual(score['available_stages'], 0)
                    for row in score['stages'].values():
                        self.assertIn('missing_artwork', row['unavailable_reasons'])
                    self.assertIn('not fit sufficiency', grouped['eligibility_semantics'])


if __name__ == '__main__':
    unittest.main()
