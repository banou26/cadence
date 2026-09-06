"""Error-driven wrapper selection and separated query/control sample contracts."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np

from probes.probe_v13_selected_null_transport import extract_samples, selected_probes


def declaration():
    return dict(selection_role='error-driven source RGB inspection', alpha_truth_used=False,
        provenance='declared RGB crop review, no opacity labels',
        probes=[dict(name='tree-pixel', identity='b', canonical_xy=[3, 2])])


class SelectedNullTransportTests(unittest.TestCase):
    def test_selection_is_explicit_bounded_integer_and_not_relabelled_independent(self):
        document = declaration()
        before = deepcopy(document)
        self.assertEqual(selected_probes(document, (8, 10)), [('tree-pixel', 'b', (3, 2))])
        self.assertEqual(document, before)
        for mutation in ('role', 'truth', 'float', 'outside', 'path', 'duplicate'):
            bad = deepcopy(document)
            if mutation == 'role': bad['selection_role'] = 'independent success sample'
            elif mutation == 'truth': bad['alpha_truth_used'] = True
            elif mutation == 'float': bad['probes'][0]['canonical_xy'][0] = 3.0
            elif mutation == 'outside': bad['probes'][0]['canonical_xy'][1] = 8
            elif mutation == 'path': bad['probes'][0]['name'] = '../unsafe'
            else: bad['probes'].append(deepcopy(bad['probes'][0]))
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                selected_probes(bad, (8, 10))

    def prepare(self):
        observations = [SimpleNamespace(source_id=i, image=np.full((5, 6, 3), 12.+2*i),
            background=np.full((5, 6, 3), 10.)) for i in range(2)]
        observations[1].image[2, 3] = 120
        predictions = np.zeros((2, 5, 6, 3))
        predictions[1, 2, 3] = 7
        inputs = SimpleNamespace(original=lambda:iter(observations), case=SimpleNamespace(local_shape=(1, 1)),
            temporal=SimpleNamespace(sources={0:(0, 'unused'), 1:(1, 'unused')}, predictions=predictions))
        sources = {i: dict(visible=np.ones((5, 6), bool), translation=np.array([2+i, 2])) for i in range(2)}
        control = dict(paths=np.array([[[0, 0]], [[0, 1]]]),
            rows=[dict(source_id=1, donor_ids=[0], operator=.25*np.eye(3))],
            raw=np.zeros((2, 1, 3)), corrected=np.full((2, 1, 3), -.5),
            query_screen_xy=np.array([[3, 2]]), query_original_images=np.zeros((1, 3)),
            query_corrected_images=np.zeros((1, 3)), query_nuisance_predictions=np.zeros((1, 3)))
        return inputs, sources, control

    def test_query_images_are_separate_from_actual_translated_null_donor_samples(self):
        inputs, sources, control = self.prepare()
        extract_samples(inputs, sources, dict(probe=control))
        np.testing.assert_array_equal(control['raw'], 4)
        np.testing.assert_array_equal(control['corrected'], 3)
        np.testing.assert_array_equal(control['query_original_images'], 120)
        np.testing.assert_array_equal(control['query_nuisance_predictions'], 7)
        np.testing.assert_array_equal(control['query_corrected_images'], 113)
        changed, sources2, result2 = self.prepare()
        changed.temporal.predictions[1, 2, 3] = 99
        extract_samples(changed, sources2, dict(probe=result2))
        np.testing.assert_array_equal(result2['corrected'], control['corrected'])
        np.testing.assert_array_equal(result2['query_corrected_images'], 21)

    def test_covered_donor_cannot_enter_noise_control_even_when_query_time_is_null(self):
        inputs, sources, control = self.prepare()
        control['paths'][0, 0] = [2, 2]
        with self.assertRaisesRegex(ValueError, 'non-null sample'):
            extract_samples(inputs, sources, dict(probe=control))


if __name__ == '__main__':
    unittest.main()
