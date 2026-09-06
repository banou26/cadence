import unittest

import numpy as np

from probes.probe_v13_null_profile import physical_profiles
from probes.probe_v14_null_domain import check_class, profile_class


class NullDomainProbeTests(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(9102)
        b = np.repeat(np.linspace(115, 125, 12)[None, :, None], 3, axis=2)
        b = np.repeat(b, 2, axis=0)
        residual = rng.normal(size=(2, 12, 1))*np.ones((1, 1, 3))
        image = b+residual
        xy = np.array([[1, 0], [2, 1]])
        x, y = xy.T
        current = dict(alpha=np.ones((2, 3), np.float32), premultiplied=np.full((2, 3, 3), 120, np.float32),
            supported=np.ones((2, 3), bool), observation_count=np.full((2, 3), 12, np.int32),
            information_ratio=np.ones((2, 3), np.float32))
        old = dict(endpoint_sse=np.zeros((2, 3, 2)), continuous_sse=np.zeros((2, 3)),
            effective_endpoint_allowance=np.full((2, 3, 2), .5), noise_energy_sum=np.ones((2, 3)),
            arithmetic_allowance=np.zeros((2, 3)))
        gains = []
        for i in range(2):
            fitted = physical_profiles(image[i:i+1], b[i], np.eye(3))
            old['endpoint_sse'][y[i], x[i], 0] = fitted['transparent_cost'][0]
            old['continuous_sse'][y[i], x[i]] = fitted['continuous_cost'][0]
            gains.append(fitted['null_profile_gain'][0])
        controls = rng.normal(size=(256, 12, 1))*np.ones((1, 1, 3))
        data = dict(member_canonical_xy=xy, source_ids=np.arange(12), member_backgrounds=b,
            member_original_images=image, member_nuisance_predictions=np.zeros_like(image),
            member_corrected_images=image.copy(), corrected=controls, groups=np.arange(256)%2, precision=np.eye(3),
            **{'member_current_'+k: v[y, x] for k, v in current.items()},
            member_archived_gain=np.maximum(gains, 0), member_archived_cap=np.full(2, .5),
            member_archived_energy=np.ones(2), member_archived_arithmetic=np.zeros(2))
        record = dict(members=2, source_ids=list(range(12)), group_counts=[128, 128], profile_eligible=True)
        return data, record, current, old

    def test_real_class_schema_profiles_own_member_backgrounds(self):
        data, record, current, old = self.fixture()
        fitted, report, x, y = profile_class(data, record, current, old)
        self.assertEqual(fitted['caps'].shape, (2,))
        self.assertTrue(report['archived_query_costs_verified'])
        self.assertFalse(report['query_residuals_used_as_noise'])

    def test_current_art_and_source_metadata_mutation_rejected(self):
        for field in ('member_current_alpha', 'member_archived_cap', 'member_corrected_images'):
            data, record, current, old = self.fixture()
            data[field] = data[field].copy()+.1
            with self.assertRaises(ValueError):
                check_class(data, record, current, old)

    def test_cost_replay_rejects_coherently_changed_query_observations(self):
        data, record, current, old = self.fixture()
        data['member_original_images'] += 1.
        data['member_corrected_images'] += 1.
        with self.assertRaises(ValueError):
            profile_class(data, record, current, old)

    def test_duplicate_members_and_claimed_eligibility_rejected(self):
        data, record, current, old = self.fixture()
        data['member_canonical_xy'][1] = data['member_canonical_xy'][0]
        with self.assertRaises(ValueError):
            check_class(data, record, current, old)
        data, record, current, old = self.fixture()
        record['profile_eligible'] = False
        with self.assertRaises(ValueError):
            profile_class(data, record, current, old)


if __name__ == '__main__':
    unittest.main()
