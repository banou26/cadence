from copy import deepcopy
import json
import unittest

import numpy as np

from probes.supported_context_population import REASONS, SIDE_STATES, classify_supported_population


def options(shape=(3, 6)):
    return dict(case_id='synthetic-grain', output_index=7, drawing_id='a', held_source_id=4,
        source_ids=(1, 4, 63), query_position=(1, 0), held_position=(2, 1), local_shape=(2, 3),
        clean=False, anchor=False, accepted_support_provenance='explicit synthetic accepted support',
        context_membership_confirmed=True, context_provenance='complete synthetic exact context membership',
        exterior_confirmed=True, exterior_provenance='independent synthetic outside-canvas contract')


def outside(shape, local_shape, position):
    return np.array([[not (0 <= x-position[0] < local_shape[1] and 0 <= y-position[1] < local_shape[0])
        for x in range(shape[1])] for y in range(shape[0])], bool)


def context(shape, local_shape, position, rng):
    exterior_area = outside(shape, local_shape, position)
    visible = rng.integers(0, 5, shape) != 0
    choice = rng.integers(0, 5, shape)
    bits = np.zeros(shape, np.uint64)
    available = visible & ~exterior_area & (choice > 0)
    patterns = np.array([2, 16, 1 << 63, 18, (1 << 63) | 18], np.uint64)
    bits[available] = patterns[rng.integers(0, len(patterns), np.count_nonzero(available))]
    censored = available & (choice == 1)
    exterior = exterior_area & visible & (choice > 1)
    b = rng.uniform(0, 255, (*shape, 3)).astype(np.float32)
    b[0, 0] = [0., -0., 255.]
    return dict(bits=bits, censored=censored, exterior=exterior, visible=visible,
        background_bits=b.view(np.uint32))


def run(accepted, query, held, **changes):
    return classify_supported_population(accepted, query, held, **dict(options(), **changes))


def oracle_reason(supported, clean, anchor, query, held):
    if not supported: return 'unsupported'
    if clean and anchor: return 'disabled_clean_anchor'
    if clean: return 'disabled_clean'
    if anchor: return 'disabled_anchor'
    if query == 'occluded' and held == 'occluded': return 'both_occluded'
    if query == 'occluded': return 'query_occluded'
    if held == 'occluded': return 'held_occluded'
    available = {'observed', 'exterior'}
    if query in available and held in available: return 'candidate'
    if query in available: return 'held_'+held
    if held in available: return 'query_'+query
    if query == held: return 'both_'+query
    return 'query_'+query+'_held_'+held


def oracle_state(side, y, x):
    if not side['visible'][y, x]: return 'occluded'
    if side['exterior'][y, x]: return 'exterior'
    if not side['bits'][y, x]: return 'missing'
    return 'censored' if side['censored'][y, x] else 'observed'


class SupportedContextPopulationTests(unittest.TestCase):
    def test_random_full_population_and_exact_membership_against_pixel_oracle(self):
        rng = np.random.default_rng(32745)
        shape, opts = (4, 9), options()
        for iteration in range(40):
            accepted = rng.integers(0, 4, shape) != 0
            query = context(shape, opts['local_shape'], opts['query_position'], rng)
            held = context(shape, opts['local_shape'], opts['held_position'], rng)
            clean, anchor = iteration % 9 == 1, iteration % 11 == 1
            result = run(accepted, query, held, clean=clean, anchor=anchor)
            arrays, counts = result['arrays'], result['counts']
            members = {}
            for y in range(shape[0]):
                for x in range(shape[1]):
                    qstate, hstate = oracle_state(query, y, x), oracle_state(held, y, x)
                    if not (clean or anchor) and hstate == 'observed' and not int(held['bits'][y, x]) & (1 << 4):
                        hstate = 'missing'
                    reason = oracle_reason(accepted[y, x], clean, anchor, qstate, hstate)
                    self.assertEqual(arrays['reason'][y, x], REASONS[reason])
                    self.assertEqual(arrays['query_state'][y, x], SIDE_STATES[qstate])
                    self.assertEqual(arrays['held_state'][y, x], SIDE_STATES[hstate])
                    if reason == 'candidate':
                        key = tuple(int(side[field][y, x]) for side, field in
                            ((query, 'bits'), (held, 'bits'), (query, 'exterior'), (held, 'exterior')))
                        members.setdefault(key, []).append(y*shape[1]+x)
            keys = sorted(members)
            self.assertEqual(arrays['group_keys'].tolist(), [list(k) for k in keys])
            flat = sorted(i for group in members.values() for i in group)
            self.assertEqual(arrays['candidate_screen_index'].tolist(), flat)
            for group, key in enumerate(keys):
                start, stop = arrays['group_ptr'][group:group+2]
                indices = arrays['group_members'][start:stop]
                self.assertEqual(arrays['candidate_screen_index'][indices].tolist(), members[key])
                self.assertTrue(np.all(arrays['candidate_group_id'][indices] == group))
            self.assertEqual(sorted(arrays['group_members'].tolist()), list(range(len(flat))))
            for name, side in (('query', query), ('held', held)):
                self.assertEqual(arrays[name+'_background_bits'].tobytes(),
                    side['background_bits'].reshape(-1, 3)[flat].tobytes())
            self.assertEqual(sum(counts['reasons'].values()), accepted.size)
            self.assertEqual(sum(counts['query_states_on_supported'].values()), int(accepted.sum()))
            self.assertEqual(sum(counts['held_states_on_supported'].values()), int(accepted.sum()))
            self.assertEqual(counts['accepted_supported'], int(accepted.sum()))
            self.assertEqual(counts['candidate_occurrences'], len(flat))
            json.dumps({k: result[k] for k in ('policy', 'contract', 'counts')})

    def test_disabled_frames_and_no_support_need_no_contexts(self):
        mask = np.array([[True, False], [True, True]])
        for clean, anchor, reason in ((True, False, 'disabled_clean'), (False, True, 'disabled_anchor'),
                (True, True, 'disabled_clean_anchor')):
            result = run(mask, None, None, clean=clean, anchor=anchor)
            self.assertEqual(result['counts']['reasons'][reason], 3)
            self.assertEqual(result['counts']['reasons']['unsupported'], 1)
            self.assertFalse(result['contract']['contexts_supplied'])
            self.assertEqual(result['counts']['query_states_on_supported']['not_evaluated'], 3)
            self.assertEqual(result['arrays']['group_keys'].shape, (0, 4))
            self.assertEqual(result['arrays']['query_background_bits'].shape, (0, 3))
            np.testing.assert_array_equal(result['arrays']['group_ptr'], [0])
        result = run(np.zeros_like(mask), None, None)
        self.assertEqual(result['counts']['reasons']['unsupported'], 4)
        with self.assertRaises(ValueError): run(mask, None, None)

    def test_sparse_absolute_ids_high_bit_and_signed_zero_are_exact(self):
        mask = np.ones((1, 4), bool)
        side = dict(bits=np.array([[1 << 63, 18, 1 << 63, 18]], np.uint64),
            censored=np.zeros_like(mask), exterior=np.zeros_like(mask), visible=mask.copy(),
            background_bits=np.array([[[0., -0., 1.], [-0., 0., 1.], [0., 0., 1.], [-0., -0., 1.]]], np.float32).view(np.uint32))
        held = deepcopy(side); held['bits'] |= np.uint64(16)
        result = run(mask, side, held, local_shape=(1, 4), query_position=(0, 0), held_position=(0, 0))
        np.testing.assert_array_equal(result['arrays']['group_keys'][:, 0], np.array([18, 1 << 63], np.uint64))
        np.testing.assert_array_equal(result['arrays']['candidate_group_id'], [1, 0, 1, 0])
        self.assertEqual(result['arrays']['query_background_bits'].tobytes(), side['background_bits'].tobytes())
        self.assertEqual(result['contract']['source_ids'], [1, 4, 63])

    def test_certified_exterior_missing_and_extreme_geometry_do_not_alias(self):
        mask = np.ones((1, 3), bool)
        side = dict(bits=np.zeros(mask.shape, np.uint64), censored=np.zeros_like(mask),
            exterior=mask.copy(), visible=mask.copy(), background_bits=np.zeros((*mask.shape, 3), np.uint32))
        for position in ((-(1 << 63), 0), ((1 << 63)-1, 0), (0, -(1 << 63)), (0, (1 << 63)-1)):
            result = run(mask, side, side, query_position=position, held_position=position)
            self.assertEqual(result['counts']['candidate_occurrences'], 3)
            np.testing.assert_array_equal(result['arrays']['group_keys'], [[0, 0, 1, 1]])
            missing = deepcopy(side); missing['exterior'][:] = False
            result = run(mask, missing, side, query_position=position, held_position=position)
            self.assertEqual(result['counts']['reasons']['query_missing'], 3)
            self.assertEqual(result['counts']['candidate_occurrences'], 0)
        with self.assertRaises(ValueError):
            run(mask, side, side, query_position=(0, 0), held_position=(0, 0), local_shape=(1, 3))

    def test_censoring_is_not_cancelled_or_reduced_to_uncensored_members(self):
        mask = np.ones((1, 3), bool)
        side = dict(bits=np.full(mask.shape, (1 << 63) | 18, np.uint64), censored=mask.copy(),
            exterior=np.zeros_like(mask), visible=mask.copy(), background_bits=np.zeros((*mask.shape, 3), np.uint32))
        result = run(mask, side, side, query_position=(0, 0), held_position=(0, 0), local_shape=mask.shape)
        self.assertEqual(result['counts']['reasons']['both_censored'], 3)
        self.assertEqual(result['counts']['candidate_occurrences'], 0)
        side['censored'][0, 0] = False
        held = deepcopy(side); held['bits'][0, 1] = 0; held['censored'][0, 1] = False
        result = run(mask, side, held, query_position=(0, 0), held_position=(0, 0), local_shape=mask.shape)
        self.assertEqual(result['counts']['reasons']['query_censored_held_missing'], 1)
        self.assertEqual(result['counts']['candidate_occurrences'], 1)

    def test_every_evaluated_side_pair_and_accepted_boundary_is_accounted(self):
        def side(state):
            shape = (1, 1)
            return dict(bits=np.full(shape, 16 if state in ('observed', 'censored') else 0, np.uint64),
                censored=np.full(shape, state == 'censored'), exterior=np.full(shape, state == 'exterior'),
                visible=np.full(shape, state != 'occluded'), background_bits=np.zeros((*shape, 3), np.uint32))
        names = ('occluded', 'missing', 'censored', 'observed', 'exterior')
        for qname in names:
            for hname in names:
                for supported in (False, True):
                    query, held = side(qname), side(hname)
                    expected = oracle_reason(supported, False, False, qname, hname)
                    result = run(np.full((1, 1), supported), query, held, local_shape=(1, 1),
                        query_position=(10, 0) if qname == 'exterior' else (0, 0),
                        held_position=(10, 0) if hname == 'exterior' else (0, 0))
                    self.assertEqual(result['counts']['reasons'][expected], 1)
                    self.assertEqual(result['arrays']['reason'][0, 0], REASONS[expected])
                    self.assertEqual(sum(result['counts']['reasons'].values()), 1)

    def test_held_self_member_missing_is_ineligible_without_erasing_censoring(self):
        mask = np.ones((1, 3), bool)
        query = dict(bits=np.full(mask.shape, 16, np.uint64), censored=np.zeros_like(mask),
            exterior=np.zeros_like(mask), visible=mask.copy(), background_bits=np.zeros((*mask.shape, 3), np.uint32))
        held = deepcopy(query)
        held['bits'][:] = [2, 2, 0]
        held['censored'][0, 1] = True
        original = {k: v.tobytes() for k, v in held.items()}
        result = run(mask, query, held, local_shape=mask.shape, query_position=(0, 0), held_position=(0, 0))
        self.assertEqual(result['counts']['held_self_missing_on_supported'], 3)
        self.assertEqual(result['counts']['candidate_occurrences'], 0)
        np.testing.assert_array_equal(result['arrays']['held_state'], [[SIDE_STATES['missing'], SIDE_STATES['censored'], SIDE_STATES['missing']]])
        self.assertEqual(result['counts']['reasons']['held_missing'], 2)
        self.assertEqual(result['counts']['reasons']['held_censored'], 1)
        self.assertTrue(result['arrays']['held_self_missing'].all())
        self.assertEqual({k: v.tobytes() for k, v in held.items()}, original)
        disabled = run(mask, query, held, clean=True, local_shape=mask.shape,
            query_position=(0, 0), held_position=(0, 0))
        self.assertFalse(disabled['arrays']['held_self_missing'].any())
        with self.assertRaises(ValueError): run(mask, query, None, clean=True)

    def test_every_invalid_bit_visibility_and_exterior_combination_refuses(self):
        mask = np.ones((1, 2), bool)
        side = dict(bits=np.full(mask.shape, 16, np.uint64), censored=np.zeros_like(mask),
            exterior=np.zeros_like(mask), visible=mask.copy(), background_bits=np.zeros((*mask.shape, 3), np.uint32))
        for mutation in ('foreign_bit', 'empty_censor', 'hidden_bits', 'exterior_bits', 'exterior_inside',
                'nan', 'out_of_range', 'wrong_dtype', 'missing_field', 'extra_field'):
            damaged = deepcopy(side)
            if mutation == 'foreign_bit': damaged['bits'][0, 0] = 1
            elif mutation == 'empty_censor': damaged['bits'][0, 0] = 0; damaged['censored'][0, 0] = True
            elif mutation == 'hidden_bits': damaged['visible'][0, 0] = False
            elif mutation == 'exterior_bits': damaged['exterior'][0, 0] = True
            elif mutation == 'exterior_inside': damaged['bits'][0, 0] = 0; damaged['exterior'][0, 0] = True
            elif mutation == 'nan': damaged['background_bits'][0, 0, 0] = 0x7fc00000
            elif mutation == 'out_of_range': damaged['background_bits'].view(np.float32)[0, 0, 0] = 256
            elif mutation == 'wrong_dtype': damaged['bits'] = damaged['bits'].astype(np.int64)
            elif mutation == 'missing_field': del damaged['visible']
            else: damaged['known'] = mask.copy()
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                run(mask, damaged, side, query_position=(0, 0), held_position=(0, 0), local_shape=mask.shape)
            with self.subTest(disabled=mutation), self.assertRaises(ValueError):
                run(np.zeros_like(mask), damaged, side, clean=True,
                    query_position=(0, 0), held_position=(0, 0), local_shape=mask.shape)

    def test_metadata_flags_rosters_and_positions_fail_without_silent_coercion(self):
        mask = np.ones((1, 1), bool)
        for changes in (dict(source_ids=(4, 1, 63)), dict(source_ids=(1, 4, 4)), dict(source_ids=(1, 4, 64)),
                dict(source_ids=(1, True, 4)), dict(source_ids=(1, 63)), dict(source_ids=()),
                dict(held_source_id=True), dict(held_source_id=0), dict(output_index=-1), dict(output_index=2.),
                dict(clean=np.bool_(True)), dict(anchor=1), dict(context_membership_confirmed=False),
                dict(context_provenance=''), dict(accepted_support_provenance=''),
                dict(exterior_confirmed=True, exterior_provenance=None),
                dict(exterior_confirmed=False, exterior_provenance='unbound'),
                dict(query_position=(1., 0)), dict(held_position=(0, 1 << 63)),
                dict(local_shape=(1, 0)), dict(local_shape=((1 << 63)-1, 2))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                run(mask, None, None, **dict(dict(clean=True), **changes))

    def test_outputs_are_immutable_independent_and_noncontiguous_inputs_preserved(self):
        mask = np.ones((2, 2), bool)
        side = dict(bits=np.full(mask.shape, 16, np.uint64), censored=np.zeros_like(mask),
            exterior=np.zeros_like(mask), visible=mask.copy(), background_bits=np.arange(12, dtype=np.float32).reshape(2, 2, 3).view(np.uint32))
        side = {k: v[:, ::-1] for k, v in side.items()}
        original = {k: v.copy() for k, v in side.items()}
        result = run(mask, side, side, local_shape=mask.shape, query_position=(0, 0), held_position=(0, 0))
        for key, value in side.items(): self.assertEqual(value.tobytes(), original[key].tobytes())
        for value in result['arrays'].values():
            self.assertFalse(value.flags.writeable)
            with self.assertRaises(ValueError): value.setflags(write=True)
        saved = result['arrays']['query_background_bits'].tobytes()
        side['background_bits'][:] = 0
        self.assertEqual(result['arrays']['query_background_bits'].tobytes(), saved)


if __name__ == '__main__':
    unittest.main()
