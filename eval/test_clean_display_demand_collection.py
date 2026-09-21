import argparse
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from eval.test_clean_display_family_collection import input_pack, load as load_source_pack
from eval.test_clean_opaque_component_collection import ImmediatePool
from probes import collect_clean_display_demands as demand
from probes import collect_clean_display_families as census
from probes.regression_profile_stage import read, sha
from probes.run_null_component_regression import merge_bindings, producer_bindings


def toy(clean=True):
    shape, local_shape = (3, 7), (1, 5)
    owners = ['a' if i % 2 == 0 else 'b' for i in range(49)]
    matrices = [np.array([[1., 0., 1.], [0., 1., 1.], [0., 0., 1.]]) for _ in owners]
    table = dict(candidate_mask=np.array([[True, True, False, True, True]]),
        state=np.array([[2, 1, 0, 2, 2]], np.uint8), family_id=np.array([[0, -1, -1, 1, 1]], np.int32))
    contract = dict(key='coast-clean' if clean else 'coast-grain',
        source_spec=dict(clean_confirmed=clean, local_shape=local_shape, screen_shape=shape,
            source_roster={str(i): v for i, v in enumerate(owners)}),
        masks=[dict(path=str(i), array='known', output_index=i) for i in range(121)])
    def mask(path, unused_shape):
        known = np.ones(shape, bool)
        if int(path) != 0:
            known[1] = False
        return known
    calls = []
    visible = np.ones(shape, bool); visible[1, 5] = False
    background = np.full((*shape, 3), 80., np.float32)
    def provider(spec):
        calls.append('provider')
        return SimpleNamespace(visibility=lambda i: visible,
            background=lambda i: calls.append(i) or background)
    return contract, {'a': deepcopy(table), 'b': deepcopy(table)}, matrices, owners, mask, provider, calls


def source_pack(root):
    pack = input_pack(root/'input')
    accepted, independent, _, pins, cases = pack
    native_path = accepted/'review/report.json'
    native, checked = read(native_path), read(independent)
    for key in cases:
        for index in range(121):
            known = np.ones((4, 5), bool)
            if index:
                known[1, 2] = False
            path = accepted/'review'/key/'maps'/f'{index:05d}.npz'
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, known=known, error=np.full((4, 5), 12345., np.float32))
            native['verified_output_bindings'][str(path)] = sha(path)
            checked['bindings'][str(path)] = sha(path)
    native_path.write_text(json.dumps(native))
    checked['bindings'][str(native_path)] = sha(native_path)
    independent.write_text(json.dumps(checked))
    pins.update({str(native_path): sha(native_path), str(independent): sha(independent)})
    inputs = load_source_pack(pack)
    output = root/'source'
    with patch.object(census, 'load_inputs', return_value=inputs), \
            patch.object(census, '_source_case', side_effect=lambda spec: cases[spec['key']][0]), \
            patch.object(census, 'ProcessPoolExecutor', ImmediatePool):
        report = census.run(argparse.Namespace(out=output, workers=1))
    source_pins = {str(output/name): sha(output/name) for name in ('report.json', 'suite-design.json')}
    design = read(output/'suite-design.json')
    bindings = merge_bindings(inputs['bindings'], report['output_bindings'], source_pins,
                             producer_bindings(output, design['producers']))
    reviewer = root/'source-review/report.json'
    reviewer.parent.mkdir()
    freeze = reviewer.parent/'inputs-frozen.json'
    policy = dict(schema='independent_source_fixture', original_visibility_replayed=False)
    freeze.write_text(json.dumps(dict(source=str(output), policy=policy, bindings=bindings)))
    reviewer.write_text(json.dumps(dict(status='complete_independent_source_artifact_review', policy=policy,
        source=str(output), source_report_sha256=source_pins[str(output/'report.json')],
        source_design_sha256=source_pins[str(output/'suite-design.json')], inputs_frozen_sha256=sha(freeze),
        bindings=bindings, cases={key: {} for key in cases}, all_bound_files_unchanged=True,
        all_twelve_cases_checked=True)))
    options = dict(pins=source_pins, source_inputs=inputs, review=reviewer,
                   review_pins={str(reviewer): sha(reviewer), str(freeze): sha(freeze)})
    return output, options


class DemandCollectionTests(unittest.TestCase):
    def test_all_unknown_indices_reasons_and_exact_request_namespaces(self):
        contract, tables, matrices, owners, mask, provider, calls = toy()
        arrays, frames = demand.collect_demands(contract, tables, matrices, owners,
            mask_reader=mask, provider_factory=provider)
        self.assertEqual(len(frames), 121)
        self.assertEqual(frames[0]['status'], 'zero_unknown')
        self.assertNotIn(0, calls)
        self.assertEqual(frames[1]['reason_counts'], dict(requested=2, occluded=1,
            outside_canvas=2, canonical_supported=1, unseen_source=1))
        for art, data in arrays.items():
            self.assertEqual(len(data['request_family_id']), 2)
            np.testing.assert_array_equal(data['request_family_id'], [0, 1])
            self.assertEqual(int(data['request_occurrences'].sum()),
                sum(f['requested_count'] for f in frames if f['drawing_id'] == art))
            self.assertEqual(len(data['screen_flat_index']),
                sum(f['unknown_count'] for f in frames if f['drawing_id'] == art))
            for value in data.values():
                with self.assertRaises(ValueError):
                    value.setflags(write=True)

    def test_signed_zero_and_single_bit_background_differences_are_not_merged(self):
        contract, tables, matrices, owners, mask, _, _ = toy()
        background = np.full((3, 7, 3), 80., np.float32)
        def color(index):
            value = background.copy()
            value[1, 1, 0] = np.float32(-0.) if index % 3 == 0 else np.float32(0.)
            if index % 3 == 2:
                value[1, 1, 0] = np.nextafter(np.float32(0), np.float32(1))
            return value
        provider = SimpleNamespace(visibility=lambda i: np.ones((3, 7), bool), background=color)
        arrays, _ = demand.collect_demands(contract, tables, matrices, owners,
            mask_reader=mask, provider_factory=lambda spec: provider)
        for data in arrays.values():
            bits = data['request_background_bits'][data['request_family_id'] == 0, 0]
            self.assertEqual(set(bits.tolist()), {0, 1, 1 << 31})

    def test_grain_and_zero_unknown_frames_never_construct_query_provider(self):
        for clean in (False, True):
            contract, tables, matrices, owners, mask, _, _ = toy(clean)
            if clean:
                mask = lambda path, shape: np.ones(shape, bool)
            def forbidden(spec):
                raise AssertionError('query context forbidden')
            arrays, frames = demand.collect_demands(contract, tables, matrices, owners,
                mask_reader=mask, provider_factory=forbidden)
            self.assertEqual(len(frames), 121)
            self.assertTrue(all(len(a['request_family_id']) == 0 for a in arrays.values()))
            self.assertTrue(all(f['background_sha256'] is None for f in frames))

    def test_unseen_only_unknowns_do_not_request_background(self):
        contract, tables, matrices, owners, _, _, _ = toy()
        def mask(path, shape):
            value = np.ones(shape, bool); value[1, 2] = False
            return value
        provider = SimpleNamespace(visibility=lambda i: np.ones((3, 7), bool),
            background=lambda i: self.fail('unseen context must not become an equation'))
        arrays, frames = demand.collect_demands(contract, tables, matrices, owners,
            mask_reader=mask, provider_factory=lambda spec: provider)
        self.assertTrue(all(f['reason_counts']['unseen_source'] == 1 for f in frames))
        self.assertTrue(all(len(a['request_family_id']) == 0 for a in arrays.values()))

    def test_offscreen_entry_preserves_native_clock_art_and_canonical_indices(self):
        contract, tables, matrices, owners, mask, provider, _ = toy()
        matrices[0][:2, 2] = [-2, 1]
        arrays, frames = demand.collect_demands(contract, tables, matrices, owners,
            mask_reader=mask, provider_factory=provider)
        self.assertEqual(frames[1]['position'], [-1, 1])
        self.assertEqual(frames[1]['source_id'], 0)
        self.assertEqual(frames[1]['drawing_id'], 'a')
        self.assertEqual(frames[3]['source_id'], 1)
        self.assertEqual(frames[3]['drawing_id'], 'b')
        data = arrays['a']
        start, stop = data['frame_ptr'][1:3]
        np.testing.assert_array_equal(data['screen_flat_index'][start:stop], np.arange(7, 14))
        np.testing.assert_array_equal(data['canonical_flat_index'][start:stop], [1, 2, 3, 4, -1, -1, -1])

    def test_known_only_reader_cannot_decode_error_member(self):
        class Archive:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def __getitem__(self, key):
                self_key.append(key)
                if key != 'known':
                    raise AssertionError('error access forbidden')
                return np.ones((2, 3), bool)
        self_key = []
        with patch.object(demand.np, 'load', return_value=Archive()):
            result = demand.known_only('unused', (2, 3))
        self.assertEqual(self_key, ['known'])
        with self.assertRaises(ValueError):
            result.setflags(write=True)

    def test_fractional_foreground_coverage_is_excluded_not_rejected(self):
        front = np.array([[0., .25, 1.]], np.float32)
        truth = SimpleNamespace(_occluder=(None, front), background_at=lambda t: np.zeros((1, 3, 3), np.float32))
        with patch('eval.regression_fixture.make_regression_case', return_value=SimpleNamespace(truth=truth)):
            provider = demand._query_provider(dict(fixture_kwargs={}, screen_shape=(1, 3)))
        np.testing.assert_array_equal(provider.visibility(0), [[True, False, False]])

    def test_missing_frame_order_and_bad_background_refuse_without_solves(self):
        for bad in ('missing', 'order', 'float64', 'nan'):
            contract, tables, matrices, owners, mask, provider, _ = toy()
            if bad == 'missing': contract['masks'].pop()
            if bad == 'order': contract['masks'][1]['output_index'] = 2
            if bad in ('float64', 'nan'):
                rgb = np.zeros((3, 7, 3), np.float64 if bad == 'float64' else np.float32)
                if bad == 'nan': rgb[0, 0, 0] = np.nan
                provider = lambda spec: SimpleNamespace(visibility=lambda i: np.ones((3, 7), bool), background=lambda i: rgb)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                demand.collect_demands(contract, tables, matrices, owners, mask_reader=mask, provider_factory=provider)

    def test_resource_cap_refuses_instead_of_dropping_unknowns(self):
        contract, tables, matrices, owners, mask, provider, _ = toy()
        with patch.object(demand, 'MAX_UNKNOWN_PER_CASE', 1), self.assertRaisesRegex(ValueError, 'no truncation'):
            demand.collect_demands(contract, tables, matrices, owners, mask_reader=mask, provider_factory=provider)

    def test_complete_frozen_census_metadata_then_all12_demands_and_rebound_defects(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, options = source_pack(root)
            with patch('eval.regression_fixture.make_regression_case', side_effect=AssertionError('no fixture before freeze')), \
                    patch.object(demand, '_query_provider', side_effect=AssertionError('no query before freeze')):
                inputs = demand.load_inputs(source, **options)
            output, calls = root/'demands', []
            def provider(spec):
                frozen = read(output/'suite-design.json')
                self.assertEqual(len(frozen['cases']), 12)
                self.assertTrue((source/'report.json').exists())
                self.assertTrue(spec['clean_confirmed'])
                calls.append(spec['key'])
                return SimpleNamespace(visibility=lambda i: np.ones((4, 5), bool),
                    background=lambda i: np.full((4, 5, 3), 64+.125*i, np.float32))
            with patch.object(demand, 'load_inputs', return_value=inputs), \
                    patch.object(demand, '_query_provider', side_effect=provider), \
                    patch.object(demand, 'ProcessPoolExecutor', ImmediatePool), \
                    patch('probes.clean_display_envelope.CleanDisplayFamily', side_effect=AssertionError('no envelope')):
                report = demand.run(argparse.Namespace(out=output, workers=1))
            self.assertEqual(len(calls), 6)
            self.assertEqual(report['status'], 'all_twelve_demands_frozen_before_any_envelope')
            self.assertFalse(report['envelope_access'])
            self.assertEqual(len(report['cases']), 12)
            item = report['cases']['coast-clean']
            contract = inputs['cases']['coast-clean']
            receipt_path = Path(item['report_path'])
            receipt = read(receipt_path)
            archive_path = receipt_path.parent/'demands-a.npz'
            original_npz, original_json = archive_path.read_bytes(), receipt_path.read_bytes()
            with np.load(archive_path, allow_pickle=False) as archive:
                arrays = {name: archive[name] for name in archive.files}
            for mutation in ('family', 'reasons', 'frame_count', 'screen'):
                changed, detail = {k: v.copy() for k, v in arrays.items()}, deepcopy(receipt)
                if mutation == 'family': changed['request_family_id'] += 1
                elif mutation == 'reasons':
                    frame = next(f for f in detail['frames'] if f['drawing_id'] == 'a' and f['unknown_count'])
                    frame['reason_counts']['outside_canvas'] = 1
                    frame['reason_counts']['requested'] -= 1
                elif mutation == 'frame_count':
                    frame = next(f for f in detail['frames'] if f['drawing_id'] == 'a' and f['unknown_count'])
                    frame['requested_count'] = 0
                else: changed['screen_flat_index'][0] += 1
                np.savez_compressed(archive_path, **changed)
                detail['files']['a']['sha256'] = sha(archive_path)
                receipt_path.write_text(json.dumps(detail))
                rebound = dict(item, report_sha256=sha(receipt_path))
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    demand.verify_case_outputs(rebound, contract)
            archive_path.write_bytes(original_npz); receipt_path.write_bytes(original_json)
            demand.verify_case_outputs(item, contract)
            review = options['review']
            old = review.read_bytes(); review.write_bytes(old+b' ')
            with self.assertRaisesRegex(ValueError, 'independent source artifact review'):
                demand.load_inputs(source, **options)
            review.write_bytes(old)
            reviewed = read(review)
            del reviewed['bindings'][next(iter(reviewed['bindings']))]
            freeze = review.parent/'inputs-frozen.json'
            frozen = read(freeze); frozen['bindings'] = reviewed['bindings']
            freeze.write_text(json.dumps(frozen))
            reviewed['inputs_frozen_sha256'] = sha(freeze)
            review.write_text(json.dumps(reviewed))
            options['review_pins'] = {str(review): sha(review), str(freeze): sha(freeze)}
            with self.assertRaisesRegex(ValueError, 'complete source closure'):
                demand.load_inputs(source, **options)

    def test_incomplete_cases_and_existing_partial_cannot_complete_or_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            partial = root/'partial.npz'; partial.write_bytes(b'preserve')
            with self.assertRaises(ValueError):
                demand.finish(root, {'cases': {}}, 'unused', {}, 0.)
            with patch.object(demand, 'load_inputs', side_effect=AssertionError('must not load')):
                with self.assertRaises(ValueError):
                    demand.run(argparse.Namespace(out=root, workers=1))
            self.assertEqual(partial.read_bytes(), b'preserve')
            self.assertFalse((root/'report.json').exists())


if __name__ == '__main__':
    unittest.main()
