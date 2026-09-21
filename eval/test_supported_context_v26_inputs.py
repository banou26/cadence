"""Tiny metadata controls: native containers are deliberately unreadable NPZs."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from probes import supported_context_v26_inputs as subject
from probes.run_regression import SCENE_IDS


def digest(data):
    return hashlib.sha256(data).hexdigest()


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding='ascii')
    return subject.sha(path)


class Metadata:
    """The whole12-case clock graph, with tiny byte files and no video/arrays."""
    def __init__(self, directory):
        self.root = Path(directory)
        self.accepted, self.previous = self.root/'v26', self.root/'v25'
        self.independent = self.root/'independent/report.json'
        self.buckets = self.root/'buckets'
        self.keys = sorted(scene+'-'+condition for scene in SCENE_IDS
                           for condition in ('clean', 'grain'))
        self.native_path = self.accepted/'review/report.json'
        self.design_path = self.accepted/'suite-design.json'
        self.marker_path = self.accepted/'all-sources-replayed.json'
        self.freeze_path = self.accepted/'review/audit-inputs-frozen.json'
        self.old_receipt = self.previous/'acceptance.json'
        self.old_receipt_hash = put(self.old_receipt, {'status': 'complete'})
        self.evidence = self.previous/'evidence.npz'
        self.evidence.write_bytes(b'not an NPZ; forbidden error payload')
        self.producer_name = 'probes/supported_context_v26_inputs.py'
        self.producer_path = subject.ROOT/self.producer_name
        self.producer_hash = subject.sha(self.producer_path)
        self.producer_snapshot = self.accepted/'producers'/self.producer_name
        self.producer_snapshot.parent.mkdir(parents=True)
        self.producer_snapshot.write_bytes(self.producer_path.read_bytes())
        self.producers = {self.producer_name: self.producer_hash}
        self.support_hash = digest(b'current V26 mask')
        self.incoming_hash = digest(b'incoming V25 mask, deliberately different')
        self.base, self.meta, self.pre, self.old_pre, self.specs, self.reports = {}, {}, {}, {}, {}, {}
        self.mask_bindings = {}
        for key in self.keys:
            scene, condition = key.rsplit('-', 1)
            hashes = {str(i): digest((key+str(i)).encode()) for i in range(49)}
            roster = {str(i): 'a' if i < 25 else 'b' for i in range(49)}
            clean = condition == 'clean'
            kwargs = dict(scene_id=scene, noise_sigma=0. if clean else 1.7, screen_shape=[2, 3])
            self.base[key] = dict(key=key, condition=condition, fixture_kwargs=kwargs,
                local_shape=[2, 2], screen_shape=[2, 3], source_hashes=hashes,
                outside_known={'a': True, 'b': False}, contextual_zero_noise_confirmed=clean,
                contextual_contract_provenance='independent source declaration')
            self.meta[key] = dict(key=key, fixture_kwargs=kwargs, independent_clean_confirmed=clean)
            pre = dict(status='complete_source_only_replay', key=key, inherited_passes=7,
                opaque_passes=3, source_hashes=hashes, source_roster=roster,
                query_target_access=False, original_frames_per_pass=49,
                evidence_bindings={str(self.evidence): subject.sha(self.evidence)},
                proposal_pixels={'a': 1, 'b': 2}, elapsed_seconds=2.)
            self.pre[key], self.old_pre[key] = pre, dict(pre, elapsed_seconds=1.)
            frames = []
            for index in range(121):
                path = self.accepted/'review'/key/'maps'/f'{index:05d}.npz'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'not an NPZ; forbidden native error payload')
                value = subject.sha(path)
                self.mask_bindings[str(path)] = value
                frames.append(dict(output_index=index, source_id=index*24//60,
                    drawing_id=roster[str(index*24//60)], query_translation=[index-20, 7],
                    coincident_original=index % 5 == 0,
                    support_sha256=self.support_hash, accepted_support_sha256=self.incoming_hash,
                    error_map=dict(path=f'maps/{index:05d}.npz', sha256=value)))
            self.reports[key] = dict(status='complete', scene_id=scene, condition=condition,
                corpus_sha256=digest(b'fixed corpus'), fixture_kwargs=kwargs, source_hashes=hashes,
                clock=dict(subject.CLOCK), policy={'fixed': 'V26'}, frames=frames,
                source_anchors=[dict(source_id=i, original_exact=True) for i in range(49)],
                source_replay=dict(status='exact_source_and_evidence_replay', original_sources=49,
                    original_passes=3, inherited_original_passes=7, source_roster_complete=True,
                    all_original_clocks_and_hashes_verified=True,
                    query_artwork_access=False, target_capability_received=False))
            self.specs[key] = dict(key=key, fixture_kwargs=kwargs,
                local_shape=[2, 2], screen_shape=[2, 3], source_hashes=hashes,
                source_roster=roster, clean_confirmed=clean,
                clean_provenance='independent source declaration' if clean else None,
                canonical_inputs={}, bucket_inputs={}, calibration_input={}, input_bindings={})
        self.save()

    def save(self):
        source = {str(self.old_receipt): self.old_receipt_hash,
            str(self.evidence): subject.sha(self.evidence), str(self.producer_path): self.producer_hash}
        registry = dict(status='complete', cases={})
        marker = dict(status='complete_before_any_query', policy={'fixed': 'V26'}, cases={},
                      original_replay_occurrences=5880, all49_originals_all12_cases=True)
        source_new, outputs, case_entries = {}, dict(self.mask_bindings), {}
        for key in self.keys:
            bp = self.previous/key/'base.json'
            source[str(bp)] = put(bp, self.base[key])
            mp = self.buckets/key/'meta.json'
            self.meta[key].update(base_fit_path=str(bp), base_fit_sha256=source[str(bp)])
            source[str(mp)] = put(mp, self.meta[key])
            registry['cases'][key] = dict(fit_path=str(mp), fit_sha256=source[str(mp)])
            old = self.previous/'source-preflight'/(key+'.json')
            source[str(old)] = put(old, self.old_pre[key])
            pre = self.accepted/'source-preflight'/(key+'.json')
            source_new[str(pre)] = put(pre, self.pre[key])
            marker['cases'][key] = dict(path=str(pre), sha256=source_new[str(pre)], report=self.pre[key])
            rp = self.accepted/'review'/key/'report.json'
            outputs[str(rp)] = put(rp, self.reports[key])
            case_entries[key] = dict(report_path=key+'/report.json', report_sha256=outputs[str(rp)])
        registry_path = self.buckets/'all-fits-frozen.json'
        source[str(registry_path)] = put(registry_path, registry)
        self.inputs = dict(cases=self.specs, bindings=source, producers=self.producers,
            corpus_sha256=digest(b'fixed corpus'), accepted_run=str(self.previous),
            accepted_receipts={str(self.old_receipt): self.old_receipt_hash})
        self.design = dict(status='frozen_before_source_replay_or_query', policy={'fixed': 'V26'},
            accepted_run=str(self.previous), corpus_sha256=self.inputs['corpus_sha256'],
            cases=self.keys, input_bindings=source, producers=self.producers,
            all_twelve_candidates_fixed_before_target=True)
        source_new[str(self.design_path)] = put(self.design_path, self.design)
        marker['suite_design_sha256'] = source_new[str(self.design_path)]
        source_new[str(self.marker_path)] = put(self.marker_path, marker)
        self.marker = marker
        self.freeze = dict(status='frozen_before_any_query', policy={'fixed': 'V26'},
            files={**source, **source_new}, producers=self.producers, all_twelve_sources_replayed=True)
        freeze_hash = put(self.freeze_path, self.freeze)
        self.native = dict(status='complete', candidate=str(self.accepted),
            reference=str(self.previous/'review'), cases_with_regressions=[],
            cases_with_nonexact_additions=[], policy={'fixed': 'V26'},
            corpus_sha256=self.inputs['corpus_sha256'], cases=case_entries,
            verified_output_bindings=outputs, audit_inputs_sha256=freeze_hash)
        self.audit = dict(status='complete', review=str(self.accepted/'review'),
            reference=str(self.previous/'review'), quality_passed=True, all_added_support_exact=True,
            all_bound_files_unchanged=True, cases={key: {} for key in self.keys},
            bindings={**source, **source_new, **outputs, str(self.freeze_path): freeze_hash,
                      str(self.producer_snapshot): self.producer_hash})
        self.seal()

    def seal(self):
        self.pins = {str(self.native_path): put(self.native_path, self.native),
                     str(self.independent): put(self.independent, self.audit)}

    def load(self, source_loader=None):
        return subject.load_inputs(self.accepted, self.independent, self.buckets,
            pins=self.pins, source_loader=source_loader or (lambda: self.inputs))


class InputsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.data = Metadata(self.temp.name)

    def test_complete_current_support_metadata_without_any_array_decode(self):
        data = self.data
        before = deepcopy(data.inputs)
        with patch('numpy.load', side_effect=AssertionError('NPZ access is forbidden')), \
                patch.object(subject.accepted_sources, 'load_inputs', return_value=data.inputs) as base:
            result = subject.load_inputs(data.accepted, data.independent, data.buckets, pins=data.pins)
        base.assert_called_once_with()
        self.assertEqual(data.inputs, before)
        self.assertEqual(len(result['cases']), 12)
        self.assertEqual(result['accepted_run'], str(data.accepted))
        self.assertEqual(result['source_accepted_run'], str(data.previous))
        self.assertEqual(result['accepted_receipts'], data.pins)
        self.assertEqual(result['corpus_sha256'], data.inputs['corpus_sha256'])
        self.assertEqual(result['producers'], data.producers)
        for key, spec in result['cases'].items():
            self.assertEqual(len(spec['masks']), 121)
            self.assertEqual(spec['source_hashes'], data.specs[key]['source_hashes'])
            self.assertEqual(spec['outside_known'], {'a': True, 'b': False})
            for index, row in enumerate(spec['masks']):
                self.assertEqual(row['expected_support_sha256'], data.support_hash)
                self.assertNotEqual(row['expected_support_sha256'], data.incoming_hash)
                self.assertEqual(row['source_id'], index*24//60)
                self.assertEqual(row['drawing_id'], spec['source_roster'][str(index*24//60)])
                self.assertEqual(row['query_translation'], [index-20, 7])
                self.assertEqual(row['array'], 'known')
                self.assertEqual(result['bindings'][row['path']], row['sha256'])
        self.assertEqual(subject.previous.POLICY['accepted_revision'], 'V25')
        self.assertFalse(subject.previous.POLICY['v26_support_claim'])
        self.assertEqual(subject.POLICY['accepted_revision'], 'V26')
        self.assertTrue(subject.POLICY['fresh_v26_source_memberships'])
        self.assertFalse(subject.POLICY['reused_v25_query_archives'])

    def test_current_hash_missing_cannot_fall_back_to_incoming(self):
        del self.data.reports[self.data.keys[0]]['frames'][0]['support_sha256']
        self.data.save()
        with self.assertRaisesRegex(ValueError, 'current support hash'):
            self.data.load()

    def test_incoming_hash_is_not_a_mask_input(self):
        for report in self.data.reports.values():
            for row in report['frames']:
                del row['accepted_support_sha256']
        self.data.save()
        result = self.data.load()
        self.assertEqual(result['cases'][self.data.keys[0]]['masks'][0]['expected_support_sha256'],
                         self.data.support_hash)

    def test_missing_case_in_either_acceptance_receipt_refuses(self):
        for name in ('native', 'audit'):
            with self.subTest(name=name):
                self.data.save()
                getattr(self.data, name)['cases'].pop(self.data.keys[0])
                self.data.seal()
                with self.assertRaisesRegex(ValueError, 'all six distinct scenes'):
                    self.data.load()

    def test_missing_frame_or_incomplete_original_roster_refuses(self):
        key = self.data.keys[0]
        for field in ('frames', 'source_anchors'):
            with self.subTest(field=field):
                original = deepcopy(self.data.reports[key][field])
                self.data.reports[key][field].pop()
                self.data.save()
                with self.assertRaisesRegex(ValueError, 'clock association'):
                    self.data.load()
                self.data.reports[key][field] = original

    def test_current_mask_requires_both_native_and_independent_binding(self):
        path = next(iter(self.data.mask_bindings))
        for graph in ('native', 'audit'):
            with self.subTest(graph=graph):
                self.data.save()
                binding = (self.data.native['verified_output_bindings'] if graph == 'native'
                           else self.data.audit['bindings'])
                binding.pop(path)
                self.data.seal()
                with self.assertRaisesRegex(ValueError, 'mask container|independent binding'):
                    self.data.load()

    def test_case_report_requires_both_graphs(self):
        path = str(self.data.accepted/'review'/self.data.keys[0]/'report.json')
        for graph in ('native', 'audit'):
            with self.subTest(graph=graph):
                self.data.save()
                binding = (self.data.native['verified_output_bindings'] if graph == 'native'
                           else self.data.audit['bindings'])
                binding.pop(path)
                self.data.seal()
                with self.assertRaisesRegex(ValueError, 'case report|independent binding'):
                    self.data.load()

    def test_native_frame_association_mutations_refuse(self):
        row = self.data.reports[self.data.keys[0]]['frames'][1]
        original = deepcopy(row)
        for field, value in (('output_index', True), ('source_id', 1), ('drawing_id', 'b'),
                             ('query_translation', [0.5, 7]), ('coincident_original', True),
                             ('support_sha256', 'not a hash'),
                             ('error_map', dict(row['error_map'], path='maps/00000.npz'))):
            with self.subTest(field=field):
                row.clear(); row.update(deepcopy(original)); row[field] = value
                self.data.save()
                with self.assertRaisesRegex(ValueError, 'frame clock|mask container'):
                    self.data.load()

    def test_source_identity_geometry_clean_and_exterior_mismatch_refuse(self):
        key = self.data.keys[0]
        original = deepcopy(self.data.base[key])
        for field, value in (('source_hashes', {'0': digest(b'wrong')}), ('local_shape', [3, 2]),
                             ('fixture_kwargs', {}), ('contextual_zero_noise_confirmed', False),
                             ('outside_known', {'a': True, 'b': 1})):
            with self.subTest(field=field):
                self.data.base[key] = dict(deepcopy(original), **{field: value})
                self.data.save()
                with self.assertRaisesRegex(ValueError, 'source fixture'):
                    self.data.load()

    def test_v26_preflight_must_equal_inherited_source_evidence(self):
        self.data.pre[self.data.keys[0]] = dict(self.data.pre[self.data.keys[0]], opaque_passes=4)
        self.data.save()
        with self.assertRaisesRegex(ValueError, 'pinned complete source-only provenance'):
            self.data.load()

    def test_native_source_summary_is_a_distinct_role_but_must_match_contract(self):
        key = self.data.keys[0]
        self.assertNotEqual(self.data.pre[key], self.data.reports[key]['source_replay'])
        self.data.reports[key]['source_replay']['target_capability_received'] = True
        self.data.save()
        with self.assertRaisesRegex(ValueError, 'native source replay summary'):
            self.data.load()

    def test_preflight_missing_from_source_audit_refuses(self):
        path = str(self.data.accepted/'source-preflight'/(self.data.keys[0]+'.json'))
        self.data.freeze['files'].pop(path)
        value = put(self.data.freeze_path, self.data.freeze)
        self.data.native['audit_inputs_sha256'] = value
        self.data.audit['bindings'][str(self.data.freeze_path)] = value
        self.data.seal()
        with self.assertRaisesRegex(ValueError, 'source preflight audit binding'):
            self.data.load()

    def test_pinned_acceptance_status_and_bytes_refuse_changes(self):
        self.data.audit['quality_passed'] = False
        self.data.seal()
        with self.assertRaisesRegex(ValueError, 'receipt status'):
            self.data.load()
        self.data.save()
        self.data.native_path.write_text('{}', encoding='ascii')
        with self.assertRaises(ValueError):
            self.data.load()

    def test_late_native_container_mutation_refuses_before_return(self):
        first_mask = Path(next(iter(self.data.mask_bindings)))
        last_report = self.data.accepted/'review'/self.data.keys[-1]/'report.json'
        actual_read = subject.read

        def mutate(path):
            result = actual_read(path)
            if Path(path) == last_report:
                first_mask.write_bytes(b'changed after first verification')
            return result

        with patch.object(subject, 'read', side_effect=mutate):
            with self.assertRaises(ValueError):
                self.data.load()

    def test_late_source_mutation_refuses_before_return(self):
        last_report = self.data.accepted/'review'/self.data.keys[-1]/'report.json'
        actual_read = subject.read

        def mutate(path):
            result = actual_read(path)
            if Path(path) == last_report:
                self.data.evidence.write_bytes(b'changed source evidence')
            return result

        with patch.object(subject, 'read', side_effect=mutate):
            with self.assertRaises(ValueError):
                self.data.load()


if __name__ == '__main__':
    unittest.main()
