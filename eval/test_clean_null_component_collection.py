import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from probes import collect_clean_null_components as collection
from probes.regression_profile_stage import sha
from probes.v15_scene_pipeline import observation_hash


def fixture(count=6):
    shape, screen_shape = (2, 3), (4, 5)
    originals, roster, calls = [], {}, Counter()
    for index in range(count):
        identity = 'a' if index % 2 == 0 else 'b'
        background = np.full((*screen_shape, 3), 128, np.float32)
        background[1, 1] = 128+4*(index//2)
        matrix = np.eye(3)
        matrix[:2, 2] = [1, 1]
        originals.append(SimpleNamespace(source_id=index, drawing_id=identity, time=index/24,
            image=background.copy(), background=background, unoccluded=np.ones(screen_shape, bool),
            local_to_screen=matrix, known_opaque=None, known_transparent=None))
        roster[index] = identity
    hashes = {str(value.source_id): observation_hash(value) for value in originals}
    canonical = {identity: dict(premultiplied=np.zeros((*shape, 3), np.float32),
        alpha=np.zeros(shape, np.float32), supported=np.zeros(shape, bool),
        observation_count=np.zeros(shape, np.int64), information_ratio=np.zeros(shape, np.float32))
        for identity in ('a', 'b')}
    def source(index):
        calls[index] += 1
        return originals[index]
    case = SimpleNamespace(source_ids=tuple(range(count)), drawing_ids=('a', 'b'),
        local_shape=shape, screen_shape=screen_shape, source_observation=source,
        drawing_id_at_source=roster.__getitem__)
    kwargs = dict(expected_hashes=hashes, expected_roster=roster, canonical=canonical,
        outside_known={'a': False, 'b': False}, clean_confirmed=True,
        clean_provenance='independently declared synthetic clean original')
    return case, originals, calls, kwargs


def archive_fixture(directory, *, condition='clean'):
    case, originals, calls, kwargs = fixture(49)
    files = {}
    for identity, arrays in kwargs['canonical'].items():
        path = directory/('current-'+identity+'.npz')
        np.savez_compressed(path, **arrays)
        files['current-'+identity] = dict(path=path.name, sha256=sha(path))
    fit = dict(condition=condition, source_hashes=kwargs['expected_hashes'],
        fixture_kwargs=dict(scene_id='platform'), files=files, outside_known=kwargs['outside_known'])
    base_path = directory/'base-fit.json'
    base_path.write_text(json.dumps(fit))
    confirmed = condition == 'clean'
    meta = dict(key='platform-'+condition, source_hashes=kwargs['expected_hashes'],
        fixture_kwargs=fit['fixture_kwargs'], base_fit_path=str(base_path),
        base_fit_sha256=sha(base_path), independent_clean_confirmed=confirmed,
        reports={identity: dict(drawing_id=identity, shape=list(case.local_shape),
            source_ids=[i for i, art in kwargs['expected_roster'].items() if art == identity],
            source_fingerprints=[kwargs['expected_hashes'][str(i)]
                for i, art in kwargs['expected_roster'].items() if art == identity],
            zero_noise_confirmed=confirmed) for identity in ('a', 'b')})
    path = directory/'bucket-fit.json'
    path.write_text(json.dumps(meta))
    return case, originals, calls, kwargs, path, meta, base_path, fit


class CleanNullComponentCollectionTests(unittest.TestCase):
    def test_source_wrapper_rosters_and_originals_replay_three_complete_passes(self):
        case, _, calls, kwargs = fixture()
        before = {identity: {name: value.tobytes() for name, value in arrays.items()}
                  for identity, arrays in kwargs['canonical'].items()}
        result = collection.collect_sources(case, **kwargs)
        self.assertEqual(calls, {i: 3 for i in range(6)})
        self.assertEqual(result['a'].report['source_ids'], [0, 2, 4])
        self.assertEqual(result['b'].report['source_ids'], [1, 3, 5])
        self.assertTrue(result['a'].proposal.all())
        for identity, arrays in kwargs['canonical'].items():
            for name, value in arrays.items():
                self.assertEqual(value.tobytes(), before[identity][name])

    def test_grain_replays_all_sources_but_never_proposes_or_collects_null_evidence(self):
        case, _, calls, kwargs = fixture()
        kwargs.update(clean_confirmed=False, clean_provenance=None)
        result = collection.collect_sources(case, **kwargs)
        self.assertEqual(calls, {i: 3 for i in range(6)})
        for value in result.values():
            self.assertFalse(value.proposal.any())
            self.assertFalse(value.to_arrays()['observation_count'].any())
            self.assertEqual(len(value.report['source_fingerprints']), 3)

    def test_missing_roster_wrong_owner_and_original_hash_fail_closed(self):
        case, _, calls, kwargs = fixture()
        case.source_ids = case.source_ids[:-1]
        with self.assertRaisesRegex(ValueError, 'complete archived'):
            collection.collect_sources(case, **kwargs)
        self.assertFalse(calls)
        case.source_ids = tuple(range(6))
        wrong = dict(kwargs, expected_roster=dict(kwargs['expected_roster'], **{}))
        wrong['expected_roster'][0] = 'b'
        with self.assertRaisesRegex(ValueError, 'complete archived'):
            collection.collect_sources(case, **wrong)
        kwargs['expected_hashes']['0'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'bound archive'):
            collection.collect_sources(case, **kwargs)

    def test_source_change_after_freeze_is_not_labeled_a_collected_prior(self):
        case, originals, _, kwargs = fixture()
        count = Counter()
        def changed(index):
            count[index] += 1
            value = originals[index]
            if count[index] > 1:
                return SimpleNamespace(**dict(vars(value), image=value.image+1))
            return value
        case.source_observation = changed
        with self.assertRaisesRegex(ValueError, 'changed after input freeze'):
            collection.collect_sources(case, **kwargs)

    def test_archived_per_art_roster_cannot_omit_or_duplicate_an_original(self):
        with tempfile.TemporaryDirectory() as temp:
            *_, meta, base_path, fit = archive_fixture(Path(temp))
            roster = collection.source_roster(meta, fit)
            self.assertEqual(set(roster), set(range(49)))
            meta['reports']['a']['source_ids'].pop()
            meta['reports']['a']['source_fingerprints'].pop()
            with self.assertRaisesRegex(ValueError, 'omits an original'):
                collection.source_roster(meta, fit)
            meta['reports']['b']['source_ids'][0] = 0
            meta['reports']['b']['source_fingerprints'][0] = fit['source_hashes']['0']
            with self.assertRaisesRegex(ValueError, 'duplicated'):
                collection.source_roster(meta, fit)

    def test_case_archive_preserves_all_evidence_and_copies_canonical_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            case, _, calls, kwargs, path, meta, base_path, fit = archive_fixture(directory)
            task = (meta['key'], path, meta, base_path, fit, directory/'out')
            with patch.object(collection, '_source_case', return_value=case), patch.object(
                    collection, 'case_contract', return_value=(True, kwargs['clean_provenance'])):
                key, item = collection.collect_case(task)
            self.assertEqual(key, 'platform-clean')
            bindings = collection.verify_case_outputs(item)
            self.assertEqual(len(bindings), 7)
            report = json.loads(Path(item['report_path']).read_text())
            self.assertFalse(report['renderer_support_modified'])
            self.assertFalse(report['acceptance_claim'])
            self.assertEqual(calls, {i: 3 for i in range(49)})
            self.assertEqual(report['source_roster']['48'], 'a')
            for identity in ('a', 'b'):
                leaf = report['files'][identity]
                snapshot = directory/'out'/leaf['canonical_input']['path']
                original = directory/fit['files']['current-'+identity]['path']
                self.assertEqual(snapshot.read_bytes(), original.read_bytes())
                self.assertNotEqual(snapshot.stat().st_ino, original.stat().st_ino)
                with np.load(directory/'out'/leaf['evidence']['path'], allow_pickle=False) as data:
                    self.assertTrue(data['proposal'].all())
                    self.assertFalse(data['existing_supported'].any())
                    self.assertIn('horizontal_joint_count', data.files)
                    self.assertIn('component_id', data.files)

    def test_grain_case_still_archives_source_roster_and_empty_proposals(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            case, _, calls, _, path, meta, base_path, fit = archive_fixture(directory, condition='grain')
            with patch.object(collection, '_source_case', return_value=case), patch.object(
                    collection, 'case_contract', return_value=(False, None)):
                _, item = collection.collect_case((meta['key'], path, meta, base_path, fit, directory/'out'))
            self.assertEqual(calls, {i: 3 for i in range(49)})
            self.assertTrue(all(row['proposal_pixels'] == 0 for row in item['summaries'].values()))
            collection.verify_case_outputs(item)

    def test_changed_output_or_escaping_path_cannot_complete_output_verification(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            case, _, _, kwargs, path, meta, base_path, fit = archive_fixture(directory)
            with patch.object(collection, '_source_case', return_value=case), patch.object(
                    collection, 'case_contract', return_value=(True, kwargs['clean_provenance'])):
                _, item = collection.collect_case((meta['key'], path, meta, base_path, fit, directory/'out'))
            evidence = directory/'out/evidence-a.npz'
            evidence.write_bytes(evidence.read_bytes()+b'tampered')
            with self.assertRaisesRegex(ValueError, 'bound file changed'):
                collection.verify_case_outputs(item)
            report_path = Path(item['report_path'])
            report = json.loads(report_path.read_text())
            report['files']['a']['evidence']['path'] = '../outside.npz'
            report_path.write_text(json.dumps(report))
            item['report_sha256'] = sha(report_path)
            with self.assertRaisesRegex(ValueError, 'escapes'):
                collection.verify_case_outputs(item)

    def test_deleted_substituted_artifacts_or_changed_roster_cannot_verify(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            case, _, _, kwargs, path, meta, base_path, fit = archive_fixture(directory)
            with patch.object(collection, '_source_case', return_value=case), patch.object(
                    collection, 'case_contract', return_value=(True, kwargs['clean_provenance'])):
                _, item = collection.collect_case((meta['key'], path, meta, base_path, fit, directory/'out'))
            report_path = Path(item['report_path'])
            original = report_path.read_text()
            expected = json.loads(original)
            mutations = (
                lambda report: report['files'].pop('a'),
                lambda report: report['files']['a'].pop('evidence'),
                lambda report: report['files']['a'].__setitem__('evidence', report['files']['b']['evidence']),
                lambda report: report.__setitem__('key', 'desk-clean'),
                lambda report: report['source_roster'].__setitem__('0', 'b'),
            )
            for mutate in mutations:
                changed = json.loads(original)
                mutate(changed)
                report_path.write_text(json.dumps(changed))
                refreshed = dict(item, report_sha256=sha(report_path))
                with self.assertRaises(ValueError):
                    collection.verify_case_outputs(refreshed, expected)

    def test_design_freezes_full_pack_protocol_and_producers_without_source_generation(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            _, _, _, _, path, meta, base_path, fit = archive_fixture(directory)
            keys = {scene+'-'+condition for scene in (
                'entry', 'platform', 'desk', 'coast', 'forest-scout', 'courtyard-lift')
                for condition in ('clean', 'grain')}
            cases = {key: (path, meta, base_path, fit) for key in keys}
            # The actual V21 completion marker has no corpus field; its bound
            # suite design supplies that value.
            marker = dict(producers={})
            input_design = dict(corpus_sha256='1'*64)
            out = directory/'design'
            with patch.object(collection, '_source_case', side_effect=AssertionError('source generated before freeze')):
                design, digest = collection.freeze_design(directory, out, marker, input_design, cases,
                    {str(base_path): sha(base_path)})
            self.assertEqual(digest, sha(out/'suite-design.json'))
            self.assertEqual(set(design['cases']), keys)
            self.assertEqual(design['corpus_sha256'], input_design['corpus_sha256'])
            self.assertEqual(design['protocol']['sha256'], sha(collection.ROOT/collection.PROTOCOL))
            self.assertTrue(collection.NEW_PRODUCERS.issubset(design['producers']))
            self.assertFalse(design['renderer_invoked'])
            self.assertTrue(design['all_twelve_inputs_fixed_before_collection'])
            for name, expected in design['producers'].items():
                self.assertEqual(sha(out/'producers'/name), expected)
            with self.assertRaises(FileExistsError):
                collection.freeze_design(directory, out, marker, input_design, cases, {})

    def test_changed_input_producer_rejected_before_collection_freeze(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            _, _, _, _, path, meta, base_path, fit = archive_fixture(directory)
            keys = {scene+'-'+condition for scene in (
                'entry', 'platform', 'desk', 'coast', 'forest-scout', 'courtyard-lift')
                for condition in ('clean', 'grain')}
            cases = {key: (path, meta, base_path, fit) for key in keys}
            marker = dict(producers={collection.PROTOCOL: '0'*64})
            with self.assertRaisesRegex(ValueError, 'input producer changed'):
                collection.freeze_design(directory, directory/'out', marker,
                                         dict(corpus_sha256='1'*64), cases, {})

    def test_parallelism_and_cli_have_no_native_renderer_option(self):
        for workers in (0, 3, True):
            with self.assertRaisesRegex(ValueError, 'one or two'):
                collection.run(argparse.Namespace(workers=workers))
        with tempfile.TemporaryDirectory() as temp:
            result = subprocess.run([sys.executable, str(Path(collection.__file__).resolve()), '--help'],
                                    cwd=temp, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--workers', result.stdout)
        self.assertNotIn('--video', result.stdout)


if __name__ == '__main__':
    unittest.main()
