import argparse
from collections import Counter
from concurrent.futures import Future
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from probes import collect_clean_opaque_components as collection
from probes.regression_profile_stage import sha
from probes.v15_scene_pipeline import observation_hash


SCENES = ('entry', 'platform', 'desk', 'coast', 'forest-scout', 'courtyard-lift')
PROVENANCE = 'independently declared synthetic clean original'


def fixture(count=6, *, clean=True):
    shape, screen_shape = (2, 3), (4, 5)
    originals, roster, calls = [], {}, Counter()
    canonical = {}
    for identity, color in (('a', 64), ('b', 96)):
        supported = np.zeros(shape, bool); supported[0, 0] = True
        alpha = np.zeros(shape, np.float32); alpha[0, 0] = 1
        p = np.zeros((*shape, 3), np.float32); p[0, 0] = color
        canonical[identity] = dict(premultiplied=p, alpha=alpha, supported=supported,
            observation_count=np.zeros(shape, np.int64), information_ratio=np.zeros(shape, np.float32))
    for index in range(count):
        identity = 'a' if index % 2 == 0 else 'b'
        background = np.full((*screen_shape, 3), 128+index, np.float32)
        image = background.copy()
        image[1:3, 1:4] = (64 if identity == 'a' else 96)+(0 if clean else .01*index)
        matrix = np.eye(3); matrix[:2, 2] = [1, 1]
        originals.append(SimpleNamespace(source_id=index, drawing_id=identity, time=index/24,
            image=image, background=background, unoccluded=np.ones(screen_shape, bool),
            local_to_screen=matrix, known_opaque=None, known_transparent=None))
        roster[index] = identity
    hashes = {str(value.source_id): observation_hash(value) for value in originals}
    def source(index):
        calls[index] += 1
        return originals[index]
    case = SimpleNamespace(source_ids=tuple(range(count)), drawing_ids=('a', 'b'),
        local_shape=shape, screen_shape=screen_shape, source_observation=source,
        drawing_id_at_source=roster.__getitem__)
    kwargs = dict(expected_hashes=hashes, expected_roster=roster, canonical=canonical,
        clean_confirmed=clean, clean_provenance=PROVENANCE if clean else None)
    return case, originals, calls, kwargs


def archive_fixture(directory, *, key='platform-clean'):
    directory.mkdir(parents=True, exist_ok=True)
    scene, condition = key.rsplit('-', 1)
    clean = condition == 'clean'
    case, originals, calls, kwargs = fixture(49, clean=clean)
    files = {}
    for identity, arrays in kwargs['canonical'].items():
        path = directory/('current-'+identity+'.npz')
        np.savez_compressed(path, **arrays)
        files['current-'+identity] = dict(path=path.name, sha256=sha(path))
    fit = dict(condition=condition, source_hashes=kwargs['expected_hashes'],
        fixture_kwargs=dict(scene_id=scene, condition=condition), files=files,
        local_shape=list(case.local_shape), screen_shape=list(case.screen_shape),
        outside_known={'a': False, 'b': False})
    base_path = directory/'base-fit.json'; base_path.write_text(json.dumps(fit))
    bucket = dict(key=key, source_hashes=fit['source_hashes'], fixture_kwargs=fit['fixture_kwargs'],
        base_fit_sha256=sha(base_path), independent_clean_confirmed=clean,
        reports={identity: dict(drawing_id=identity, shape=list(case.local_shape),
            source_ids=[i for i, art in kwargs['expected_roster'].items() if art == identity],
            source_fingerprints=[kwargs['expected_hashes'][str(i)]
                for i, art in kwargs['expected_roster'].items() if art == identity],
            zero_noise_confirmed=clean, zero_noise_provenance=kwargs['clean_provenance'])
            for identity in ('a', 'b')})
    bucket_path = directory/'bucket-fit.json'; bucket_path.write_text(json.dumps(bucket))
    meta = dict(key=key, source_hashes=fit['source_hashes'], fixture_kwargs=fit['fixture_kwargs'],
        source_roster={str(i): art for i, art in kwargs['expected_roster'].items()},
        accepted_fit_path=str(bucket_path), accepted_fit_sha256=sha(bucket_path),
        base_fit_path=str(base_path), base_fit_sha256=sha(base_path), clean_confirmed=clean)
    path = directory/'prior-fit.json'; path.write_text(json.dumps(meta))
    return case, originals, calls, kwargs, (path, meta, bucket_path, bucket, base_path, fit)


def contract(path, fit):
    clean = fit['condition'] == 'clean'
    return clean, PROVENANCE if clean else None


class ImmediatePool:
    def __init__(self, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def submit(self, function, task):
        result = Future()
        try:
            result.set_result(function(task))
        except Exception as error:
            result.set_exception(error)
        return result


class CleanOpaqueCollectionTests(unittest.TestCase):
    def test_complete_wrapped_sources_replay_three_passes_with_separate_art_colors(self):
        case, _, calls, kwargs = fixture()
        before = {art: {name: value.tobytes() for name, value in row.items()}
            for art, row in kwargs['canonical'].items()}
        result = collection.collect_sources(case, **kwargs)
        self.assertEqual(calls, {i: 3 for i in range(6)})
        for identity, color in (('a', 64), ('b', 96)):
            self.assertEqual(result[identity].report['proposal_pixels'], 5)
            self.assertTrue((result[identity].source_rgb[result[identity].proposal] == color).all())
            self.assertEqual(before[identity], {name: value.tobytes()
                for name, value in kwargs['canonical'][identity].items()})

    def test_grain_replays_complete_roster_without_rgb_evidence_or_proposals(self):
        case, _, calls, kwargs = fixture(clean=False)
        result = collection.collect_sources(case, **kwargs)
        self.assertEqual(calls, {i: 3 for i in range(6)})
        for value in result.values():
            self.assertFalse(value.proposal.any())
            self.assertFalse(value.source_rgb.any())
            self.assertFalse(value.to_arrays()['first_image'].any())

    def test_missing_roster_wrong_owner_hash_and_query_facade_are_rejected(self):
        case, _, calls, kwargs = fixture()
        case.source_ids = case.source_ids[:-1]
        with self.assertRaises(ValueError):
            collection.collect_sources(case, **kwargs)
        self.assertFalse(calls)
        case.source_ids = tuple(range(6))
        case.truth = object()
        with self.assertRaises(ValueError):
            collection.collect_sources(case, **kwargs)
        del case.truth
        wrong = dict(kwargs, expected_roster=dict(kwargs['expected_roster']))
        wrong['expected_roster'][0] = 'b'
        with self.assertRaises(ValueError):
            collection.collect_sources(case, **wrong)
        kwargs['expected_hashes']['0'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'bound archive'):
            collection.collect_sources(case, **kwargs)

    def test_changed_original_after_first_pass_is_not_accepted(self):
        case, originals, calls, kwargs = fixture()
        def changed(index):
            calls[index] += 1
            value = originals[index]
            return value if calls[index] == 1 else SimpleNamespace(**dict(vars(value), image=value.image+1))
        case.source_observation = changed
        with self.assertRaisesRegex(ValueError, 'changed after input freeze'):
            collection.collect_sources(case, **kwargs)

    def test_case_archive_preserves_canonical_and_every_source_evidence_array(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(collection, 'case_contract', side_effect=contract):
            directory = Path(temp)
            case, _, calls, _, row = archive_fixture(directory)
            expected = collection.case_design('platform-clean', row)
            with patch.object(collection, '_source_case', return_value=case):
                key, item = collection.collect_case(('platform-clean', row, expected, directory/'out'))
            self.assertEqual(key, 'platform-clean')
            self.assertEqual(calls, {i: 3 for i in range(49)})
            self.assertEqual(len(collection.verify_case_outputs(item, expected)), 7)
            report = json.loads(Path(item['report_path']).read_text())
            self.assertFalse(report['acceptance_claim'])
            self.assertFalse(report['opacity_or_material_certified'])
            for identity in ('a', 'b'):
                copied = directory/'out'/report['files'][identity]['canonical_input']['path']
                original = Path(expected['canonical_inputs'][identity]['path'])
                self.assertEqual(copied.read_bytes(), original.read_bytes())
                self.assertNotEqual(copied.stat().st_ino, original.stat().st_ino)
                with np.load(directory/'out'/report['files'][identity]['evidence']['path']) as archive:
                    self.assertEqual(set(archive.files), collection.EVIDENCE_FIELDS)
                    self.assertEqual(int(archive['proposal'].sum()), 5)
                    self.assertFalse((archive['proposal'] & archive['existing_supported']).any())

    def test_grain_case_still_writes_complete_original_and_art_contracts(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(collection, 'case_contract', side_effect=contract):
            directory = Path(temp)
            case, _, calls, _, row = archive_fixture(directory, key='coast-grain')
            expected = collection.case_design('coast-grain', row)
            with patch.object(collection, '_source_case', return_value=case):
                _, item = collection.collect_case(('coast-grain', row, expected, directory/'out'))
            self.assertEqual(calls, {i: 3 for i in range(49)})
            self.assertTrue(all(v['proposal_pixels'] == 0 for v in item['summaries'].values()))
            collection.verify_case_outputs(item, expected)

    def test_source_metadata_or_canonical_change_fails_before_source_factory(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(collection, 'case_contract', side_effect=contract):
            directory = Path(temp)
            *_, row = archive_fixture(directory)
            expected = collection.case_design('platform-clean', row)
            Path(expected['canonical_inputs']['a']['path']).write_bytes(b'changed')
            with patch.object(collection, '_source_case', side_effect=AssertionError('source constructed')):
                with self.assertRaises(ValueError):
                    collection.collect_case(('platform-clean', row, expected, directory/'out'))

    def test_late_original_metadata_mutation_fails_after_source_replay(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(collection, 'case_contract', side_effect=contract):
            directory = Path(temp)
            case, originals, calls, _, row = archive_fixture(directory)
            expected = collection.case_design('platform-clean', row)
            def source(index):
                calls[index] += 1
                if index == 48 and calls[index] == 3:
                    row[0].write_text('{}')
                return originals[index]
            case.source_observation = source
            with patch.object(collection, '_source_case', return_value=case), self.assertRaises(ValueError):
                collection.collect_case(('platform-clean', row, expected, directory/'out'))
            self.assertFalse((directory/'out/report.json').exists())

    def test_missing_substituted_escaping_and_changed_output_bindings_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(collection, 'case_contract', side_effect=contract):
            directory = Path(temp)
            case, _, _, _, row = archive_fixture(directory)
            expected = collection.case_design('platform-clean', row)
            with patch.object(collection, '_source_case', return_value=case):
                _, item = collection.collect_case(('platform-clean', row, expected, directory/'out'))
            path = Path(item['report_path']); original = path.read_text()
            changes = [lambda r: r['files'].pop('a'),
                lambda r: r['files']['a'].pop('evidence'),
                lambda r: r['files']['a'].__setitem__('evidence', r['files']['b']['evidence']),
                lambda r: r['files']['a']['evidence'].__setitem__('path', '../escape.npz'),
                lambda r: r['source_roster'].__setitem__('0', 'b'),
                lambda r: r.__setitem__('clean_confirmed', False),
                lambda r: r.__setitem__('opacity_or_material_certified', True)]
            for change in changes:
                report = json.loads(original); change(report); path.write_text(json.dumps(report))
                refreshed = dict(item, report_sha256=sha(path))
                with self.assertRaises((ValueError, KeyError)):
                    collection.verify_case_outputs(refreshed, expected)
            path.write_text(original)
            evidence = directory/'out/evidence-a.npz'
            evidence.write_bytes(evidence.read_bytes()+b'changed')
            with self.assertRaises(ValueError):
                collection.verify_case_outputs(item, expected)

    def test_helper_report_identity_cannot_be_substituted_with_refreshed_local_hash(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(collection, 'case_contract', side_effect=contract):
            directory = Path(temp)
            case, _, _, _, row = archive_fixture(directory)
            expected = collection.case_design('platform-clean', row)
            with patch.object(collection, '_source_case', return_value=case):
                _, item = collection.collect_case(('platform-clean', row, expected, directory/'out'))
            detail = directory/'out/evidence-a.json'
            wrong = json.loads(detail.read_text()); wrong['source_ids'] = wrong['source_ids'][:-1]
            detail.write_text(json.dumps(wrong))
            path = Path(item['report_path']); report = json.loads(path.read_text())
            report['files']['a']['report']['sha256'] = sha(detail)
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'helper evidence report'):
                collection.verify_case_outputs(dict(item, report_sha256=sha(path)), expected)

    def test_all12_freeze_precedes_every_source_factory_and_complete_output_closure(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(collection, 'case_contract', side_effect=contract):
            directory = Path(temp); output = directory/'out'
            entries = {scene+'-'+condition: archive_fixture(directory/(scene+'-'+condition),
                key=scene+'-'+condition) for scene in SCENES for condition in ('clean', 'grain')}
            cases = {key: value[-1] for key, value in entries.items()}
            bindings = {str(row[index]): sha(row[index]) for row in cases.values() for index in (0, 2, 4)}
            def factory(fit):
                self.assertTrue((output/'suite-design.json').is_file())
                design = json.loads((output/'suite-design.json').read_text())
                self.assertEqual(set(design['cases']), set(cases))
                self.assertTrue(design['all_twelve_inputs_fixed_before_collection'])
                return entries[fit['fixture_kwargs']['scene_id']+'-'+fit['condition']][0]
            with patch.object(collection, 'verify_input_suite', return_value=(
                    dict(producers={}), dict(corpus_sha256='1'*64), cases, bindings)), \
                    patch.object(collection, '_source_case', side_effect=factory), \
                    patch.object(collection, 'ProcessPoolExecutor', ImmediatePool):
                result = collection.run(argparse.Namespace(run=directory, out=output, workers=2))
            self.assertEqual(set(result), set(cases))
            top = json.loads((output/'report.json').read_text())
            self.assertEqual(top['status'], 'complete')
            self.assertEqual(len(top['output_bindings']), 84)
            self.assertFalse(top['native_renderer_invoked'])
            self.assertFalse(top['acceptance_claim'])
            for entry in entries.values():
                self.assertEqual(entry[2], {i: 3 for i in range(49)})
            collection.verify_files(top['output_bindings'])

    def test_changed_producer_prevents_freeze_and_cli_has_no_renderer_options(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(collection, 'case_contract', side_effect=contract):
            directory = Path(temp)
            cases = {scene+'-'+condition: archive_fixture(directory/(scene+'-'+condition),
                key=scene+'-'+condition)[-1] for scene in SCENES for condition in ('clean', 'grain')}
            with patch.object(collection, '_source_case', side_effect=AssertionError('premature source')), \
                    self.assertRaisesRegex(ValueError, 'source producer changed'):
                collection.freeze_design(directory, directory/'out',
                    dict(producers={collection.PROTOCOL: '0'*64}),
                    dict(corpus_sha256='1'*64), cases, {})
            help_result = subprocess.run([sys.executable, str(Path(collection.__file__).resolve()), '--help'],
                cwd=directory, text=True, capture_output=True, check=False)
            self.assertEqual(help_result.returncode, 0, help_result.stderr)
            self.assertNotIn('--video', help_result.stdout)
        for workers in (0, 3, True):
            with self.assertRaisesRegex(ValueError, 'one or two'):
                collection.run(argparse.Namespace(workers=workers))


if __name__ == '__main__':
    unittest.main()
