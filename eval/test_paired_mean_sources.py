from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings
import zipfile

import numpy as np

from cadence.inverse_drawing import _readonly
from eval.test_accepted_context_stream import prepare_control, resources
from probes import paired_mean_sources as source
from probes.regression_profile_stage import sha
from probes.run_regression import atomic_json


class PairedMeanSourcesTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = resources(self.root, clean=False)
        self.prepared = prepare_control(self.data)

    def save(self):
        tables = source.collect_tables(self.prepared)
        return source.save_tables(self.prepared, tables, self.root/'means'), tables

    def test_one_complete_original_pass_and_roundtrip_every_source_bit(self):
        before = dict(self.data.sources.calls)
        item, tables = self.save()
        self.assertTrue(all(self.data.sources.calls[i] == before[i]+1 for i in range(49)))
        self.assertFalse(item['report']['query_target_access'])
        restored, bindings = source.load_tables(self.prepared, item)
        self.assertEqual(len(bindings), len(self.prepared.input_bindings)+3)
        for art in ('a', 'b'):
            for name in (*source.ARRAYS, 'censored'):
                self.assertEqual(getattr(tables[art], name).tobytes(), getattr(restored[art], name).tobytes())
                self.assertFalse(getattr(restored[art], name).flags.writeable)
            for row, sid in enumerate(restored[art].source_ids):
                self.assertEqual(restored[art].image[row].tobytes(),
                    self.data.sources.observations[sid].image.tobytes())

    def test_changed_original_refused_before_saving(self):
        self.data.sources.changed = 48
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            source.collect_tables(self.prepared)
        self.assertFalse((self.root/'means').exists())

    def test_nonoriginal_facade_and_missing_roster_refused(self):
        with self.assertRaises(ValueError):
            source.collect_tables(None)
        bad = replace(self.prepared, identities=self.prepared.identities[:-1])
        with self.assertRaises((ValueError, IndexError)):
            source.collect_tables(bad)

    def test_changed_input_and_archive_refuse(self):
        item, _ = self.save()
        with open(item['report']['tables']['a']['path'], 'ab') as stream:
            stream.write(b'changed')
        with self.assertRaises(ValueError):
            source.load_tables(self.prepared, item)

    def test_rebound_member_and_artwork_reassociation_refuse(self):
        item, _ = self.save()
        for field, value in (('drawing_id', 'b'), ('local_shape', [1, 4]),
                ('source_ids', list(range(24))), ('logical_bytes', 0)):
            from copy import deepcopy
            changed = deepcopy(item)
            changed['report']['tables']['a'][field] = value
            atomic_json(Path(item['path']), changed['report'])
            changed['sha256'] = sha(item['path'])
            with self.subTest(field=field), self.assertRaises(ValueError):
                source.load_tables(self.prepared, changed)

    def test_changed_archive_schema_refuses_even_with_rebound_container(self):
        item, tables = self.save()
        entry = item['report']['tables']['a']
        np.savez_compressed(entry['path'], **{name: getattr(tables['a'], name) for name in source.ARRAYS},
            forbidden=np.ones(1))
        entry['sha256'] = sha(entry['path'])
        item['report']['output_bindings'][entry['path']] = entry['sha256']
        atomic_json(Path(item['path']), item['report'])
        item['sha256'] = sha(item['path'])
        with self.assertRaisesRegex(ValueError, 'five-member'):
            source.load_tables(self.prepared, item)

    def test_fresh_directory_and_final_binding_checks_are_mandatory(self):
        item, tables = self.save()
        with self.assertRaises(ValueError):
            source.save_tables(self.prepared, tables, Path(item['path']).parent)
        original = source.verify_files
        calls = []
        def verify(bindings):
            calls.append(bindings)
            if len(calls) == 3:
                raise ValueError('late source archive mutation')
            return original(bindings)
        with patch.object(source, 'verify_files', verify), self.assertRaisesRegex(ValueError, 'late source archive'):
            source.load_tables(self.prepared, item)

    def test_duplicate_archive_member_refuses_even_if_payload_and_hashes_agree(self):
        item, _ = self.save()
        entry = item['report']['tables']['a']
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            with zipfile.ZipFile(entry['path'], 'a') as archive:
                archive.writestr('image.npy', archive.read('image.npy'))
        entry['sha256'] = sha(entry['path'])
        item['report']['output_bindings'][entry['path']] = entry['sha256']
        atomic_json(Path(item['path']), item['report'])
        item['sha256'] = sha(item['path'])
        with self.assertRaisesRegex(ValueError, 'five-member'):
            source.load_tables(self.prepared, item)


if __name__ == '__main__':
    unittest.main()
