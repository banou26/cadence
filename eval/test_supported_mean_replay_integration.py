"""Tiny all12 default recipe/union/replay integration, not native acceptance.

The census has explicitly synthetic acceptance provenance. Only the replay's
original-source factory is injected and recorded; input authentication, all
coordinate unions and replay leaves use their default production interfaces.
These small fixtures have cancelling/empty anchor demands. Nonempty sparse
arithmetic and strict misses are exercised separately in the null leaf tests.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from eval.test_supported_mean_inputs import collect_tiny
from eval.test_supported_context_population_collection import source_spec
from probes import freeze_supported_mean_pack as recipes
from probes import replay_supported_mean_pack as runner
from probes import supported_mean_null_replay as replay
from probes import supported_mean_inputs as census_inputs


class SupportedMeanReplayIntegrationTests(unittest.TestCase):
    def test_default_all12_loader_and_unions_precede_all588_original_replays(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            census_path, census_pin, census = collect_tiny(root)
            with patch.object(recipes, 'print', create=True):
                recipe_report = recipes.run(census_path, root/'recipes',
                    expected_sha256=census_pin, rows=1)
            recipe_path = root/'recipes/report.json'
            recipe_pin = runner.sha(recipe_path)
            source_inputs = census_inputs.load_inputs(census_path, expected_sha256=census_pin)
            native_paths = {mask['path'] for spec in source_inputs['cases'].values() for mask in spec['masks']}
            output = root/'replayed'
            calls, originals, source_reads, events = {}, {}, {}, []

            def factory(spec):
                marker_path = output/'all-null-unions-frozen.json'
                self.assertTrue(marker_path.exists())
                marker = runner.union.read(marker_path)
                self.assertEqual(marker['status'], 'all12_null_unions_fixed_before_original_replay')
                self.assertEqual(set(marker['cases']), set(source_inputs['cases']))
                self.assertEqual(marker['recipe_sha256'], recipe_pin)
                runner.verify_files(marker['output_bindings'])
                facade, images, reads, expected = source_spec(spec['clean_confirmed'])
                self.assertEqual(expected['source_hashes'], spec['source_hashes'])
                self.assertEqual(expected['source_roster'], spec['source_roster'])
                key = spec['key']
                self.assertNotIn(key, calls)
                calls[key], originals[key], source_reads[key] = True, images, reads
                actual = facade.source_observation

                def source(sid):
                    self.assertTrue(marker_path.exists())
                    events.append((key, sid))
                    return actual(sid)

                facade.source_observation = source
                return facade

            original_load, decoded = np.load, []

            def no_native(path, *args, **kwargs):
                path = str(Path(path).resolve())
                self.assertNotIn(path, native_paths)
                decoded.append(path)
                return original_load(path, *args, **kwargs)

            with patch.object(np, 'load', side_effect=no_native), patch.object(runner, 'print', create=True):
                report = runner.run(recipe_path, output, expected_sha256=recipe_pin, source_factory=factory)
            self.assertTrue(decoded)
            self.assertEqual(report['status'], 'complete_supported_mean_original_null_replay')
            self.assertEqual(report['testing_injections'], dict(input_loader=False, source_factory=True))
            self.assertEqual(set(report['cases']), set(report['unions']))
            self.assertEqual(set(calls), set(source_inputs['cases']))
            self.assertEqual(events, [(key, sid) for key in sorted(calls) for sid in range(49)])
            self.assertEqual(len(events), 588)
            self.assertFalse(report['scoring_performed'])
            self.assertFalse(report['native_render_performed'])
            self.assertFalse(report['artifact_free_claim'])
            self.assertIn('eval/test_supported_mean_replay_integration.py', report['producers'])
            for name in ('groups', 'candidate_occurrences', 'frames', 'chunks'):
                self.assertEqual(report['counts'][name], recipe_report['counts'][name])
            total_samples = 0
            for key, item in sorted(report['cases'].items()):
                body = runner.union.read(item['path'])
                union = runner.union.read(report['unions'][key]['path'])
                self.assertEqual(body['counts']['sources'], 49)
                self.assertEqual(len(body['sources']), 49)
                self.assertEqual(set(source_reads[key].values()), {1})
                self.assertEqual(set(source_reads[key]), set(range(49)))
                self.assertEqual({str(row['source_id']): row['sample_count'] for row in body['sources']},
                    union['source_samples'])
                self.assertTrue(body['all49_originals_and_complete_null_masks_rechecked'])
                self.assertFalse(body['native_arrays_decoded'])
                self.assertFalse(body['query_or_target_access'])
                self.assertEqual(body['source_hashes'], source_inputs['cases'][key]['source_hashes'])
                with replay.load_provider(item) as provider:
                    for row in body['sources']:
                        sid = row['source_id']
                        with np.load(row['path'], allow_pickle=False) as archive:
                            xy = archive['xy']
                            expected_original = originals[key][sid].image[xy[:, 1], xy[:, 0]]
                            expected_background = originals[key][sid].background[xy[:, 1], xy[:, 0]]
                            self.assertEqual(archive['original'].dtype, np.float32)
                            self.assertEqual(archive['background'].dtype, np.float32)
                            np.testing.assert_array_equal(archive['original'], expected_original)
                            np.testing.assert_array_equal(archive['background'], expected_background)
                        expected = expected_original.astype(np.float64)-expected_background.astype(np.float64)
                        np.testing.assert_array_equal(provider.read(sid, xy), expected)
                        total_samples += len(xy)
                    provider.verify()
            self.assertEqual(total_samples, sum(item['counts']['samples'] for item in report['cases'].values()))
            self.assertEqual(runner.sha(census_path), census_pin)
            self.assertEqual(runner.sha(recipe_path), recipe_pin)
            runner.verify_files(source_inputs['bindings'])
            runner.verify_files(report['input_bindings'])
            runner.verify_files(report['output_bindings'])
            self.assertEqual(census['counts']['candidate_occurrences'], report['counts']['candidate_occurrences'])


if __name__ == '__main__':
    unittest.main()
