import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from probes.probe_v8_current_fit_residual import _file_hash, load_imported_fit


def full_archive(directory):
    directory.mkdir()
    drawings, saved = {}, {}
    for identity in ('a', 'b'):
        path = directory/f'drawing-{identity}.npz'
        np.savez_compressed(path, premultiplied=np.full((2, 3, 3), 35, np.float32),
            alpha=np.full((2, 3), .5, np.float32), supported=np.ones((2, 3), bool),
            observation_count=np.ones((2, 3), np.uint16), information_ratio=np.ones((2, 3), np.float32))
        saved[identity] = dict(path=path.name, sha256=_file_hash(path))
        drawings[identity] = dict(drawing_id=identity, shape=[2, 3], solver=dict(converged=True))
    sources = {i: f'hash-{i}' for i in range(49)}
    frozen = dict(fit_source_ids=list(range(49)), heldout_source_ids=[], source_sha256=sources,
                  fitted_files=saved, drawings=drawings)
    (directory/'fit-frozen.json').write_text(json.dumps(frozen))
    report = dict(status='complete', fixture='entry', fit_file='fit-frozen.json',
        fit_file_sha256=_file_hash(directory/'fit-frozen.json'), local_shape=[2, 3], native_shape=[20, 30], noise_sigma=1.7,
        source_manifest=[dict(source_id=i, sha256=value) for i, value in sources.items()])
    (directory/'report.json').write_text(json.dumps(report))
    return report, frozen


class CurrentFitResidualTests(unittest.TestCase):
    def test_full_input_loader_preserves_arrays_and_report(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'full'
            report, frozen = full_archive(path)
            drawings, metadata, binding = load_imported_fit(path)
            self.assertEqual(binding['label'], 'ALL49 GLS')
            self.assertEqual(binding['fitting_source_ids'], list(range(49)))
            self.assertEqual(metadata, report)
            for identity, drawing in drawings.items():
                self.assertEqual(drawing.report, frozen['drawings'][identity])
                with np.load(path/f'drawing-{identity}.npz') as archive:
                    self.assertEqual(drawing.premultiplied.tobytes(), archive['premultiplied'].tobytes())
                    self.assertEqual(drawing.alpha.tobytes(), archive['alpha'].tobytes())

    def test_tampered_fit_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'full'
            full_archive(path)
            (path/'drawing-a.npz').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'hash differs'):
                load_imported_fit(path)

    def test_cross_art_loader_binds_budget_and_source_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            reference = base/'reference'
            metadata, original = full_archive(reference)
            parent, selected = base/'alias', base/'alias'/'budget-1'
            selected.mkdir(parents=True)
            files = {}
            for identity in ('a', 'b'):
                path = selected/f'drawing-{identity}.npz'
                path.write_bytes((reference/path.name).read_bytes())
                files[identity] = dict(path=path.name, sha256=_file_hash(path))
            prior = dict(config=dict(noise_energy_factor=1.), canonical_shape=[2, 3],
                         identities=['a', 'b'], joint_solver_converged=True)
            frozen = dict(fit_source_ids=list(range(49)), heldout_source_ids=[],
                source_sha256=original['source_sha256'], treatments={'budget-1': dict(files=files, report=prior)})
            (parent/'fits-frozen.json').write_text(json.dumps(frozen))
            (parent/'report.json').write_text(json.dumps(dict(status='complete', fit_file='fits-frozen.json',
                                                             fit_sha256=_file_hash(parent/'fits-frozen.json'))))
            report = dict(status='complete', fixture='entry', budget=1., source_manifest=metadata['source_manifest'])
            (selected/'report.json').write_text(json.dumps(report))
            drawings, _, binding = load_imported_fit(selected, fit_format='cross-art', source_reference=reference)
            self.assertEqual(binding['label'], 'CROSS-ART ALIAS budget1')
            self.assertFalse(binding['per_id_solver_reports_imported'])
            self.assertEqual(drawings['a'].report['global_observability']['status'], 'not_imported_per_id_report')
            report['budget'] = .25
            (selected/'report.json').write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'label disagrees'):
                load_imported_fit(selected, fit_format='cross-art', source_reference=reference)

    def test_rejects_partial_or_old_training_partition(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'full'
            report, frozen = full_archive(path)
            frozen['fit_source_ids'] = [i for i in range(49) if i % 4 != 1]
            frozen['heldout_source_ids'] = list(range(1, 49, 4))
            (path/'fit-frozen.json').write_text(json.dumps(frozen))
            report['fit_file_sha256'] = _file_hash(path/'fit-frozen.json')
            (path/'report.json').write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'all49 fitter inputs'):
                load_imported_fit(path)


if __name__ == '__main__':
    unittest.main()
