"""Independent cache/import controls; no fixture rendering or native fitting."""
from concurrent.futures import ThreadPoolExecutor
import copy
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from probes import run_regression as runner


class RegressionCacheAuditTests(unittest.TestCase):
    def spec(self):
        return next(row for row in runner.specs((64,96)) if row['key']=='platform-clean')

    def sources(self):
        return {str(index): 'original-source-'+str(index) for index in range(49)}

    def candidate_files(self, directory):
        files={}
        for identity,value in (('a',17.),('b',29.)):
            files['drawing-'+identity]=runner.put_arrays(directory,'drawing-'+identity,dict(
                premultiplied=np.full((32,32,3),value,np.float32),
                alpha=np.ones((32,32),np.float32),supported=np.ones((32,32),bool),
                observation_count=np.full((32,32),24,np.uint16),
                information_ratio=np.ones((32,32),np.float32)))
            files['diagnostics-'+identity]=runner.put_arrays(directory,'diagnostics-'+identity,
                dict(state=np.ones((32,32),np.int8)))
        runner.atomic_json(directory/'calibration.json',dict(status='control'))
        files['calibration']=dict(path='calibration.json',sha256=runner.sha(directory/'calibration.json'))
        return dict(files=files,outside_known={'a':True,'b':True},imported_files={},
            origin='temporary-source-only-control',pipeline_recomputed=False)

    def legacy_archive(self, root, *, old_updates=None, marker_updates=None):
        spec=self.spec(); directory=root/'cases'/spec['key']; directory.mkdir(parents=True)
        candidate=self.candidate_files(directory)
        pipeline=directory/'pipeline'; pipeline.mkdir()
        runner.put_file(directory/'calibration.json',pipeline,'calibration.json')
        files={}
        for identity in ('a','b'):
            files['current-'+identity]=candidate['files']['drawing-'+identity]
            files['current-diagnostics-'+identity]=candidate['files']['diagnostics-'+identity]
        old=dict(spec,status='frozen_before_any_target_scoring',source_hashes=self.sources(),
            local_shape=[32,32],screen_shape=[64,96],files=files,
            outside_known={'a':True,'b':True},imported_files={
                str((pipeline/'calibration.json').resolve()):runner.sha(pipeline/'calibration.json')})
        old.update(old_updates or {})
        path=directory/'fit-frozen.json'; runner.atomic_json(path,old)
        design=root/'suite-design.json'
        runner.atomic_json(design,dict(pipeline_settings=runner.PIPELINE_SETTINGS,null_settings=runner.NULL_SETTINGS))
        marker=dict(status='complete',producers={},all_candidates_fixed_before_any_oracle_scoring=True,
            cases={spec['key']:dict(fit_path=str(path.relative_to(root)),fit_sha256=runner.sha(path))},
            suite_design_path='suite-design.json',suite_design_sha256=runner.sha(design))
        marker.update(marker_updates or {})
        runner.atomic_json(root/'all-fits-frozen.json',marker)
        return old

    def test_exclusive_baseline_publication_never_overwrites_existing_bytes(self):
        with tempfile.TemporaryDirectory() as name:
            path=Path(name)/'baseline.json'
            runner.atomic_json(path,{'baseline':'first'},exclusive=True)
            original=path.read_bytes()
            with self.assertRaises(FileExistsError):
                runner.atomic_json(path,{'baseline':'second'},exclusive=True)
            self.assertEqual(path.read_bytes(),original)
            self.assertEqual(list(path.parent.iterdir()),[path])

    def test_two_first_publishers_have_exactly_one_winner(self):
        with tempfile.TemporaryDirectory() as name:
            path=Path(name)/'baseline.json'; barrier=threading.Barrier(2)
            def publish(number):
                barrier.wait(timeout=3)
                try:
                    runner.atomic_json(path,{'baseline':number},exclusive=True)
                    return number
                except FileExistsError:
                    return None
            with ThreadPoolExecutor(2) as pool:
                futures=[pool.submit(publish,index) for index in (1,2)]
                result=[future.result(timeout=3) for future in futures]
            winners=[number for number in result if number is not None]
            self.assertEqual(len(winners),1)
            self.assertEqual(runner.read(path),{'baseline':winners[0]})
            self.assertEqual(list(path.parent.iterdir()),[path])

    def test_same_scene_exact_input_import_preserves_all_archived_bytes(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name); old=self.legacy_archive(root/'legacy')
            out=root/'import'; out.mkdir()
            result=runner.import_v15(self.spec(),self.sources(),{},out,root/'legacy',
                local_shape=(32,32),screen_shape=(64,96))
            self.assertEqual(result['origin'],'verified_same_scene_v15_cache')
            for identity in ('a','b'):
                for new,previous in (('drawing-','current-'),('diagnostics-','current-diagnostics-')):
                    self.assertEqual(result['files'][new+identity]['sha256'],old['files'][previous+identity]['sha256'])
            runner.check_files(result['imported_files'])

    def test_legacy_scene_condition_canvas_and_unfinished_status_rejected(self):
        variants=({'scene_id':'desk'},{'condition':'grain'},{'local_shape':[33,32]},
            {'screen_shape':[65,96]},{'status':'still_fitting'})
        for change in variants:
            with self.subTest(change=change),tempfile.TemporaryDirectory() as name:
                root=Path(name); self.legacy_archive(root/'legacy',old_updates=change)
                out=root/'import'; out.mkdir()
                with self.assertRaises(ValueError):
                    runner.import_v15(self.spec(),self.sources(),{},out,root/'legacy',
                        local_shape=(32,32),screen_shape=(64,96))
                self.assertEqual(list(out.iterdir()),[])
        with tempfile.TemporaryDirectory() as name:
            root=Path(name); self.legacy_archive(root/'legacy',marker_updates={'status':'incomplete'})
            out=root/'import'; out.mkdir()
            with self.assertRaises(ValueError):
                runner.import_v15(self.spec(),self.sources(),{},out,root/'legacy',
                    local_shape=(32,32),screen_shape=(64,96))

    def test_legacy_different_source_hash_or_upstream_policy_never_imports(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name); self.legacy_archive(root/'legacy'); out=root/'import'; out.mkdir()
            changed=self.sources(); changed['29']='different-original'
            self.assertIsNone(runner.import_v15(self.spec(),changed,{},out,root/'legacy',
                local_shape=(32,32),screen_shape=(64,96)))
            self.assertIsNone(runner.import_v15(self.spec(),self.sources(),{'new.py':'new'},out,root/'legacy',
                local_shape=(32,32),screen_shape=(64,96)))
            self.assertEqual(list(out.iterdir()),[])

    def test_incomplete_cache_is_preserved_and_shared_fit_lock_prevents_duplicate_work(self):
        with tempfile.TemporaryDirectory() as name:
            cache=Path(name); spec=self.spec(); sources=self.sources()
            case=SimpleNamespace(local_shape=(32,32),screen_shape=(64,96))
            stream=SimpleNamespace(expected={int(k):v for k,v in sources.items()})
            key=runner.upstream_identity(sources,case.local_shape,case.screen_shape,{},scene_id=spec['scene_id'])
            abandoned=cache/key; abandoned.mkdir(); (abandoned/'interrupted.txt').write_bytes(b'preserve this')
            entered=[]
            def imported(spec,sources,upstream,directory,legacy,**kwargs):
                entered.append(str(directory)); time.sleep(.03)
                return self.candidate_files(directory)
            with patch.object(runner,'import_v15',side_effect=imported),patch.object(runner,'fit_scene') as fit:
                with ThreadPoolExecutor(2) as pool:
                    jobs=[pool.submit(runner.ensure_fit,spec,case,stream,cache,{},None,lambda row:None) for _ in range(2)]
                    markers=[job.result(timeout=5) for job in jobs]
                fit.assert_not_called()
            self.assertEqual(len(entered),1)
            self.assertEqual(markers[0],markers[1])
            kept=list(cache.glob('*/interrupted.txt'))
            self.assertEqual(len(kept),1)
            self.assertNotEqual(kept[0].parent,abandoned)
            self.assertEqual(kept[0].read_bytes(),b'preserve this')
            runner.checked_cache(markers[0],key)

    def test_conflicting_import_binding_cannot_override_primary_file_hash(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name); record=self.candidate_files(root)
            drawing=root/record['files']['drawing-a']['path']
            drawing.write_bytes(b'changed but imported binding was replaced too')
            record['imported_files'][str(drawing.resolve())]=runner.sha(drawing)
            marker=root/'fit-frozen.json'
            runner.atomic_json(marker,dict(record,status='complete',fingerprint='fixed'))
            with self.assertRaises(ValueError): runner.checked_cache(marker,'fixed')

    def test_cache_hit_must_reject_wrong_scene_or_geometry_metadata(self):
        for field,value in (('scene_id','desk'),('condition','grain'),('local_shape',[31,32]),('screen_shape',[65,96])):
            with self.subTest(field=field),tempfile.TemporaryDirectory() as name:
                root=Path(name); spec=self.spec(); sources=self.sources()
                case=SimpleNamespace(local_shape=(32,32),screen_shape=(64,96))
                stream=SimpleNamespace(expected={int(k):v for k,v in sources.items()})
                key=runner.upstream_identity(sources,case.local_shape,case.screen_shape,{},scene_id=spec['scene_id'])
                directory=root/key; directory.mkdir()
                record=self.candidate_files(directory)
                record.update(status='complete',fingerprint=key,source_hashes=sources,
                    scene_id=spec['scene_id'],condition=spec['condition'],local_shape=[32,32],screen_shape=[64,96])
                record[field]=copy.deepcopy(value)
                runner.atomic_json(directory/'fit-frozen.json',record)
                with patch.object(runner,'fit_scene') as fit:
                    with self.assertRaises(ValueError):
                        runner.ensure_fit(spec,case,stream,root,{},None,lambda row:None)
                    fit.assert_not_called()


if __name__=='__main__':
    unittest.main()
