"""Independently audit frozen geometry/IID parity and native grain-label changes.

Source-only low-coarse-gradient patches are fixed before reading residuals or
labels. Their label transitions are not native truth: a low-gradient patch can
contain a legitimate flat figure, occlusion, illumination change, or redraw.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from probes.probe_native_grain import select_patches
from tools.layered import load_frames


AMBIGUOUS,UNEXPLAINED,UNOBSERVED=-1,-2,-3


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def await_report(path,shot,expected_pairs,maximum_wait):
    deadline=time.monotonic()+maximum_wait
    while True:
        try:
            raw=path.read_bytes()
            report=json.loads(raw)
            entry=report.get('native',{}).get(shot)
            if entry is not None and len(entry['pairs'])==expected_pairs:
                return raw,report,entry
        except (FileNotFoundError,json.JSONDecodeError):
            pass
        if time.monotonic()>=deadline:
            raise RuntimeError(f'completed {shot} shot not available in {path}')
        time.sleep(5)


def check_artifacts(root,shot,index,row,section='native'):
    folder=root/section/shot/f'pair-{index:03d}'
    declared={folder/name for name in row['artifacts']}
    actual={path for path in folder.iterdir() if path.suffix.lower() in ('.png','.npz')}
    if actual!=declared:
        raise ValueError(f'PNG/NPZ artifacts differ from declared inventory: {folder}')
    verified=[]
    for name,expected in row['artifacts'].items():
        path=folder/name
        actual=digest(path)
        if actual!=expected:
            raise ValueError(f'artifact SHA-256 mismatch: {path}')
        item=dict(name=name,sha256=actual)
        if path.suffix.lower()=='.png':
            decoded=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
            if decoded is None or decoded.ndim!=3 or decoded.shape[2] not in (3,4):
                raise ValueError(f'PNG cannot decode as a color image: {path}')
            if decoded.dtype not in (np.uint8,np.uint16) or min(decoded.shape[:2])<16:
                raise ValueError(f'PNG has unexpected geometry or dtype: {path}')
            item.update(decoded_shape=list(decoded.shape),decoded_dtype=str(decoded.dtype))
        elif path.suffix.lower()=='.npz':
            with np.load(path,allow_pickle=False) as data:
                item['arrays']={key:dict(shape=list(data[key].shape),dtype=str(data[key].dtype)) for key in data.files}
        verified.append(item)
    return verified


def check_producer_snapshot(root,report):
    output={}
    for name,expected in report['code_sha256'].items():
        path=root/'producer'/name
        actual=digest(path)
        if actual!=expected:
            raise ValueError(f'producer snapshot differs: {path}')
        output[name]=actual
    return output


def transitions(old,new,scope,candidate_count):
    a,b=old[scope],new[scope]
    au,bu=a>=0,b>=0
    counts=dict(pixels=len(a),old_unique=int(au.sum()),new_unique=int(bu.sum()),
        same_unique=int((au&bu&(a==b)).sum()),changed_unique=int((au&bu&(a!=b)).sum()),
        added_unique_from_nonunique=int((~au&bu).sum()),
        removed_unique_to_ambiguous=int((au&(b==AMBIGUOUS)).sum()),
        removed_unique_to_unexplained=int((au&(b==UNEXPLAINED)).sum()),
        removed_unique_to_unobserved=int((au&(b==UNOBSERVED)).sum()),
        old_ambiguous=int((a==AMBIGUOUS).sum()),new_ambiguous=int((b==AMBIGUOUS).sum()),
        old_unexplained=int((a==UNEXPLAINED).sum()),new_unexplained=int((b==UNEXPLAINED).sum()),
        old_unobserved=int((a==UNOBSERVED).sum()),new_unobserved=int((b==UNOBSERVED).sum()))
    counts['removed_unique']=int((au&~bu).sum())
    counts['old_unique_fraction']=float(au.mean()) if len(a) else None
    counts['new_unique_fraction']=float(bu.mean()) if len(b) else None
    counts['removed_fraction_of_old_unique']=counts['removed_unique']/max(1,counts['old_unique'])
    counts['new_withheld_fraction']=float((~bu).mean()) if len(b) else None
    counts['candidate_unique_counts']=[dict(candidate_index=index,old=int((a==index).sum()),
                                          new=int((b==index).sum())) for index in range(candidate_count)]
    return counts


def label_checks(labels,shape,indices,name):
    if labels.shape!=shape or labels.dtype!=np.int16:
        raise ValueError(f'{name} label geometry/dtype differs')
    if not np.isin(labels,[-3,-2,-1,*range(len(indices))]).all():
        raise ValueError(f'{name} contains an invalid label')
    for index,candidate in enumerate(indices):
        if candidate is None and (labels==index).any():
            raise ValueError(f'{name} assigns an unmeasured null candidate')


def aggregate(rows,name):
    keys=[key for key,value in rows[0][name].items() if isinstance(value,int)]
    output={key:sum(row[name][key] for row in rows) for key in keys}
    output.update(old_unique_fraction=output['old_unique']/output['pixels'],
                  new_unique_fraction=output['new_unique']/output['pixels'],
                  removed_fraction_of_old_unique=output['removed_unique']/max(1,output['old_unique']),
                  new_withheld_fraction=1-output['new_unique']/output['pixels'])
    return output


def summary_checks(labels,indices,summary,name):
    label_checks(labels,labels.shape,indices,name)
    if labels.ndim!=2 or not labels.size:
        raise ValueError(f'{name} must be a nonempty 2D label map')
    measured=[index is not None for index in indices]
    if summary['measured_candidates']!=measured:
        raise ValueError(f'{name} measured candidate flags differ')
    counts={key:int(np.count_nonzero(test)) for key,test in (
        ('unique',labels>=0),('ambiguous',labels==AMBIGUOUS),
        ('unexplained',labels==UNEXPLAINED),('unobserved',labels==UNOBSERVED))}
    for key,count in counts.items():
        if not np.isclose(summary[key+'_fraction'],count/labels.size,rtol=0,atol=1e-12):
            raise ValueError(f'{name} {key} fraction differs from archive')
    candidates=[int(np.count_nonzero(labels==index)) for index in range(len(indices))]
    if candidates!=summary['candidate_unique_pixels']:
        raise ValueError(f'{name} candidate pixel counts differ from archive')
    return dict(pixels=int(labels.size),classes=counts,candidate_unique_pixels=candidates)


def run_all(args):
    """Audit complete runs without rerunning their inference or fixture renderers."""
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('output directory must be new or empty')
    cv2.setNumThreads(4)
    own_bytes=Path(__file__).read_bytes()
    own_hash=hashlib.sha256(own_bytes).hexdigest()
    baseline_bytes=(args.baseline/'report.json').read_bytes()
    baseline=json.loads(baseline_bytes)
    if baseline['status']!='complete':
        raise ValueError('baseline report must be complete')
    baseline_snapshots=check_producer_snapshot(args.baseline,baseline)
    expected_baseline={(section,name,index) for section in ('native','synthetic')
        for name,entry in baseline[section].items() for index in range(len(entry['pairs']))}
    compared=set()
    inventory=[]
    source_checks=[]
    pair_checks=[]
    inputs={}
    producer_checks={}
    workspace_hashes={}
    for root in args.all_runs:
        raw=(root/'report.json').read_bytes()
        report=json.loads(raw)
        if report['status']!='complete':
            raise ValueError(f'producer report must be complete: {root}')
        inputs[root.name]=raw
        snapshots=check_producer_snapshot(root,report)
        for name,expected in snapshots.items():
            actual=digest(ROOT/name)
            if actual!=expected:
                raise ValueError(f'current producer code differs from snapshot: {root}: {name}')
            workspace_hashes[name]=actual
        producer_checks[root.name]=dict(snapshot_sha256=snapshots,current_code_identical=True)
        declared_run_paths=set()
        for section in ('native','synthetic'):
            for name,entry in report[section].items():
                old_entry=baseline[section].get(name)
                if old_entry is not None and len(old_entry['pairs'])!=len(entry['pairs']):
                    raise ValueError(f'baseline pair count differs: {section}/{name}')
                native_shape=None
                float_hashes=None
                if section=='native':
                    if entry['scale']!=[1.,1.]:
                        raise ValueError(f'native shot was scaled: {name}')
                    manifest=[]
                    frames,_=load_frames(Path(entry['path']),limit=len(entry['pairs'])+1,manifest=manifest)
                    if manifest!=entry['source_manifest']:
                        raise ValueError(f'current native decoded sources differ: {name}')
                    if old_entry is not None and any(entry[key]!=old_entry[key]
                            for key in ('path','scale','source_manifest')):
                        raise ValueError(f'baseline native source contract differs: {name}')
                    native_shape=frames[0].shape[:2]
                    float_hashes=[hashlib.sha256(frame.tobytes()).hexdigest() for frame in frames]
                    source_checks.append(dict(run=root.name,shot=name,source_manifest=manifest,
                        float32_bgr_sha256=float_hashes,decoded_sources=len(frames),unchanged=True))
                    del frames
                for index,row in enumerate(entry['pairs']):
                    title=f'{root.name}/{section}/{name}/pair-{index:03d}'
                    folder=root/section/name/f'pair-{index:03d}'
                    checked=check_artifacts(root,name,index,row,section)
                    declared_run_paths.update((folder/item['name']).resolve() for item in checked)
                    inventory.append(dict(pair=title,artifacts=checked))
                    indices=row['candidate_indices']
                    with np.load(folder/'evidence.npz',allow_pickle=False) as data:
                        labels=data['labels']
                        iid=data['iid_labels']
                        matrix=data['candidate_matrices']
                        if matrix.shape!=(len(indices),3,3) or not np.isfinite(matrix).all():
                            raise ValueError(f'{title} candidate matrices invalid')
                        if native_shape is not None and labels.shape!=native_shape:
                            raise ValueError(f'{title} native labels were resized')
                        if iid.shape!=labels.shape:
                            raise ValueError(f'{title} IID/current label geometry differs')
                        correlated_counts=summary_checks(labels,indices,row['evidence'],title+' correlated')
                        iid_counts=summary_checks(iid,indices,row['iid_evidence'],title+' IID')
                        for key in ('source_points','target_points'):
                            expected=np.asarray(row['discovery'][key],np.float64).reshape(-1,2)
                            if not np.array_equal(data[key],expected):
                                raise ValueError(f'{title} {key} archive/report differs')
                        for candidate,discovery_index in enumerate(indices):
                            if discovery_index is None:
                                if not np.array_equal(matrix[candidate],np.eye(3)):
                                    raise ValueError(f'{title} unmeasured null is not identity')
                            else:
                                hypothesis=row['discovery']['hypotheses'][discovery_index]
                                if not hypothesis['validated'] or not np.array_equal(matrix[candidate],hypothesis['matrix']):
                                    raise ValueError(f'{title} candidate lacks matching validated discovery')
                        if data['fine_z'].shape!=(len(indices),*labels.shape):
                            raise ValueError(f'{title} fine evidence geometry differs')
                        if not np.array_equal(data['calibrated'],row['evidence']['calibrated_candidates']):
                            raise ValueError(f'{title} calibrated flags differ')
                        for key in ('structure','source_calibration','target_calibration'):
                            if data[key].shape!=labels.shape:
                                raise ValueError(f'{title} {key} geometry differs')
                        old=None if old_entry is None else old_entry['pairs'][index]
                        if old is not None:
                            for key in ('discovery','candidate_indices','source_pixels_sha256','target_pixels_sha256'):
                                if row[key]!=old[key]:
                                    raise ValueError(f'{title} baseline {key} differs')
                            if row['iid_evidence']!=old['evidence']:
                                raise ValueError(f'{title} baseline IID summary differs')
                            checked_old=check_artifacts(args.baseline,name,index,old,section)
                            inventory.append(dict(pair=f'{args.baseline.name}/{section}/{name}/pair-{index:03d}',
                                artifacts=checked_old))
                            with np.load(args.baseline/section/name/f'pair-{index:03d}'/'evidence.npz',
                                         allow_pickle=False) as previous:
                                for current_key,old_key in (('iid_labels','labels'),
                                        ('candidate_matrices','candidate_matrices'),
                                        ('source_points','source_points'),('target_points','target_points')):
                                    if not np.array_equal(data[current_key],previous[old_key]):
                                        raise ValueError(f'{title} baseline {current_key} differs')
                            compared.add((section,name,index))
                    if float_hashes is not None and (row['source_pixels_sha256']!=float_hashes[index]
                            or row['target_pixels_sha256']!=float_hashes[index+1]):
                        raise ValueError(f'{title} decoded source pixel hash differs')
                    pair_checks.append(dict(pair=title,section=section,name=name,index=index,
                        candidate_count=len(indices),validated_candidate_count=sum(item is not None for item in indices),
                        correlated=correlated_counts,iid=iid_counts,baseline_identical=old is not None,
                        unmeasured_null_labels=0))
                print(json.dumps(dict(run=root.name,section=section,name=name,pairs=len(entry['pairs']),
                                      integrity_checked=True)),flush=True)
        actual_run_paths={path.resolve() for path in root.rglob('*') if path.suffix.lower() in ('.png','.npz')}
        if actual_run_paths!=declared_run_paths:
            raise ValueError(f'run contains untracked PNG/NPZ artifacts: {root}')
    if compared!=expected_baseline:
        raise ValueError(f'baseline pair coverage incomplete: {sorted(expected_baseline-compared)}')
    final_hashes={name:digest(ROOT/name) for name in workspace_hashes}
    if final_hashes!=workspace_hashes or digest(__file__)!=own_hash:
        raise ValueError('producer or auditor code changed during audit')
    args.out.mkdir(parents=True)
    (args.out/'auditor.py').write_bytes(own_bytes)
    (args.out/'baseline-report.json').write_bytes(baseline_bytes)
    for name,raw in inputs.items():
        (args.out/f'{name}-report.json').write_bytes(raw)
    counts={suffix:sum(item['name'].endswith(suffix) for row in inventory for item in row['artifacts'])
            for suffix in ('.png','.npz')}
    result=dict(status='integrity_checks_passed_quality_unresolved',pairs=len(pair_checks),
        native_pairs=sum(row['section']=='native' for row in pair_checks),
        synthetic_pairs=sum(row['section']=='synthetic' for row in pair_checks),
        baseline_pairs_compared=len(compared),new_pairs_without_baseline=len(pair_checks)-len(compared),
        verified_png_count=counts['.png'],verified_npz_count=counts['.npz'],
        decoded_native_source_count=sum(row['decoded_sources'] for row in source_checks),
        baseline_producer_snapshot_sha256=baseline_snapshots,producer_checks=producer_checks,
        source_checks=source_checks,pair_checks=pair_checks,artifact_checks=inventory,
        unmeasured_null_labels=0,all_report_label_fractions_and_candidate_counts_match=True,
        all_baseline_discovery_and_iid_labels_identical=True,
        producer_code_sha256_at_start=workspace_hashes,producer_code_sha256_at_end=final_hashes,
        audit_code_sha256_at_start=own_hash,audit_code_sha256_at_end=digest(__file__),
        limitations=['Integrity success is not a quality acceptance or native accuracy certificate.',
            'Native decoded source pixels and manifests were reloaded; historical encoded file bytes were not recorded.',
            'Synthetic fixtures were not rerendered: old pairs have source hash parity and new pairs have artifact checks only.',
            'These maps are conditional evidence, not recovered layers or artifact-free interpolated frames.',
            'Source-selected low-structure label transition statistics remain in the separate street11 audit.'],
        artifact_sha256={path.name:digest(path) for path in args.out.iterdir() if path.is_file()})
    (args.out/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:value for key,value in result.items() if isinstance(value,(str,int,bool))}),flush=True)


def run(args):
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('output directory must be new or empty')
    cv2.setNumThreads(4)
    own_hash=digest(__file__)
    selector_hash=digest(ROOT/'probes/probe_native_grain.py')
    raw_new,new_report,new_shot=await_report(args.run/'report.json',args.shot,args.pairs,args.wait_seconds)
    raw_old,old_report,old_shot=await_report(args.baseline/'report.json',args.shot,args.pairs,0)
    source_path=Path(new_shot['path'])
    if (source_path!=Path(old_shot['path']) or new_shot['scale']!=old_shot['scale']
            or new_shot['scale']!=[1.,1.] or new_shot['source_manifest']!=old_shot['source_manifest']):
        raise ValueError('producer source, native scale, or source manifest differs')
    manifest=[]
    frames,_=load_frames(source_path,limit=args.pairs+1,manifest=manifest)
    if manifest!=new_shot['source_manifest']:
        raise ValueError('current decoded source pixels differ from both producers')
    float_hashes=[hashlib.sha256(frame.tobytes()).hexdigest() for frame in frames]
    snapshot_checks=dict(current=check_producer_snapshot(args.run,new_report),
                         baseline=check_producer_snapshot(args.baseline,old_report))
    results=[]
    selections=[]
    for index,(new,old) in enumerate(zip(new_shot['pairs'],old_shot['pairs'])):
        # The sampling scope is derived before either archive's labels are read.
        patches,threshold=select_patches(frames[index],quantile=.2)
        selected=[row for row in patches if row['selected']]
        scope=np.zeros(frames[index].shape[:2],bool)
        for patch in selected:
            x,y,w,h=patch['bounds_xywh']
            scope[y:y+h,x:x+w]=True
        selections.append(dict(source_index=index,gradient_threshold=threshold,patches=selected))
        if new['discovery']!=old['discovery'] or new['candidate_indices']!=old['candidate_indices']:
            raise ValueError(f'pair{index} discovery or candidate mapping differs')
        indices=new['candidate_indices']
        if (new['source_pixels_sha256']!=old['source_pixels_sha256'] or
                new['target_pixels_sha256']!=old['target_pixels_sha256'] or
                new['source_pixels_sha256']!=float_hashes[index] or
                new['target_pixels_sha256']!=float_hashes[index+1]):
            raise ValueError(f'pair{index} source observations changed')
        verified_new=check_artifacts(args.run,args.shot,index,new)
        verified_old=check_artifacts(args.baseline,args.shot,index,old)
        with np.load(args.run/'native'/args.shot/f'pair-{index:03d}'/'evidence.npz',allow_pickle=False) as current:
            with np.load(args.baseline/'native'/args.shot/f'pair-{index:03d}'/'evidence.npz',allow_pickle=False) as baseline:
                if not np.array_equal(current['iid_labels'],baseline['labels']):
                    raise ValueError(f'pair{index} IID labels changed')
                for key in ('candidate_matrices','source_points','target_points'):
                    if not np.array_equal(current[key],baseline[key]):
                        raise ValueError(f'pair{index} {key} changed')
                before=baseline['labels'].copy()
                after=current['labels'].copy()
                measured=np.asarray([candidate is not None for candidate in indices],bool)
                if measured.tolist()!=new['evidence']['measured_candidates']:
                    raise ValueError(f'pair{index} measured flags differ')
                candidates=[]
                for candidate,discovery_index in enumerate(indices):
                    matrix=current['candidate_matrices'][candidate]
                    if discovery_index is not None:
                        hypothesis=new['discovery']['hypotheses'][discovery_index]
                        if not hypothesis['validated'] or not np.array_equal(matrix,hypothesis['matrix']):
                            raise ValueError(f'pair{index} emitted geometry was not validated')
                    candidates.append(dict(candidate_index=candidate,discovery_index=discovery_index,
                        measured=bool(measured[candidate]),matrix=matrix.tolist(),
                        exact_identity=bool(np.array_equal(matrix,np.eye(3)))))
        label_checks(before,scope.shape,indices,'old IID')
        label_checks(after,scope.shape,indices,'new correlated')
        full=np.ones(scope.shape,bool)
        row=dict(pair=[index,index+1],patch_count=len(selected),candidates=candidates,
            full_frame=transitions(before,after,full,len(indices)),
            source_selected_low_structure=transitions(before,after,scope,len(indices)),
            artifact_checks=dict(current=verified_new,baseline=verified_old),
            source_pixels_unchanged=True,discovery_identical=True,iid_labels_identical=True,
            source_target_correspondences_identical=True,unmeasured_null_labels=0)
        results.append(row)
        print(json.dumps(dict(pair=index,low_structure=row['source_selected_low_structure'])),flush=True)
    args.out.mkdir(parents=True)
    (args.out/'producer-report.json').write_bytes(raw_new)
    (args.out/'baseline-report.json').write_bytes(raw_old)
    (args.out/'source-patches.json').write_text(json.dumps(selections,indent=2)+'\n')
    pngs=sum(item['name'].endswith('.png') for row in results for group in row['artifact_checks'].values() for item in group)
    report=dict(status='audit_passed_not_native_accuracy_certificate',shot=args.shot,pairs=results,
        current_run=str(args.run.resolve()),baseline_run=str(args.baseline.resolve()),
        current_producer_status_at_snapshot=new_report['status'],
        source_manifest=manifest,producer_snapshot_checks=snapshot_checks,
        aggregate=dict(full_frame=aggregate(results,'full_frame'),
                       source_selected_low_structure=aggregate(results,'source_selected_low_structure')),
        verified_png_count=pngs,verified_npz_count=2*len(results),decoded_source_count=len(frames),
        all_discovery_identical=True,all_iid_labels_identical=True,all_source_pixels_unchanged=True,
        all_source_target_correspondences_identical=True,unmeasured_null_labels=0,
        selection=dict(source_only=True,coarse_sigma=8,patch_size=64,gradient_quantile=.2,
                       residual_selected=False,label_selected=False,
                       coordinates='fixed source-selected screen boxes sampled in target-space label maps'),
        code_sha256_at_start=own_hash,code_sha256_at_end=digest(__file__),
        selector_sha256_at_start=selector_hash,selector_sha256_at_end=digest(ROOT/'probes/probe_native_grain.py'),
        limitations=['Removed unique labels are not proven erroneous native noise votes.',
                     'Low source gradients can include legitimate flat figures, occlusions, or redraws.',
                     'Increased withholding is not demonstrated recovery of correct moving layers.',
                     'This audit covers the named completed shot, not other still-running shots.',
                     'Decoded source identity is verified; historical encoded source-file bytes were not recorded.'],
        artifact_sha256={name:digest(args.out/name) for name in
                        ('producer-report.json','baseline-report.json','source-patches.json')})
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=Path('work/motion-recovery/grain-aware-native-v1'))
    parser.add_argument('--baseline',type=Path,default=Path('work/motion-recovery/source-only-v2-panels'))
    parser.add_argument('--shot',default='street-busy')
    parser.add_argument('--pairs',type=int,default=11)
    parser.add_argument('--wait-seconds',type=float,default=900)
    parser.add_argument('--out',type=Path,default=Path('work/grain/native-audit-v1'))
    parser.add_argument('--all-runs',nargs='+',type=Path,
                        help='audit every completed pair in these runs; no patch statistics')
    args=parser.parse_args()
    run_all(args) if args.all_runs else run(args)
