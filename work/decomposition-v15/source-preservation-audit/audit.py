"""Read-only checks of frozen per-scene source bindings and null-only updates."""
import argparse
import gc
import json
from pathlib import Path
import struct
import sys
import time
import zipfile

import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from probes.audit_v14_graph_preservation import changed_bytes,equal_bytes,graph_audit,load,read,require,sha
from probes.probe_v13_null_profile import physical_profiles
from probes.probe_v13_trajectory_classes import trajectory_key


FIELDS=('premultiplied','alpha','supported','observation_count','information_ratio')


def mapped_array(path,name):
    """Read a stored NPZ array without loading its full 49-frame tensor into RAM."""
    with zipfile.ZipFile(path) as archive:
        entry=archive.getinfo(name+'.npy')
        require(entry.compress_type==zipfile.ZIP_STORED,'model array must be uncompressed for read-only mapping')
        with archive.open(entry) as stream:
            version=np.lib.format.read_magic(stream)
            reader={ (1,0):np.lib.format.read_array_header_1_0,
                     (2,0):np.lib.format.read_array_header_2_0 }.get(version)
            require(reader is not None,'supported NumPy header required')
            shape,fortran,dtype=reader(stream)
            header_length=stream.tell()
        require(not dtype.hasobject,'object arrays cannot be mapped')
    with Path(path).open('rb') as stream:
        stream.seek(entry.header_offset)
        header=struct.unpack('<4s5H3I2H',stream.read(30))
        require(header[0]==b'PK\x03\x04','valid ZIP local file header required')
        offset=entry.header_offset+30+header[-2]+header[-1]+header_length
    return np.memmap(path,mode='r',dtype=dtype,shape=shape,order='F' if fortran else 'C',offset=offset)


def write(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def verify(bindings):
    for path,expected in bindings.items():
        require(sha(path)==expected,'bound source/policy artifact changed: '+str(path))


def audit_case(suite,spec,design):
    key=spec['key']; directory=suite/'cases'/key
    path=directory/'fit-frozen.json'; meta=read(path)
    require(meta['status']=='frozen_before_any_target_scoring','case must be frozen')
    require(all(meta[name]==spec[name] for name in ('scene_id','condition','role','fixture_kwargs')),'case specification changed')
    bindings=dict(meta['imported_files']); bindings[str(path)]=sha(path)
    for record in meta['files'].values():
        bindings[str(directory/record['path'])]=record['sha256']
    for original in meta['imported_files']:
        require(Path(original).resolve().is_relative_to(directory.resolve()),'case imported another scene artifact')
    verify(bindings)
    pipeline=read(directory/'pipeline/fit-frozen.json')
    pipeline_design=read(directory/'pipeline/design-frozen.json')
    source=read(directory/'pipeline/source-frozen.json')
    null=read(directory/'null/report.json')
    require(pipeline['config']==design['pipeline_settings']==pipeline_design['config'],'pipeline settings differ between scenes')
    require(not pipeline['previous_scene_imports'],'previous scene values imported')
    require(pipeline['source_hashes']==source['source_hashes']==meta['source_hashes']==null['source_hashes'],'source manifests differ')
    require(sorted(map(int,meta['source_hashes']))==list(range(49)),'all49 original source hashes required')
    require(meta['all49_fit_inputs'] and meta['heldout_source_ids']==[],'full-input source contract changed')
    require(set(source['drawing_by_source'].values())=={'a','b'},'both declared drawings required')
    if null['status']!='unchanged_zero_noise_bypass':
        require(null['settings']==design['null_settings'],'null settings differ between scenes')
    result={}; arrays_by_id={}; state_by_id={}; changed_maps={}
    for identity in ('a','b'):
        before=load(directory/meta['files']['baseline-'+identity]['path'])
        after=load(directory/meta['files']['current-'+identity]['path'])
        incoming=load(directory/meta['files']['baseline-diagnostics-'+identity]['path'])
        current=load(directory/meta['files']['current-diagnostics-'+identity]['path'])
        shape=before['alpha'].shape
        changed=changed_bytes(before['alpha'],after['alpha'],shape)|changed_bytes(before['premultiplied'],after['premultiplied'],shape)
        for field in ('supported','observation_count','information_ratio'):
            require(equal_bytes(before[field],after[field]),'support metadata changed')
        for field in ('alpha','premultiplied'):
            require(equal_bytes(before[field][~changed],after[field][~changed]),'unselected artwork bytes changed')
        protected=(incoming['state']==3)|(before['alpha']==0)|~before['supported']
        require(not np.any(changed&protected),'protected material changed')
        require(equal_bytes(incoming['state'][protected],current['state'][protected]),'protected state changed')
        if null['status']=='unchanged_zero_noise_bypass':
            require(not changed.any(),'zero-energy bypass changed art')
            for field,value in incoming.items():
                require(equal_bytes(value,current[field]),'zero-energy diagnostic changed')
            result[identity]=dict(changed_pixels=0,all_five_arrays_and_state_byte_exact=True,branch='zero-energy identity')
        else:
            report=null['graph'][identity]
            require(equal_bytes(changed,current['null_domain_changed']),'change mask differs from actual bytes')
            if changed.any():
                old=load(directory/'pipeline'/('complexity-diagnostics-'+identity+'.npz'))
                result[identity]=graph_audit(before,after,incoming,current,old,report)
            else:
                for field in FIELDS:
                    require(equal_bytes(before[field],after[field]),'no-change branch altered array')
                require(equal_bytes(incoming['state'],current['state']),'no-change branch altered state')
                require(report['changed_pixels']==0,'reported no-change count differs')
                result[identity]=dict(changed_pixels=0,all_five_arrays_and_state_byte_exact=True,
                    branch=report['status'],graph_objective_replayed=False)
        arrays_by_id[identity]=before
        state_by_id[identity]=current
        changed_maps[identity]=changed
    summary=dict(changed_pixels=sum(int(v.sum()) for v in changed_maps.values()),changed_source_profiles_checked=0,
        member_prediction_equations_checked=0,member_class_keys_checked=0,
        maximum_cap_replay_difference=0.,maximum_source_gain_replay_difference=0.,
        minimum_changed_source_cap_slack=None,source_cap_failures=0)
    if null['status']!='unchanged_zero_noise_bypass':
        records=read(directory/'null/classes-frozen.json')['records']
        model=mapped_array(directory/'pipeline/grain-model.npz','predictions')
        pattern_ids=mapped_array(directory/'pipeline/grain-model.npz','pattern_ids')
        availability=mapped_array(directory/'pipeline/grain-model.npz','available_by_pattern')
        model_report=read(directory/'pipeline/grain-model-report.json')
        model_indices={sid:t for t,sid in enumerate(model_report['source_ids'])}
        patterns={row['pattern_id']:row['known_source_ids'] for row in model_report['patterns']}
        translations={}
        for identity in ('a','b'):
            original_report=read(directory/'pipeline'/('original-report-'+identity+'.json'))
            translations[identity]={row['source_id']:row['sampling']['translation_xy']
                for row in original_report['observations']}
        seen={identity:np.zeros(meta['local_shape'],bool) for identity in ('a','b')}
        for cid,record in records.items():
            path=directory/'null'/('class-%04d.npz'%int(cid))
            data=load(path); identity=record['identity']
            xy=data['member_canonical_xy']; x,y=xy.T
            require(not seen[identity][y,x].any(),'duplicate class member')
            seen[identity][y,x]=True
            require(data['source_ids'].tolist()==record['source_ids'],'class original source IDs differ')
            require(np.array_equal(xy,np.asarray(record['member_xy'])),'class member ordering differs')
            require(np.array_equal(data['groups'],np.arange(len(data['groups']))%2),'fixed alternating groups changed')
            source_ids=data['source_ids'].astype(int)
            columns=np.array([model_indices[int(sid)] for sid in source_ids])
            movement=np.array([translations[identity][int(sid)] for sid in source_ids])
            query_xy=xy[:,None,:]+movement[None,:,:]
            qx,qy=query_xy[...,0],query_xy[...,1]
            prediction=model[columns[None,:],qy,qx].astype(float)
            require(np.array_equal(data['member_corrected_images'],data['member_original_images']-prediction),
                'member source correction differs from its own frozen model query')
            pids=pattern_ids[qy,qx]
            available=availability[pids,columns[None,:]]
            for member in range(len(xy)):
                actual=trajectory_key(identity,source_ids,query_xy[member],
                    [patterns[int(pid)] for pid in pids[member]],available[member])
                require(json.dumps(actual)==json.dumps(record['trajectory_key']),
                    'member key differs from original source geometry and conditional donors')
            summary['member_prediction_equations_checked']+=len(xy)*len(source_ids)
            summary['member_class_keys_checked']+=len(xy)
            changed=changed_maps[identity][y,x]
            if not changed.any(): continue
            require('caps' in data,'changed members lack eligible profiles')
            group0=data['groups']==0; group1=data['groups']==1
            require(min(int(group0.sum()),int(group1.sum()))>=128,'changed member has insufficient profile controls')
            require(np.array_equal(data['caps'],data['training_gain_max']),'threshold differs from group0 maxima')
            current=state_by_id[identity]
            old=load(directory/'pipeline'/('complexity-diagnostics-'+identity+'.npz'))
            for member in np.flatnonzero(changed):
                xx,yy=xy[member]
                b=data['member_backgrounds'][member]; image=data['member_corrected_images'][member]; w=data['precision']
                gain0=physical_profiles(b[None]+data['corrected'][group0],b,w)['null_profile_gain']
                cap=float(np.maximum(gain0,0).max())
                diff=abs(cap-data['caps'][member]); require(diff<1e-9,'changed cap is not own-B group0 maximum')
                require(current['null_domain_empirical_caps'][yy,xx]==data['caps'][member],'graph uses a different cap')
                profile=physical_profiles(image[None],b,w)
                gain=max(float(profile['null_profile_gain'][0]),0.)
                original_gain=max(float(old['endpoint_sse'][yy,xx,0]-old['continuous_sse'][yy,xx]),0.)
                gain_diff=abs(gain-original_gain); require(gain_diff<1e-8,'changed source equation differs from archived objective')
                effective=max(float(old['effective_endpoint_allowance'][yy,xx,0]),float(data['caps'][member]))
                slack=effective+float(old['arithmetic_allowance'][yy,xx])-gain
                require(slack>=-1e-9,'changed null exceeds member source cost cap')
                summary['changed_source_profiles_checked']+=1
                summary['maximum_cap_replay_difference']=max(summary['maximum_cap_replay_difference'],diff)
                summary['maximum_source_gain_replay_difference']=max(summary['maximum_source_gain_replay_difference'],gain_diff)
                summary['minimum_changed_source_cap_slack']=slack if summary['minimum_changed_source_cap_slack'] is None else min(summary['minimum_changed_source_cap_slack'],slack)
        require(summary['changed_source_profiles_checked']==summary['changed_pixels'],'not every changed member was source-audited')
        del model,pattern_ids,availability
    require(summary['changed_pixels']==null['changed_pixels']==meta['changed_pixels'],'total changed count differs')
    verify(bindings)
    del arrays_by_id,state_by_id,changed_maps
    gc.collect()
    return dict(status='pass',case=key,scene_id=spec['scene_id'],role=spec['role'],summary=summary,drawings=result,
        source_hashes=meta['source_hashes'],verified_artifact_sha256=bindings,
        settings_exact_to_suite_design=True,no_previous_scene_artifact_imports=True,
        all49_source_fingerprint_manifests_equal=True,source_pixels_recreated_here=False,
        target_oracle_access=False,fixture_constructed=False,source_cap_checks_use_each_changed_member_B=True,
        group0_only_threshold_reproduced=True,group1_did_not_tune_threshold=True,
        no_new_fit_or_drawing_update=True,
        limitations=['Source pixels are not regenerated here; bound manifests and archived member equations are checked.',
            'Graph objective replay is skipped for identity/no-change branches.',
            'Member profile replay shares the established exact physical block solver, not a second optimizer.',
            'Source-cap acceptance remains a nuisance prior, not a transparency or quality certificate.'])


def run(suite,watch,timeout):
    suite=Path(suite).resolve(); out=Path(__file__).resolve().parent
    design=read(suite/'suite-design.json'); design_hash=sha(suite/'suite-design.json')
    producer_hash=sha(__file__)
    existing=out/'design-frozen.json'
    if not existing.exists():
        write(existing,dict(suite=str(suite),suite_design_sha256=design_hash,audit_sha256=producer_hash,
            scope='all protected bytes and every changed own-background source cap; no fixture or oracle'))
    else:
        require(read(existing)['audit_sha256']==producer_hash,'audit producer changed')
    complete={}; started=time.monotonic()
    while True:
        for spec in design['cases']:
            key=spec['key']
            if key in complete or not (suite/'cases'/key/'fit-frozen.json').exists(): continue
            report=audit_case(suite,spec,design)
            write(out/'cases'/key/'report.json',report)
            complete[key]=dict(path='cases/'+key+'/report.json',sha256=sha(out/'cases'/key/'report.json'))
            print(json.dumps(dict(case=key,status='pass',summary=report['summary'])),flush=True)
        require(sha(suite/'suite-design.json')==design_hash and sha(__file__)==producer_hash,'source audit design changed')
        if len(complete)==len(design['cases']) or not watch or time.monotonic()-started>timeout: break
        time.sleep(15)
    status='complete' if len(complete)==len(design['cases']) else 'partial_waiting_for_frozen_cases'
    if status=='complete':
        fingerprints=[read(out/meta['path'])['source_hashes'] for meta in complete.values()]
        require(len({json.dumps(row,sort_keys=True) for row in fingerprints})==len(fingerprints),'different scene/condition source manifests unexpectedly identical')
        verify({str(ROOT/name):digest for name,digest in design['producers'].items()})
        verify({str(suite/'producers'/name):digest for name,digest in design['producers'].items()})
    write(out/'report.json',dict(status=status,suite=str(suite),suite_design_sha256=design_hash,
        cases=complete,audit_sha256=producer_hash,target_oracle_access=False,fixture_constructed=False,
        candidate_updated=False,all_case_source_manifests_distinct=status=='complete'))
    print(json.dumps(dict(status=status,completed_cases=len(complete))),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',type=Path,default=ROOT/'work/decomposition-v15/unchanged-policy-suite-v1')
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--timeout',type=float,default=3600)
    args=parser.parse_args(); run(args.suite,args.watch,args.timeout)
