"""Register feature-poor, near-zero photometric holds as explicit local priors."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def exposure_spans(held):
    result=np.ones(len(held))
    boundary=0
    for index,is_held in enumerate(held):
        if not is_held:
            result[index]=index+1-boundary
            boundary=index+1
    return result


def complete(group):
    """Retain measured features and distinguish approximate RGB registration."""
    old_held=np.asarray([row['held_art'] for row in group['evidence']],bool)
    new_held=old_held.copy()
    shifts=np.asarray(group['interval_translation_xy'],float).copy()
    old_shifts=shifts.copy()
    changed=[]
    for index,row in enumerate(group['evidence']):
        proposal=np.asarray(row['translation_xy'] or [0.,0.],float)
        photo=row['photometry']
        if (row['status']=='local_reference_supported'
                or photo['status']!='observed_translated_local_hold'
                or np.linalg.norm(proposal)>.5):
            continue
        shifts[index]=proposal
        new_held[index]=True
        group['interval_provenance'][index]='assumed_photometric_near_zero_held_reference'
        row['held_art']=True
        row['registration_prior']=dict(status='approximate_local_RGB_hold_not_feature_translation',
            translation_xy=proposal.tolist(),maximum_proposal_norm=.5,
            grain_tolerance_8bit=dict(median=1.5,p90=3),geometry_measured=False)
        changed.append(dict(first=index,second=index+1,old_shift=old_shifts[index].tolist(),
            new_shift=proposal.tolist(),pixels=photo['pixels'],p90=photo['p90']))
    if not changed:
        return None
    measured=np.asarray(group['interval_measured'],bool)
    old_spans,new_spans=exposure_spans(old_held),exposure_spans(new_held)
    continuation=[]
    for index in np.flatnonzero(~measured & ~new_held & (old_spans!=new_spans)):
        if group['interval_provenance'][index]=='assumed_declared_coarse_head_reference_trajectory':
            raise ValueError('do not silently rescale an independently declared head prior')
        shifts[index]*=new_spans[index]/old_spans[index]
        continuation.append(dict(first=int(index),second=int(index+1),
            old_exposure_span=float(old_spans[index]),new_exposure_span=float(new_spans[index])))
    old_observed=np.asarray(group['observed_position_xy'],float)
    observed=old_observed+np.vstack([np.zeros(2),np.cumsum(shifts-old_shifts,axis=0)])
    boundaries=np.r_[0,np.flatnonzero(~new_held)+1]
    keys=np.unique(np.r_[boundaries,len(observed)-1])
    desired=np.column_stack([np.interp(np.arange(len(observed)),keys,observed[keys,axis])
                             for axis in range(2)])
    if group['name'] in ('left_rear_bear','right_bear','central_human'):
        desired[1:11]=np.asarray(group['desired_position_xy'])[1:11]
    registration=np.asarray(group['source_to_drawing'],float)
    registration[:,:2,2]=-observed
    drawing=boundaries[np.searchsorted(boundaries,np.arange(len(observed)),side='right')-1]
    assumed=np.asarray(group['registration_assumed'],bool)
    desired_assumed=np.asarray(group['desired_position_assumed'],bool)
    for row in changed:
        assumed[row['second']]=True
        end=keys[min(np.searchsorted(keys,row['second'],side='right'),len(keys)-1)]
        start=keys[np.searchsorted(keys,row['first'],side='right')-1]
        desired_assumed[start:end+1]=True
    known=np.asarray(group['observed_position_known'],bool)&~assumed
    group.update(observed_position_xy=observed.tolist(),desired_position_xy=desired.tolist(),
        interval_translation_xy=shifts.tolist(),source_to_drawing=registration.tolist(),
        drawing_source_indices=drawing.tolist(),exposure_times=boundaries.tolist(),
        registration_assumed=assumed.tolist(),observed_position_known=known.tolist(),
        desired_position_assumed=desired_assumed.tolist(),contains_assumptions=True)
    return dict(name=group['name'],held_registration_priors=changed,
                rescaled_unmeasured_continuation_spans=continuation)


def run(source,out):
    if out.exists():
        raise ValueError('new output directory required')
    report_path=source/'report.json'
    report=json.loads(report_path.read_text())
    if report.get('status')!='complete':
        raise ValueError('completed placement producer required')
    for name,expected in report['artifact_sha256'].items():
        if digest(source/name)!=expected:
            raise ValueError('placement artifact differs from producer report')
    changes=[change for group in report['groups'] if (change:=complete(group))]
    with np.load(source/'placements.npz') as data:
        arrays={key:data[key] for key in data.files}
    array_keys=['observed_position_xy','desired_position_xy','interval_translation_xy',
        'source_to_drawing','drawing_source_indices','registration_assumed',
        'observed_position_known','desired_position_assumed']
    for slot,group in enumerate(report['groups']):
        for key in array_keys:
            arrays[key][:,slot]=np.asarray(group[key])
    out.mkdir(parents=True)
    np.savez_compressed(out/'placements.npz',**arrays)
    for name in report['artifact_sha256']:
        if name!='placements.npz':
            shutil.copyfile(source/name,out/name)
    shutil.copytree(source/'producer',out/'producer')
    destination=out/'producer'/'probes'/Path(__file__).name
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_bytes(Path(__file__).read_bytes())
    report['photometric_hold_completion']=dict(changes=changes,feature_measurements_added=0,
        source_report=str(report_path.resolve()),source_report_sha256=digest(report_path),
        interpretation='Near-zero RGB agreement supplies an approximate held-reference prior, not an exact geometric measurement.')
    report['assumptions'].append('Feature-poor near-zero photometric holds keep their tested approximate reference shift; they are not assigned camera motion or labeled feature measurements.')
    report['code_sha256'][str(Path(__file__).relative_to(ROOT))]=digest(__file__)
    report['artifact_sha256']={name:digest(out/name) for name in report['artifact_sha256']}
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report['photometric_hold_completion'],indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    run(args.source,args.out)


if __name__=='__main__':
    main()
