"""Complete only unmeasured entry jumps with a declared coarse head trajectory.

This is a visibly labeled shot-specific prior, not an automatic motion estimate.
Measured source translations, all other identities, and source masks are kept.
"""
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


def trajectory_at(keys,time):
    """Linear between declared references, explicit endpoint-slope extrapolation."""
    times,points=keys[:,0],keys[:,1:]
    right=int(np.clip(np.searchsorted(times,time,side='right'),1,len(times)-1))
    weight=(time-times[right-1])/(times[right]-times[right-1])
    return (1-weight)*points[right-1]+weight*points[right]


def complete(group, keys, first, last):
    """Change unknown source jumps only; maintain actual measured held offsets."""
    observed=np.asarray(group['observed_position_xy'],float)
    desired=np.asarray(group['desired_position_xy'],float)
    measured=np.asarray(group['interval_measured'],bool)
    shifts=np.asarray(group['interval_translation_xy'],float).copy()
    boundaries=np.asarray(group['exposure_times'],int)
    changed=[]
    for index in range(first,last):
        if measured[index]:
            continue
        left=boundaries[np.searchsorted(boundaries,index,side='right')-1]
        shift=trajectory_at(keys,index+1)-trajectory_at(keys,left)
        changed.append(dict(first=index,second=index+1,preceding_exposure=int(left),
                            old_shift=shifts[index].tolist(),new_shift=shift.tolist()))
        shifts[index]=shift
        group['interval_provenance'][index]='assumed_declared_coarse_head_reference_trajectory'
    # Existing absolute registration may include independently declared origin
    # anchors. Apply only the cumulative interval correction to preserve those.
    old_shifts=np.asarray(group['interval_translation_xy'],float)
    replacement=observed+np.vstack([np.zeros(2),np.cumsum(shifts-old_shifts,axis=0)])
    interpolation_keys=np.unique(np.r_[boundaries,len(observed)-1])
    new_desired=np.column_stack([np.interp(np.arange(len(observed)),interpolation_keys,
                           replacement[interpolation_keys,axis]) for axis in range(2)])
    unchanged_start=int(boundaries[np.searchsorted(boundaries,last,side='left')])
    if not np.allclose((new_desired-replacement)[unchanged_start:],
                       (desired-observed)[unchanged_start:],atol=1e-9):
        raise ValueError('head prior would change later donor corrections')
    registration=np.asarray(group['source_to_drawing'],float)
    registration[:,:2,2]=-replacement
    group.update(observed_position_xy=replacement.tolist(),desired_position_xy=new_desired.tolist(),
                 interval_translation_xy=shifts.tolist(),source_to_drawing=registration.tolist(),
                 contains_assumptions=True,quality_accepted=False)
    return changed,unchanged_start


def run(source, prior_file, out):
    if out.exists():
        raise ValueError('new output directory required')
    report_path=source/'report.json'
    report=json.loads(report_path.read_text())
    prior=json.loads(prior_file.read_text())
    if report.get('status')!='complete':
        raise ValueError('complete full-shot placement source required')
    for name,expected in report['artifact_sha256'].items():
        if digest(source/name)!=expected:
            raise ValueError('source placement artifact hash differs')
    group=next(row for row in report['groups'] if row['name']==prior['group'])
    keys=np.asarray(prior['head_reference_keys'],float)
    if (keys.ndim!=2 or keys.shape[1]!=3 or len(keys)<2 or not np.isfinite(keys).all()
            or not (np.diff(keys[:,0])>0).all()):
        raise ValueError('increasing finite source/x/y reference keys required')
    changed,unchanged=complete(group,keys,*prior['replace_unmeasured_interval_range'])
    out.mkdir(parents=True)
    with np.load(source/'placements.npz') as data:
        arrays={key:data[key] for key in data.files}
    slot=list(arrays['group_names']).index(prior['group'])
    for name in ['observed_position_xy','desired_position_xy','source_to_drawing','interval_translation_xy']:
        arrays[name][:,slot]=np.asarray(group[name])
    np.savez_compressed(out/'placements.npz',**arrays)
    shutil.copyfile(source/'correspondences.npz',out/'correspondences.npz')
    shutil.copytree(source/'producer',out/'producer')
    target=out/'producer'/'probes'/Path(__file__).name
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(Path(__file__).read_bytes())
    shutil.copyfile(prior_file,out/'declared-head-prior.json')
    report['head_reference_prior']=dict(configuration=prior,changed_intervals=changed,
        later_donor_corrections_unchanged_from_source=unchanged,
        other_identities_unchanged=True,measured_translations_unchanged=True,
        inferred=False,whole_cel_origin_recovered=False,
        source_report=str(report_path.resolve()),source_report_sha256=digest(report_path),
        configuration_sha256=digest(prior_file),producer_sha256=digest(__file__))
    report['assumptions'].append('Unmeasured foreground archer entry jumps use declared approximate native head-reference keypoints; this is not recovered motion.')
    report['code_sha256'][str(Path(__file__).relative_to(ROOT))]=digest(__file__)
    report['artifact_sha256']={name:digest(out/name) for name in
        ['placements.npz','correspondences.npz','declared-head-prior.json']}
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report['head_reference_prior'],indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('prior',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    run(args.source,args.prior,args.out)


if __name__=='__main__':
    main()
