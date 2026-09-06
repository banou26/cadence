"""Exclude the truncated first drawing transition from velocity completion."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from probes.complete_photometric_holds import exposure_spans


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def complete(group,fallback):
    evidence=group['evidence']
    if not evidence or evidence[0]['status']!='local_reference_supported' or evidence[0]['held_art']:
        return None
    measured=np.asarray(group['interval_measured'],bool)
    held=np.asarray([row['held_art'] for row in evidence],bool)
    spans=exposure_spans(held)
    shifts=np.asarray(group['interval_translation_xy'],float).copy()
    old_shifts=shifts.copy()
    redraw=np.flatnonzero(measured&~held)
    redraw=redraw[redraw!=0]
    velocities=shifts[redraw]/spans[redraw,None]
    protected_first=group['name'] in ('left_rear_bear','right_bear','central_human')
    eligible={'assumed_nearby_local_redraw_velocity','assumed_shot_local_redraw_velocity',
              'assumed_declared_fallback_velocity'}
    changes=[]
    for index,provenance in enumerate(group['interval_provenance']):
        if measured[index] or provenance not in eligible or (protected_first and index<10):
            continue
        nearby=np.abs(redraw-index)<=12
        if nearby.any():
            velocity=np.median(velocities[nearby],axis=0)
            new_provenance='assumed_nearby_local_redraw_velocity'
        elif len(redraw):
            velocity=np.median(velocities,axis=0)
            new_provenance='assumed_shot_local_redraw_velocity'
        else:
            velocity=fallback[index]
            new_provenance='assumed_declared_fallback_velocity'
        shifts[index]=velocity*spans[index]
        if not np.allclose(shifts[index],old_shifts[index],atol=1e-10,rtol=0):
            changes.append(dict(first=index,second=index+1,old_shift=old_shifts[index].tolist(),
                                new_shift=shifts[index].tolist(),new_provenance=new_provenance))
        group['interval_provenance'][index]=new_provenance
    if not changes:
        return None
    observed=np.asarray(group['observed_position_xy'],float)+np.vstack(
        [np.zeros(2),np.cumsum(shifts-old_shifts,axis=0)])
    keys=np.unique(np.r_[group['exposure_times'],len(observed)-1]).astype(int)
    desired=np.column_stack([np.interp(np.arange(len(observed)),keys,observed[keys,axis])
                             for axis in range(2)])
    if protected_first:
        desired[1:11]=np.asarray(group['desired_position_xy'])[1:11]
    registration=np.asarray(group['source_to_drawing'],float)
    registration[:,:2,2]=-observed
    group.update(observed_position_xy=observed.tolist(),desired_position_xy=desired.tolist(),
                 source_to_drawing=registration.tolist(),interval_translation_xy=shifts.tolist())
    return dict(name=group['name'],changes=changes,excluded_velocity_transition=[0,1],
        reason='Source0 begins inside a drawing exposure of unknown preceding duration; its measured displacement is not a one-frame velocity.')


def run(source,camera_path,out):
    if out.exists():
        raise ValueError('new output directory required')
    report_path=source/'report.json'
    report=json.loads(report_path.read_text())
    if report.get('status')!='complete':
        raise ValueError('complete model required')
    if report['input_sha256'].get(str(camera_path.resolve()))!=digest(camera_path):
        raise ValueError('camera report differs from the original motion producer')
    for name,expected in report['artifact_sha256'].items():
        if digest(source/name)!=expected:
            raise ValueError('model artifact differs from report')
    camera=np.asarray(json.loads(camera_path.read_text())['camera']['matrices'])
    fallback=np.diff(camera[:,:2,2],axis=0)
    changes=[change for g in report['groups'] if (change:=complete(g,fallback))]
    with np.load(source/'placements.npz') as data:
        arrays={key:data[key] for key in data.files}
    for slot,g in enumerate(report['groups']):
        for key in ['observed_position_xy','desired_position_xy','source_to_drawing','interval_translation_xy']:
            arrays[key][:,slot]=np.asarray(g[key])
    out.mkdir(parents=True)
    np.savez_compressed(out/'placements.npz',**arrays)
    for name in report['artifact_sha256']:
        if name!='placements.npz':
            shutil.copyfile(source/name,out/name)
    shutil.copytree(source/'producer',out/'producer')
    target=out/'producer'/'probes'/Path(__file__).name
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(Path(__file__).read_bytes())
    report['truncated_exposure_velocity_completion']=dict(changes=changes,
        measured_source_registration_unchanged=True,photometric_hold_priors_unchanged=True,
        foreground_archer_head_prior_unchanged=True,validated_first1_to10_unchanged=True,
        source_report=str(report_path.resolve()),source_report_sha256=digest(report_path))
    report['assumptions'].append('The truncated0->1 redraw is retained as measured registration but excluded from velocity-prior estimation because its preceding exposure duration is unknown.')
    report['code_sha256'][str(Path(__file__).relative_to(ROOT))]=digest(__file__)
    report['artifact_sha256']={name:digest(out/name) for name in report['artifact_sha256']}
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps([(g['name'],len(g['changes'])) for g in changes]),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--camera-report',type=Path,
        default=Path('work/video-review/exposure-control-v1/street-busy/report.json'))
    args=parser.parse_args()
    run(args.source,args.camera_report,args.out)


if __name__=='__main__':
    main()
