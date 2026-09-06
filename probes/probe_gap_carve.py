"""One experimental world-witness graph cut inside a tracked screen proposal.

No model inference or RGB replacement occurs. Seeds come from separately
verified stable source pairs. A redraw receives seeds only after agreement
with at least two observed, camera-aligned background patches.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from cadence.layers import warp_image, warp_validity
from cadence.segmentation import _cut
from tools.layered import load_frames, preview


def transport_world_witnesses(frames, matrices, indices, witnesses, target=0):
    """Require full witnessed cubic support and two matching observed patches.

    Returned seeds are conditional on the supplied witness labels. The function
    never derives world labels from unmatched or neutral colors. Images are
    native float BGR on0..255; each boolean witness uses its own source geometry.
    """
    indices=np.asarray(indices)
    if (indices.ndim!=1 or indices.dtype.kind not in 'iu'
            or len(np.unique(indices))!=len(indices)):
        raise ValueError('world witness source indices must be unique integers')
    if witnesses.shape!=(len(indices),*frames.shape[1:3]) or witnesses.dtype!=np.bool_:
        raise ValueError('world witnesses must match their source indices and native geometry')
    smooth=[cv2.GaussianBlur(frame,(0,0),1) for frame in frames]
    votes=np.zeros(frames.shape[1:3],np.uint8)
    rows=[]
    for index,witness in zip(indices,witnesses):
        if index==target or not 0<=index<len(frames):
            raise ValueError('witness sources must be observed non-target frames')
        transform=matrices[target]@np.linalg.inv(matrices[index])
        valid=warp_validity(witness,transform)
        aligned=warp_image(smooth[index],transform)
        error=np.abs(smooth[target]-aligned).mean(axis=2)
        patch_mean=cv2.blur(error,(5,5))
        patch_max=cv2.dilate(error,np.ones((5,5),np.uint8))
        matches=valid&(patch_mean<=2)&(patch_max<=4)
        votes+=matches.astype(np.uint8)
        rows.append(dict(source_index=int(index),valid_witness_pixels=int(valid.sum()),
                         matching_patch_pixels=int(matches.sum())))
    return votes>=2,dict(observations=rows,required_observations=2,
                         smooth_sigma=1,patch_size=5,patch_mean_limit=2,patch_max_limit=4)


def carve_proposal(image, proposal, world_seeds, *, screen_seeds=None, screen_prior=.1, smoothness=4):
    """Carve only seeded world regions, leaving all outside pixels untouched.

    Unknown proposal interiors carry a weak keep prior. Optional screen evidence
    supplies hard keep constraints, not an independent accuracy check. Conflicting
    world/screen seeds become unknown. Outside the proposal is fixed keep, not
    assumed world. Terminal bounds exceed every incident edge capacity.
    """
    proposal,world_seeds=np.asarray(proposal),np.asarray(world_seeds)
    if (proposal.dtype!=np.bool_ or world_seeds.dtype!=np.bool_
            or proposal.shape!=image.shape[:2] or world_seeds.shape!=proposal.shape):
        raise ValueError('proposal and seeds must be native boolean masks')
    if screen_prior<=0 or smoothness<0:
        raise ValueError('prior must be positive and smoothness nonnegative')
    protected=np.zeros_like(proposal) if screen_seeds is None else np.asarray(screen_seeds)
    if protected.dtype!=np.bool_ or protected.shape!=proposal.shape:
        raise ValueError('screen witnesses must be native boolean masks')
    conflicts=world_seeds&protected&proposal
    protected=protected&proposal&~conflicts
    seeds=world_seeds&proposal&~conflicts
    if not seeds.any():
        return proposal.copy(),dict(seeds=0,screen_seeds=int(protected.sum()),
                                    conflicting_seeds=int(conflicts.sum()),removed_pixels=0,graph_bounds=None)
    y,x=np.nonzero(proposal)
    x0,y0=max(0,int(x.min())-1),max(0,int(y.min())-1)
    x1,y1=min(proposal.shape[1],int(x.max())+2),min(proposal.shape[0],int(y.max())+2)
    loc=np.s_[y0:y1,x0:x1]
    hard=4*(smoothness+.02)+1
    score=np.full(proposal[loc].shape,screen_prior,np.float32)
    score[~proposal[loc]]=hard
    score[protected[loc]]=hard
    score[seeds[loc]]=-hard
    kept=_cut(image[loc],score,smoothness)
    if np.any(kept&seeds[loc]) or np.any(~kept&(~proposal[loc]|protected[loc])):
        raise RuntimeError('graph cut violated a fixed label')
    result=proposal.copy()
    result[loc]&=kept
    return result,dict(seeds=int(seeds.sum()),screen_seeds=int(protected.sum()),
                       conflicting_seeds=int(conflicts.sum()),removed_pixels=int((proposal&~result).sum()),
                       graph_bounds=[x0,y0,x1,y1],screen_prior=screen_prior,
                       smoothness=smoothness,hard_terminal=hard)


def stable_screen_controls(frames, matrices, proposals):
    """Measure an independent held-detail control from both stable observed pairs."""
    smooth=[cv2.GaussianBlur(frame,(0,0),1) for frame in frames]
    controls=[]
    for first,second in ((1,2),(2,3)):
        transform=matrices[second]@np.linalg.inv(matrices[first])
        valid=warp_validity(np.ones(proposals.shape[1:],bool),transform)
        identity=np.abs(smooth[second]-smooth[first]).mean(axis=2)
        world=np.abs(smooth[second]-warp_image(smooth[first],transform)).mean(axis=2)
        controls.append(valid&(identity<=2)&(world>=4)&(world>=identity+3)&(world>=3*identity))
    held=controls[0]&controls[1]&proposals[1]&proposals[2]&proposals[3]
    result=np.zeros_like(proposals)
    result[1:]=held
    return result


def _screen_witnesses_preserved(rows, protected):
    key='removed_screen_constraint_pixels' if protected else 'removed_verified_screen_pixels'
    return not any(row[key] for row in rows)


def main():
    """Run one fixed proposal and save full replacement masks plus diagnostics."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protect-screen',action='store_true',
                        help='use stable SCREEN witnesses as hard constraints, not held-out controls')
    args=parser.parse_args()
    tracked=Path('work/semantic-video/street0-3-rejected-crop1-large')
    witnesses_path=tracked/'pair-audit/stable-world-witnesses.npz'
    baseline=Path('work/layered/street-classical-v2')
    out=Path('work/semantic-video/street0-3-gap-carve'+('-symmetric' if args.protect_screen else ''))
    out.mkdir(parents=True,exist_ok=True)
    manifest=[]
    frames,_=load_frames('work/shots/street-busy',limit=4,manifest=manifest)
    baseline_report=json.loads((baseline/'report.json').read_text())
    if manifest!=baseline_report['source_manifest'][:4]:
        raise ValueError('native source pixels differ from baseline')
    with np.load(baseline/'analysis.npz') as data:
        matrices=data['camera'][:4].copy()
        base=np.unpackbits(data['screen'][:4],axis=-1)[...,:frames.shape[2]].astype(bool)
    with np.load(tracked/'tracking.npz') as data:
        proposals=data['masks'].copy()
        indices=data['source_indices'].copy()
    if not np.array_equal(indices,np.arange(4)) or proposals.shape!=frames.shape[:3]:
        raise ValueError('this bounded experiment requires tracked native sources0..3')
    with np.load(witnesses_path) as data:
        wi=data['source_indices'].copy()
        wm=data['world_masks'].copy()
        if not np.array_equal(data['camera'],matrices[wi]):
            raise ValueError('witness camera differs from native baseline')
    seeds=np.zeros_like(proposals)
    seeds[wi]=wm
    seeds[0],transport=transport_world_witnesses(frames,matrices,wi,wm)
    seeds&=proposals
    before=base|proposals
    corrected=before.copy()
    removed=np.zeros_like(before)
    controls=stable_screen_controls(frames,matrices,proposals)
    rows=[]
    for index in indices:
        kept,row=carve_proposal(frames[index],proposals[index],seeds[index],
                               screen_seeds=controls[index] if args.protect_screen else None)
        removed[index]=proposals[index]&~kept
        corrected[index][removed[index]]=False
        if np.any(corrected[index][~proposals[index]]!=base[index][~proposals[index]]):
            raise RuntimeError('carve changed classical pixels outside tracked support')
        row.update(source_index=int(index),
                   removed_verified_screen_pixels=int((removed[index]&controls[index]).sum()),
                   removed_conflicting_seed_pixels=int((removed[index]&controls[index]&seeds[index]).sum()),
                   removed_screen_constraint_pixels=(int((removed[index]&controls[index]&~seeds[index]).sum())
                                                     if args.protect_screen else None),
                   control_pixels=int(controls[index].sum()),
                   removed_classical_screen_pixels=int((removed[index]&base[index]).sum()))
        rows.append(row)
        panels=[]
        for support in (proposals[index],kept):
            image=preview(frames[index]).copy()
            contours,_=cv2.findContours(support.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image,contours,-1,(30,230,230),1)
            panels.append(image)
        overlay=preview(frames[index]).copy()
        overlay[removed[index]]=np.rint(.45*overlay[removed[index]]+.55*np.array([0,0,255])).astype(np.uint8)
        overlay[removed[index]&controls[index]]=(0,255,255)
        overlay[seeds[index]]=(0,255,0)
        cv2.imwrite(str(out/f'contours-{index:05d}.png'),np.hstack(panels))
        cv2.imwrite(str(out/f'removed-{index:05d}.png'),overlay)
        cv2.imwrite(str(out/f'mask-{index:05d}.png'),corrected[index].astype(np.uint8)*255)
        if removed[index].any():
            yy,xx=np.nonzero(removed[index])
            loc=np.s_[max(0,yy.min()-12):min(frames.shape[1],yy.max()+13),
                      max(0,xx.min()-12):min(frames.shape[2],xx.max()+13)]
            cv2.imwrite(str(out/f'gap-crop-{index:05d}.png'),np.hstack([
                preview(frames[index][loc]),panels[0][loc],panels[1][loc],overlay[loc]]))
        print(json.dumps(row),flush=True)
    np.savez_compressed(out/'corrected-masks.npz',masks=corrected,source_indices=indices)
    np.savez_compressed(out/'diagnostic-maps.npz',world_seeds=seeds,removed=removed,
                        stable_screen_controls=controls,before=before,tracked=proposals)
    screen_passed=_screen_witnesses_preserved(rows,args.protect_screen)
    result=dict(status='diagnostic_requires_visual_review' if screen_passed else 'rejected_screen_control',
                operation='replace-screen',
                scope='Experimental world-witness carving of an unvalidated tracked group; '
                      'not an automatic accepted object or an artifact-free result',
                source_indices=indices.tolist(),source_manifest=manifest,
                candidate_provenance=json.loads((tracked/'report.json').read_text()),
                witness_provenance=json.loads((tracked/'pair-audit/world-gap-diagnostics.json').read_text()),
                witness_sha256=hashlib.sha256(witnesses_path.read_bytes()).hexdigest(),
                source0_transport=transport,frames=rows,
                screen_witnesses_used_as_constraints=args.protect_screen,
                screen_constraints_preserved=screen_passed if args.protect_screen else None,
                independent_screen_control_passed=screen_passed if not args.protect_screen else None,
                constraint_preservation_is_not_accuracy=True,
                source0_world_seed_pixels=int(seeds[0].sum()),
                source0_coverage='Sparse verified seeds only; no claim of full-gap coverage',
                visual_review_required=True,source_pixels_modified=False,generated_rgb=False,
                code_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                             for name in ('probes/probe_gap_carve.py','cadence/segmentation.py')})
    (out/'report.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
