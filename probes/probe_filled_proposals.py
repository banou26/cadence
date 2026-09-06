"""Experimental level-set hole completion on every saved SAM proposal.

Only masks change. This probe does not infer that anatomical interiors are
necessarily opaque: real background openings can also be enclosed, and all
added pixels and conflicting motion evidence remain explicit diagnostics.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from cadence.segmentation import _evidence
from cadence.semantic import filter_world_components, select_proposals
from tools.layered import load_frames, preview


def run(args):
    """Fill all three saved level sets independently, then select by motion."""
    args.out.mkdir(parents=True,exist_ok=True)
    original=json.loads((args.input/'report.json').read_text())
    index=original['source_index']
    context=original['source_window']
    if context != list(range(context[0],context[-1]+1)):
        raise ValueError('Expected contiguous source context')
    frames,_=load_frames(args.source,limit=context[-1]+1)
    frames=frames[context[0]:]
    height,width=frames.shape[1:3]
    native=np.load(args.camera)['camera'][context]
    size=(original['analysis_width'],original['analysis_height'])
    scaling=np.diag([size[0]/width,size[1]/height,1.])
    matrices=scaling@native@np.linalg.inv(scaling)
    small=np.stack([cv2.resize(f,size,interpolation=cv2.INTER_AREA) for f in frames])
    score,evidence,_=_evidence(small,matrices,index-context[0],3)
    proposals=[]
    for number,old in enumerate(original['proposals']):
        levels=cv2.imread(str(args.input/f'raw-{number:03d}.png'),cv2.IMREAD_UNCHANGED)>0
        if levels.shape != (height,width,3):
            raise ValueError('Invalid saved level-set geometry')
        if np.any(levels[:,:,2]&~levels[:,:,1]) or np.any(levels[:,:,1]&~levels[:,:,0]):
            raise ValueError('Saved low/current/high supports are not nested')
        filled=np.stack([binary_fill_holes(levels[:,:,i]) for i in range(3)],axis=2)
        mask,component_info=filter_world_components(filled[:,:,1],score)
        added=mask&~levels[:,:,1]
        added_small=cv2.resize(added.astype(np.float32),size,interpolation=cv2.INTER_AREA)
        raw_stability=float(levels[:,:,2].sum()/max(levels[:,:,0].sum(),1))
        stability=float(filled[:,:,2].sum()/max(filled[:,:,0].sum(),1))
        xy=np.rint(old['points_xy'][0]).astype(int)
        metadata=dict(prompt=old['prompt'],variant=old['variant'],points_xy=old['points_xy'],
                      point_labels=old['point_labels'],prompt_inside=bool(mask[xy[1],xy[0]]),
                      stability=stability,raw_stability=raw_stability,
                      original_selected=old['selected'],original_reason=old['reason'],
                      raw_pixels=int(levels[:,:,1].sum()),filled_pixels=int(mask.sum()),
                      added_pixels=int(added.sum()),
                      added_strong_screen_area=float((added_small*(score>=1)).sum()),
                      added_strong_world_area=float((added_small*(score<=-1)).sum()),
                      component_filter=component_info)
        proposals.append((mask,old['predicted_quality'],metadata))
        cv2.imwrite(str(args.out/f'filled-levels-{number:03d}.png'),filled.astype(np.uint8)*255)
    selected,rows=select_proposals(proposals,score)
    image=preview(frames[index-context[0]])
    union=np.zeros((height,width),bool)
    for number in selected:
        mask=proposals[number][0]
        union|=mask
        cv2.imwrite(str(args.out/f'object-{number:03d}.png'),mask.astype(np.uint8)*255)
        raw=cv2.imread(str(args.input/f'raw-{number:03d}.png'))[:,:,1]>0
        panels=[]
        for support in (raw,mask):
            panel=image.copy()
            contours,_=cv2.findContours(support.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(panel,contours,-1,(30,230,230),1)
            panels.append(panel)
        cv2.imwrite(str(args.out/f'object-{number:03d}-comparison.png'),np.hstack(panels))
    cv2.imwrite(str(args.out/'mask.png'),union.astype(np.uint8)*255)
    np.savez_compressed(args.out/'masks.npz',masks=union[None],
                        source_indices=np.asarray([index]),selected_proposals=selected)
    overlay=image.copy()
    contours,_=cv2.findContours(union.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay,contours,-1,(30,230,230),1)
    cv2.imwrite(str(args.out/'overlay.png'),overlay)
    report=dict(source_index=index,source_window=context,source_name=original['source_name'],
                selected_proposals=selected,proposals=rows,evidence=evidence,
                original_selected=original['selected_proposals'],
                selection='Existing select_proposals with default stability .80 and motion rules; '
                          'all raw proposals processed without coordinate selection',
                intervention='Independent binary_fill_holes at each saved -1/0/+1 logit threshold; '
                             'component world veto and ordinary motion selection after completion',
                limitation='Enclosed background openings can be falsely completed. '
                           'Filled-level stability is not calibrated correctness.',
                source_pixels_modified=False,generated_rgb=False)
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(args.out/'evidence.npz',score=score,camera=native,source_indices=context)
    print(json.dumps(dict(selected=selected,selected_rows=[rows[i] for i in selected]),indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=Path('work/semantic/street-redraw-raw/source-00001'))
    parser.add_argument('--source',type=Path,default=Path('work/shots/street-busy'))
    parser.add_argument('--camera',type=Path,default=Path('work/layered/street-classical-v2/analysis.npz'))
    parser.add_argument('--out',type=Path,default=Path('work/semantic/filled-proposals/source-00001'))
    run(parser.parse_args())


if __name__=='__main__':
    main()
