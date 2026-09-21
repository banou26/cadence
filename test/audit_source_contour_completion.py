"""Independent native halo and sparse ownership audit of contour completion."""
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

import reconstruct
from audit_source_halo import FRAMES, placed
from audit_source_phase_joint import POINTS, POINT_SOURCE_SHA256, population_score
from compare_layers import comparison_frame, manifest, metrics, require
from layer_files import state_paths
from plate_alpha import checkerboard, read_plate, sample_plate
from review_source_outline import add_fringe, expand_mask
from review_source_phase import phase_registry
from source_ownership_controls import (SOURCE_SHA256, REGRESSION_SOURCE_SHA256,
    frozen_witnesses, population_of, regression_witnesses)
from source_phase_audit import REVIEWED_BACKGROUND_BOXES
from source_phase_render import phase_sample, over_phase
from support_diagnostic import digest, picture, verify


HALO_POINTS = ((56,1765,483),(56,1851,568),(63,1631,483),
               (63,1722,558),(98,1430,633),(98,1315,691))


def halo_summary(original, color, coverage, fixed_band):
    display = checkerboard(color, coverage)
    bright = fixed_band & ((display-original).mean(axis=2)>30)
    return dict(bright_pixels=int(bright.sum()), unknown_bright=int((bright&(coverage<.99999)).sum()),
        missing_coverage_mass=float((1-coverage)[fixed_band].sum(dtype=np.float64)),
        displayed_mean_max_error=float(np.abs(display-original).max(axis=2)[fixed_band].mean()))


def ownership_delta(old, new, mask):
    return dict(before=population_score(old,mask), after=population_score(new,mask),
                newly_present_pixels=int(((old==0)&(new>0)&mask).sum()),
                newly_absent_pixels=int(((old>0)&(new==0)&mask).sum()))


def run():
    cv2.setNumThreads(1)
    root=Path('test/out/layers-market-pan').resolve(); layers=root/'aligned'; out=root/'diagnostics'
    shot=Path('work/shots/market-pan').resolve()
    paths={name:out/f'source-{name}.json' for name in ('contour-completion','clear-outline','clear-outline-review')}
    reports={name:json.loads(path.read_bytes()) for name,path in paths.items()}
    require(reports['contour-completion']['status']=='complete_unpromoted_source_contour_completion','complete producer required')
    for receipt in reports.values():
        verify(receipt['input_bindings']);verify(receipt['output_bindings'])
    scene,_,_,_,bindings=manifest(layers)
    require(all(reports['contour-completion']['input_bindings'].get(k)==v for k,v in bindings.items()),'candidate changed')
    bindings={**reports['contour-completion']['input_bindings'],**{str(p):digest(p) for p in paths.values()}}
    for receipt in reports.values():
        require(all(bindings[k]==v for k,v in receipt['input_bindings'].items() if k in bindings),'inputs disagree')
    sources=json.loads((layers/'source-report.json').read_bytes())['state_rows']
    homes={(row['layer'],row['state']):row for row in sources}
    phases=phase_registry(scene,json.loads((out/'source-phase-fit.json').read_bytes()),sources)
    rows={name:{(r['layer'],r['state']):r for r in reports[name]['states']}
          for name in ('contour-completion','clear-outline')}
    controls,_=frozen_witnesses(out/'source-ownership-controls.json')
    controls.extend(regression_witnesses(out/'source-composite-regression.json'))
    controls.extend(dict(p,population='point',frozen_source_box=None,
        expected='uncertain_mixed_boundary' if p['frame']==36 else p['expected']) for p in POINTS)
    controls.extend(dict(name=f'halo-{frame}-{x}-{y}',frame=frame,layer=3,point=[x,y],
                         expected='foreground',population='point',frozen_source_box=None) for frame,x,y in HALO_POINTS)
    controls.append(dict(name='thin-wall-spur',frame=63,layer=3,point=[1741,548],
                         expected='background',population='point',frozen_source_box=None))
    source_hashes={**SOURCE_SHA256,**REGRESSION_SOURCE_SHA256,**POINT_SOURCE_SHA256}
    for key,boxes in REVIEWED_BACKGROUND_BOXES.items():
        proof=homes[key];require(key==(1,39) and proof['home']==86 and proof['crop_origin']==[245,568], 'reviewed BG box changed')
        ox,oy=proof['crop_origin']
        for name,(x0,y0,x1,y1) in boxes:
            controls.append(dict(name=name,frame=86,layer=1,population='box',box=[ox+x0,oy+y0,ox+x1,oy+y1],
                                 expected='background',frozen_source_box=None))
    for name in ('source-ownership-controls.json','source-composite-regression.json'):
        path=out/name;bindings[str(path)]=digest(path)
    for name in ('audit_source_contour_completion.py','test_audit_source_contour_completion.py',
                 'audit_source_halo.py','source_phase_audit.py','audit_source_phase_joint.py','source_ownership_controls.py'):
        path=Path(__file__).with_name(name).resolve();bindings[str(path)]=digest(path)
    width,height=scene['size'];plate=read_plate(out/'source-edge-context-plate.png')
    frame_rows,control_rows,panels=[],[],[]

    @lru_cache(maxsize=8)
    def drawing(path):
        return picture(path,4)

    with np.load(out/'source-clear-outline.npz',allow_pickle=False) as old_masks, \
         np.load(out/'source-contour-completion.npz',allow_pickle=False) as new_masks:
        archives={'clear-outline':old_masks,'contour-completion':new_masks}
        for name,archive in archives.items():
            path=out/f'source-{name}.npz'
            require(reports[name]['output_bindings'].get(str(path))==digest(path),'mask binding differs')
            bindings[str(path)]=digest(path)
        for key,row in rows['contour-completion'].items():
            old=rows['clear-outline'][key]
            require(row['shape']==old['shape'] and row['home']==old['home'] and row['origin']==old['origin'],'state identity changed')
            require(np.array_equal(expand_mask(new_masks[row['masks']['prior']],row['shape']),
                                   expand_mask(old_masks[old['masks']['accepted']],old['shape'])),'prior alpha changed')
        frames=sorted(set(FRAMES)|{c['frame'] for c in controls})
        for frame in frames:
            path=shot/f'f{frame:05d}.png';require(bindings.get(str(path))==digest(path),'source changed')
            if frame in source_hashes:
                require(digest(path)==source_hashes[frame],'immutable source witness changed')
            raw=picture(path,3);original=raw.astype(np.float32)/257.
            selected=[c for c in controls if c['frame']==frame]
            regions=reconstruct.flat_regions(raw)[1] if any(c['population'] not in ('point','box') for c in selected) else np.zeros((height,width),np.int32)
            base,base_alpha=sample_plate(*plate,*scene['plate']['at'][frame],height,width)
            colors=[base.copy() for _ in range(3)];alphas=[base_alpha.copy() for _ in range(3)]
            layer_alpha={}
            for layer in scene['layers']:
                files=state_paths(layers,layer)
                for place in (p for p in layer['placements'] if p['frame']==frame):
                    key=layer['layer'],place['state'];state=drawing(files[key[1]])
                    old,new=rows['clear-outline'][key],rows['contour-completion'][key]
                    fringes=[expand_mask(old_masks[old['masks'][name]],old['shape']) for name in ('prior','accepted')]
                    fringes.append(expand_mask(new_masks[new['masks']['accepted']],new['shape']))
                    sampled=[]
                    for fringe,color,alpha in zip(fringes,colors,alphas):
                        sample=phase_sample(add_fringe(state,fringe),*phases[*key,frame])
                        over_phase(color,alpha,sample,place['x'],place['y'])
                        sampled.append(placed(sample.alpha,sample,place,(height,width)))
                    layer_alpha[layer['layer']]=sampled[1:]
            require(metrics(original,colors[0],colors[1],alphas[0],alphas[1])==reports['clear-outline-review']['frames'][frame]['metrics'],
                    'previous published preview replay differs')
            result=dict(frame=frame,metrics=metrics(original,colors[1],colors[2],alphas[1],alphas[2]))
            if frame in FRAMES:
                band=cv2.morphologyEx((layer_alpha[3][0]>.01).astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((7,7),np.uint8))>0
                result['fixed_previous_contour_pixels']=int(band.sum())
                result['halo_before']=halo_summary(original,colors[1],alphas[1],band)
                result['halo_after']=halo_summary(original,colors[2],alphas[2],band)
            frame_rows.append(result)
            for control in selected:
                if control['population']=='box':
                    selection=np.zeros((height,width),bool);x0,y0,x1,y1=control['box'];selection[y0:y1,x0:x1]=True
                else:
                    selection=population_of(regions,control,control['frozen_source_box'])
                old,new=layer_alpha.get(control['layer'],(np.zeros((height,width),np.float32),)*2)
                row=dict(name=control['name'],frame=frame,layer=control['layer'],expected=control['expected'],
                    **ownership_delta(old,new,selection),
                    previous_known=int((alphas[1][selection]==1).sum()),new_known=int((alphas[2][selection]==1).sum()),
                    previous_max_error_mean=float(np.abs(colors[1]-original).max(axis=2)[selection].mean()),
                    new_max_error_mean=float(np.abs(colors[2]-original).max(axis=2)[selection].mean()))
                if 'point' in control:
                    x,y=control['point'];row['point']=[x,y]
                    if control['name'].startswith('halo-') or control['name'] in ('thin-wall-spur','canvas-fold-f88','canvas-lower-fold-f68'):
                        left,top=max(0,min(width-129,x-64)),max(0,min(height-129,y-64));crop=np.s_[top:top+129,left:left+129]
                        panels.append(comparison_frame([original[crop],checkerboard(colors[1],alphas[1])[crop],checkerboard(colors[2],alphas[2])[crop]],129,exact_height=129,
                            labels=(f'F{frame} {x},{y}','PREVIOUS CLEAR','CONTOUR CONTROL')))
                control_rows.append(row)
            print(json.dumps(dict(frame=frame,control_count=len(selected),halo=result.get('halo_after'))),flush=True)
    verify(bindings)
    image_path=out/'source-contour-completion-audit.png'
    require(cv2.imwrite(str(image_path),np.concatenate(panels)),'native audit image failed')
    result=dict(status='complete_independent_source_contour_completion_audit',frames=frame_rows,controls=control_rows,
        source_preservation='Same original state RGB, home, placement, selected phase and plate. Every prior expanded fringe preserved.',
        scope='Evaluation-only sparse ownership and fixed previous-contour halo measurements. F36 is uncertain, not a strict negative. '
              'No physical matte or complete ownership claim. Premultiplied RGB errors on unsupported coverage are diagnostic only.',
        input_bindings=bindings,output_bindings={str(image_path):digest(image_path)})
    (out/'source-contour-completion-audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


if __name__=='__main__':
    run()
