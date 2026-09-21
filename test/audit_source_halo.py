"""Read-only decomposition of the latest layer-three preview's bright contours."""
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from compare_layers import manifest, metrics, require
from layer_files import state_paths
from plate_alpha import checkerboard, read_plate, sample_plate
from review_source_outline import add_fringe, expand_mask
from review_source_phase import phase_registry
from source_phase_render import over_phase, phase_sample
from support_diagnostic import digest, picture, verify


FRAMES = (53, 56, 59, 63, 72, 81, 82, 83, 98, 99, 116)


def placed(array, sampled, place, shape):
    result = np.zeros((*shape, *array.shape[2:]), array.dtype)
    x, y = place['x'] + sampled.offset[0], place['y'] + sampled.offset[1]
    h, w = array.shape[:2]
    left, top, right, bottom = max(0, x), max(0, y), min(shape[1], x+w), min(shape[0], y+h)
    if left < right and top < bottom:
        result[top:bottom, left:right] = array[top-y:bottom-y, left-x:right-x]
    return result


def main():
    cv2.setNumThreads(1)
    root = Path('test/out/layers-market-pan').resolve()
    output, layers = root/'diagnostics', root/'aligned'
    shot = Path('work/shots/market-pan').resolve()
    review_path = output/'source-clear-outline-review.json'
    review = json.loads(review_path.read_bytes())
    verify(review['input_bindings']); verify(review['output_bindings'])
    scene, _, _, _, bindings = manifest(layers)
    require(all(review['input_bindings'].get(key) == value for key, value in bindings.items()), 'current manifest differs')
    bindings = {**review['input_bindings'], str(review_path): digest(review_path), str(Path(__file__).resolve()): digest(Path(__file__))}
    source_rows = json.loads((layers/'source-report.json').read_bytes())['state_rows']
    sources = {(row['layer'],row['state']):row for row in source_rows}
    phases = phase_registry(scene, json.loads((output/'source-phase-fit.json').read_bytes()), source_rows)
    rows = {(row['layer'],row['state']):row for row in json.loads((output/'source-clear-outline.json').read_bytes())['states']}
    plate = read_plate(output/'source-edge-context-plate.png')
    width, height = scene['size']
    shape = height, width
    results, pictures = [], []

    @lru_cache(maxsize=8)
    def drawing(path):
        return picture(path, 4)

    with np.load(output/'source-clear-outline.npz', allow_pickle=False) as archive:
        for frame in FRAMES:
            original = picture(shot/f'f{frame:05d}.png', 3).astype(np.float32)/257.
            previous, previous_alpha = sample_plate(*plate, *scene['plate']['at'][frame], height, width)
            current, current_alpha = previous.copy(), previous_alpha.copy()
            for layer in scene['layers']:
                paths = state_paths(layers, layer)
                for place in (p for p in layer['placements'] if p['frame']==frame):
                    key = layer['layer'], place['state']
                    state, row = drawing(paths[key[1]]), rows[key]
                    before = current.copy() if layer['layer']==3 else None
                    before_alpha = current_alpha.copy() if layer['layer']==3 else None
                    for name, color, alpha in (('prior',previous,previous_alpha),('accepted',current,current_alpha)):
                        added = expand_mask(archive[row['masks'][name]], row['shape'])
                        sampled = phase_sample(add_fringe(state, added), *phases[*key,frame])
                        over_phase(color, alpha, sampled, place['x'],place['y'])
                        if layer['layer']==3 and name=='accepted':
                            selected = dict(key=key, source=sources[key], place=place, phase=phases[*key,frame],
                                alpha=placed(sampled.alpha,sampled,place,shape),
                                premultiplied=placed(sampled.color,sampled,place,shape),
                                whole=placed(sampled.source_whole,sampled,place,shape),
                                before=before, before_alpha=before_alpha)
            require(metrics(original,previous,current,previous_alpha,current_alpha)==review['frames'][frame]['metrics'],
                    f'F{frame} differs from exact published preview')
            old_display, display = checkerboard(previous,previous_alpha),checkerboard(current,current_alpha)
            alpha = selected['alpha']
            boundary = cv2.morphologyEx((alpha>.01).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((7,7),np.uint8))!=0
            bright = (display-original).mean(axis=2)
            white = boundary & (bright>30)
            classes = dict(unknown_checker=white&(current_alpha<.99999),
                           opaque_layer=white&(current_alpha>=.99999)&(alpha>=.99999),
                           fractional_known=white&(current_alpha>=.99999)&(alpha>0)&(alpha<.99999),
                           known_plate=white&(current_alpha>=.99999)&(alpha==0))
            coverage_upper = np.minimum(1., alpha + selected['before_alpha'])
            coupling_gain_upper = np.maximum(0., coverage_upper-current_alpha)
            missing = 1-current_alpha
            unknown_white = classes['unknown_checker']
            worst = []
            for name, mask in classes.items():
                ys,xs=np.where(mask)
                if not len(xs):
                    continue
                order=np.argsort(bright[ys,xs])[-8:][::-1]
                for i in order:
                    x,y=int(xs[i]),int(ys[i])
                    a=float(alpha[y,x])
                    p=selected['premultiplied'][y,x]
                    worst.append(dict(kind=name,xy=[x,y], original_BGR=original[y,x].tolist(),
                        displayed_BGR=display[y,x].tolist(), previous_display_BGR=old_display[y,x].tolist(),
                        final_premultiplied_BGR=current[y,x].tolist(), final_alpha=float(current_alpha[y,x]),
                        layer_alpha=a, layer_premultiplied_BGR=p.tolist(),
                        layer_unpremultiplied_BGR=(p/a).tolist() if a else None,
                        source_whole=bool(selected['whole'][y,x]),
                        under_layer_premultiplied_BGR=selected['before'][y,x].tolist(),
                        under_layer_alpha=float(selected['before_alpha'][y,x]),
                        checker_contribution_BGR=(display[y,x]-current[y,x]).tolist(),
                        bright_mean_error=float(bright[y,x]),
                        source_query_xy=[x-selected['place']['x']+selected['source']['crop_origin'][0]+selected['phase'][0],
                                         y-selected['place']['y']+selected['source']['crop_origin'][1]+selected['phase'][1]]))
            result=dict(frame=frame,state=selected['key'][1],home=selected['source']['home'],
                sampling_phase=selected['phase'], contour_band_pixels=int(boundary.sum()), white_pixels=int(white.sum()),
                classes={name:int(mask.sum()) for name,mask in classes.items()},
                unknown_boundary_pixels=int((boundary&(current_alpha<1)).sum()),
                max_checker_contribution=float((display-current)[boundary].max()),worst=worst)
            result['coverage_coupling_bounds'] = dict(
                scope='Upper bound only: maximum union coverage min(1, layer_alpha+under_alpha); actual correlated ownership unknown.',
                white_unknown_layer_alpha_zero=int((unknown_white&(alpha==0)).sum()),
                white_unknown_layer_alpha_fractional=int((unknown_white&(alpha>0)&(alpha<1)).sum()),
                white_missing_coverage_sum=float(missing[unknown_white].sum()),
                white_possible_coupling_gain_upper_sum=float(coupling_gain_upper[unknown_white].sum()),
                white_unavoidable_missing_lower_sum=float((1-coverage_upper)[unknown_white].sum()),
                contour_missing_coverage_sum=float(missing[boundary].sum()),
                contour_possible_coupling_gain_upper_sum=float(coupling_gain_upper[boundary].sum()))
            results.append(result)
            ys,xs=np.where(alpha>0)
            left,top,right,bottom=max(0,int(xs.min())-8),max(0,int(ys.min())-8),min(width,int(xs.max())+9),min(height,int(ys.max())+9)
            crop=np.s_[top:bottom,left:right]
            panels=[]
            for name,image in (('ORIGINAL',original),('PREVIOUS JOINT',old_display),('LATEST CHECKER',display),
                               ('LATEST BLACK',current),('MISSING COVERAGE',np.repeat((1-current_alpha)[...,None]*255,3,axis=2))):
                native=np.rint(np.clip(image[crop],0,255)).astype(np.uint8)
                panel=np.zeros((native.shape[0]+24,native.shape[1],3),np.uint8)
                panel[24:]=native
                cv2.putText(panel,f'F{frame} {name}',(3,16),cv2.FONT_HERSHEY_SIMPLEX,.39,(255,255,255),1)
                panels.append(panel)
            pictures.append((int(white.sum()),frame,np.concatenate(panels,axis=1),[left,top,right,bottom]))
            print(json.dumps({key:result[key] for key in ('frame','state','home','sampling_phase','white_pixels','classes')}),flush=True)
    output_bindings={}
    for _,frame,panel,box in sorted(pictures,reverse=True)[:4]:
        path=output/f'source-halo-frame-{frame:03d}.png'
        require(cv2.imwrite(str(path),panel),'cannot save native halo panels')
        output_bindings[str(path)]=digest(path)
        next(row for row in results if row['frame']==frame)['native_panel_box']=box
    verify(bindings)
    report=dict(status='complete_exact_source_clear_halo_decomposition',frames=results,
        input_bindings=bindings,output_bindings=output_bindings,
        scope='Evaluation-only native replay, exact all-layer published metrics verified on every sampled frame. Bright contour means mean BGR preview excess>30 within3px of sampled layer3 support. Unknown checker is classified separately from known source/plate errors; category is mechanism not ownership truth. No inference or candidate changed.')
    (output/'source-halo-audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
