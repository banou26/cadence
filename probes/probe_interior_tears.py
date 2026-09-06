"""Replay native source0 tears and attribute changes to each matte stage.

ROI coordinates only choose diagnostic crops. They do not influence masks,
background recovery, or rendering. Source agreement is not ground truth.
"""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadence.camera import CameraPath
from cadence.layers import LayeredRenderer, minimum_opacity, warp_image
from tools.layered import load_frames, preview


def manual_ablation():
    """Render a manually chosen existing SAM silhouette with enclosed holes filled.

    This is a labeled diagnostic intervention, not automatic inference or a
    ground-truth contour. Other source masks and all source RGB stay unchanged.
    """
    out=Path('work/interior-tears/source0')
    saved=json.loads((out/'report.json').read_text())
    digest=hashlib.sha256(Path('cadence/layers.py').read_bytes()).hexdigest()
    if digest != saved['renderer_sha256']:
        raise ValueError('Renderer changed since exact replay')
    root=out/'raw-proposal69-71'
    raw=cv2.imread(str(root/'mask-01.png'),cv2.IMREAD_GRAYSCALE)>0
    filled=binary_fill_holes(raw)
    data=np.load('work/layered/street-classical-v2/analysis.npz')
    frames,_=load_frames('work/shots/street-busy')
    masks=np.unpackbits(data['screen'],axis=-1)[...,:frames.shape[2]].astype(bool)
    added=filled & ~masks[0]
    masks[0] |= filled
    renderer=LayeredRenderer(frames,CameraPath.from_matrices(data['camera']),
                             masks,matte_radius=3)
    output=renderer.render(saved['time'])
    layer=renderer.prepare(0)
    x0,y0,x1,y1=saved['bounds']; roi=np.s_[y0:y1,x0:x1]
    old=np.load(out/'stages.npz')
    cv2.imwrite(str(out/'manual-raw-proposal.png'),raw.astype(np.uint8)*255)
    cv2.imwrite(str(out/'manual-filled-proposal.png'),filled.astype(np.uint8)*255)
    cv2.imwrite(str(out/'manual-filled-output-16.png'),np.rint(output*257).astype(np.uint16))
    cv2.imwrite(str(out/'source-layered-manual-filled.png'),np.hstack([
        preview(frames[0][roi]),preview(old['output']),preview(output[roi])]))
    cv2.imwrite(str(out/'manual-filled-alpha.png'),preview(layer.alpha[roi]*255))
    overlay=preview(frames[0]).copy()
    overlay[filled]=np.rint(.7*overlay[filled]+.3*np.array([80,255,80])).astype(np.uint8)
    cv2.imwrite(str(out/'manual-filled-overlay.png'),overlay)
    near=added[roi]
    before=np.abs(old['output']-frames[0][roi]).mean(axis=2)
    after=np.abs(output[roi]-frames[0][roi]).mean(axis=2)
    pixels=[]
    for x,y in ((504,645),(540,787),(546,522),(514,580)):
        pixels.append(dict(xy=[x,y],old_alpha=float(old['alpha_physical'][y-y0,x-x0]),
                           new_alpha=float(layer.alpha[y,x]),source=frames[0,y,x].tolist(),
                           before=old['output'][y-y0,x-x0].tolist(),after=output[y,x].tolist()))
    result=dict(scope='Manual selection of existing automatic proposal70; fill enclosed '
                      'holes then union with classical mask0. Diagnostic only, not an oracle.',
                original_prompt=[547,751],original_variant=1,raw_pixels=int(raw.sum()),
                filled_pixels=int(filled.sum()),added_to_classical=int(added.sum()),
                roi_added_pixels=int(near.sum()),
                added_source_deviation_before=float(before[near].mean()),
                added_source_deviation_after=float(after[near].mean()),
                added_source_deviation_over10_before=int((before[near]>10).sum()),
                added_source_deviation_over10_after=int((after[near]>10).sum()),
                pixels=pixels,renderer_sha256=digest)
    (out/'manual-ablation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


def motion_report():
    """Compare both ownership models using only following observed sources."""
    out = Path('work/interior-tears/source0')
    state = np.load(out / 'stages.npz')
    report = json.loads((out / 'report.json').read_text())
    data = np.load('work/layered/street-classical-v2/analysis.npz')
    frames, _ = load_frames('work/shots/street-busy', limit=4)
    matrices = data['camera'][:4]
    camera = CameraPath.from_matrices(matrices)
    x0,y0,x1,y1 = report['bounds']
    roi = np.s_[y0:y1,x0:x1]
    transform = camera.at(report['time']) @ np.linalg.inv(matrices[0])
    screen_errors, world_errors = [], []
    for j in (1,2,3):
        aligned = warp_image(frames[j], matrices[0] @ np.linalg.inv(matrices[j]))
        screen_errors.append(np.abs(frames[j] - frames[0]).mean(axis=2))
        world_errors.append(np.abs(aligned - frames[0]).mean(axis=2))
        cv2.imwrite(str(out / ('world-aligned-source%02d.png' % j)), preview(aligned[roi]))
    world = np.maximum(world_errors[0],world_errors[1])
    screen = np.minimum(screen_errors[0],screen_errors[1])
    confirmed_source = (world < 3) & (screen > world + 5)
    confirmed_target = warp_image(confirmed_source.astype(np.uint8), transform, nearest=True) > 0
    camera_only = np.clip(warp_image(frames[0],transform),0,255)
    delta = np.abs(state['output'] - camera_only[roi]).mean(axis=2)
    verified = confirmed_target[roi]
    bad = (delta > 10) & verified
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bad.astype(np.uint8),8)
    blobs=[]
    for label in sorted(range(1,count), key=lambda k:-stats[k,4])[:12]:
        loc=labels==label
        yy,xx=np.nonzero(loc)
        worst=np.argmax(delta[loc]); x,y=int(xx[worst]),int(yy[worst])
        source_xy=(np.linalg.inv(transform) @ [x+x0,y+y0,1])[:2]
        sx,sy=np.rint(source_xy).astype(int)
        blobs.append(dict(bounds=[int(stats[label,0]+x0),int(stats[label,1]+y0),
                                  int(stats[label,2]),int(stats[label,3])],
                          pixels=int(loc.sum()), target_xy=[x+x0,y+y0],
                          delta_to_camera=float(delta[y,x]),
                          world_source_xy=source_xy.tolist(),
                          aligned_source_errors=[float(e[sy,sx]) for e in world_errors],
                          screen_source_errors=[float(e[sy,sx]) for e in screen_errors],
                          mask=bool(state['mask'][y,x]),
                          alpha={k:float(state[k][y,x]) for k in
                                 ('alpha_prior','alpha_temporal','alpha_physical')},
                          donor=int(state['donor'][y,x]),
                          inferred=bool(state['inferred'][y,x]),
                          output=state['output'][y,x].tolist(),
                          camera_only=camera_only[y+y0,x+x0].tolist()))
    cv2.imwrite(str(out / 'source-layered-camera.png'), np.hstack([
        preview(frames[0][roi]),preview(state['output']),preview(camera_only[roi])]))
    cv2.imwrite(str(out / 'camera-only.png'),preview(camera_only[roi]))
    cv2.imwrite(str(out / 'world-confirmed.png'),verified.astype(np.uint8)*255)
    regions={}
    # Fixed rectangles only report separate observed anatomy and occluder areas.
    for name,bounds in dict(face=[370,475,515,620], raised_arm=[525,480,635,650],
                            lower_body=[575,795,640,1050],archer=[420,755,535,1070]).items():
        a,b,c,d=bounds; loc=np.s_[b:d,a:c]
        regions[name]=dict(bounds=bounds,source1_world_mae=float(world_errors[0][loc].mean()),
                           source1_screen_mae=float(screen_errors[0][loc].mean()),
                           world_compatible_fraction=float(confirmed_source[loc].mean()))
    pair_errors=[]
    for i in range(3):
        loc=np.s_[475:620,370:515]
        aligned=warp_image(frames[i+1],matrices[i]@np.linalg.inv(matrices[i+1]))
        pair_errors.append(dict(pair=[i,i+1],
                                screen_mae=float(np.abs(frames[i][loc]-frames[i+1][loc]).mean()),
                                world_mae=float(np.abs(frames[i][loc]-aligned[loc]).mean())))
    result=dict(world_compatible_target_pixels=int(verified.sum()),
                layered_camera_delta_mae=float(delta[verified].mean()),
                layered_camera_delta_over10=int(bad.sum()),blobs=blobs,regions=regions,
                face_pair_errors=pair_errors,
                criterion='Source1 and2 camera-aligned MAE <3; screen MAE exceeds world by5',
                limitation='Pixel compatibility does not establish whole-object ownership; '
                           'redraws can match unrelated colors. Camera-only is not ground truth.')
    (out / 'motion-report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


def main():
    """Write exact source0 stage replays and held-source comparison diagnostics."""
    root = Path('work/layered/street-classical-v2')
    out = Path('work/interior-tears/source0')
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads((root / 'report.json').read_text())
    digest = hashlib.sha256(Path('cadence/layers.py').read_bytes()).hexdigest()
    if digest != report['code_sha256']['cadence/layers.py']:
        raise ValueError('Renderer differs from the saved export')
    data = np.load(root / 'analysis.npz')
    frames, _ = load_frames(report['input'])
    print('Loaded original native source frames', frames.shape, flush=True)
    masks = np.unpackbits(data['screen'], axis=-1)[..., :frames.shape[2]].astype(bool)
    camera = CameraPath.from_matrices(data['camera'])
    renderer = LayeredRenderer(frames, camera, masks, matte_radius=3)
    prior = renderer.matte(0).copy()
    print('Initial matte ready', flush=True)
    layer = renderer.prepare(0)
    temporal = renderer._temporal_alpha(0, prior, layer.background, layer.inferred)
    floor = minimum_opacity(frames[0], layer.background)
    time = float(Fraction(report['input_fps']) / Fraction(report['output_fps']))
    actual = renderer.render(time)
    reference = cv2.imread(str(root / 'inspection/output-00001.png'), cv2.IMREAD_UNCHANGED)
    reconstruction = int(np.max(np.abs(np.rint(actual * 257).astype(int) - reference.astype(int))))
    if reconstruction:
        raise ValueError('Replay differs from saved output by %d' % reconstruction)
    x0, y0, x1, y1 = 325, 460, 645, 1080
    roi = np.s_[y0:y1, x0:x1]
    transform = camera.at(time) @ np.linalg.inv(camera.matrices[0])
    moved = np.clip(warp_image(layer.background, transform), 0, 255)
    alphas = dict(binary=masks[0].astype(np.float32), prior=prior,
                  temporal=temporal, physical=layer.alpha)
    outputs = {name: np.clip(frames[0] + (1 - alpha[..., None]) *
                            (moved - layer.background), 0, 255)
               for name, alpha in alphas.items()}
    errors = {name: np.abs(value - frames[0]).mean(axis=2)
              for name, value in outputs.items()}
    # This is a held-source control only where both following observations
    # agree at the same screen location. No claim is made on the other pixels.
    agreement = np.maximum(np.abs(frames[1] - frames[0]).mean(axis=2),
                           np.abs(frames[2] - frames[0]).mean(axis=2))
    verified = agreement < 1
    bad = (errors['physical'] > 10) & verified
    rows = []
    for name, alpha in alphas.items():
        loc = verified[roi]
        error = errors[name][roi]
        rows.append(dict(stage=name, agreement_pixels=int(loc.sum()),
                         held_error=float(error[loc].mean()),
                         held_over10=int(((error > 10) & loc).sum()),
                         alpha_mean_on_final_bad=float(alpha[roi][bad[roi]].mean())))
        cv2.imwrite(str(out / ('alpha-' + name + '.png')), preview(alpha[roi] * 255))
        cv2.imwrite(str(out / ('output-' + name + '.png')), preview(outputs[name][roi]))
    crop_bad = bad[roi]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(crop_bad.astype(np.uint8), 8)
    blobs = []
    for label in sorted(range(1, count), key=lambda k: -stats[k, 4])[:15]:
        local = labels == label
        ys, xs = np.nonzero(local)
        worst = np.argmax(errors['physical'][roi][local])
        x, y = int(xs[worst] + x0), int(ys[worst] + y0)
        blobs.append(dict(bounds=[int(stats[label,0]+x0), int(stats[label,1]+y0),
                                 int(stats[label,2]), int(stats[label,3])],
                          pixels=int(local.sum()), worst_xy=[x,y],
                          error=float(errors['physical'][y,x]),
                          source_agreement=float(agreement[y,x]),
                          mask=bool(masks[0,y,x]),
                          alpha={name:float(alpha[y,x]) for name,alpha in alphas.items()},
                          donor=int(layer.donor[y,x]), inferred=bool(layer.inferred[y,x]),
                          source=frames[0,y,x].tolist(), background=layer.background[y,x].tolist(),
                          moved_background=moved[y,x].tolist(), output=actual[y,x].tolist()))
    for i in range(3):
        cv2.imwrite(str(out / ('source-%02d.png' % i)), preview(frames[i][roi]))
        cv2.imwrite(str(out / ('source-%02d-16.png' % i)),
                    np.rint(frames[i][roi] * 257).astype(np.uint16))
    cv2.imwrite(str(out / 'source-output.png'),
                np.hstack([preview(frames[0][roi]), preview(actual[roi])]))
    cv2.imwrite(str(out / 'background.png'), preview(layer.background[roi]))
    cv2.imwrite(str(out / 'moved-background.png'), preview(moved[roi]))
    cv2.imwrite(str(out / 'mask.png'), masks[0][roi].astype(np.uint8) * 255)
    cv2.imwrite(str(out / 'inferred.png'), layer.inferred[roi].astype(np.uint8) * 255)
    donor_view = cv2.applyColorMap(np.clip(layer.donor[roi] * 2, 0, 255).astype(np.uint8),
                                  cv2.COLORMAP_TURBO)
    donor_view[layer.inferred[roi]] = (255,255,255)
    cv2.imwrite(str(out / 'donor.png'), donor_view)
    np.savez_compressed(out / 'stages.npz', source=frames[:4, y0:y1, x0:x1],
                        alpha_prior=prior[roi], alpha_temporal=temporal[roi],
                        alpha_physical=layer.alpha[roi], minimum=floor[roi],
                        background=layer.background[roi], moved_background=moved[roi],
                        donor=layer.donor[roi], inferred=layer.inferred[roi],
                        mask=masks[0][roi], agreement=agreement[roi], output=actual[roi])
    result = dict(time=time, source_index=0, bounds=[x0,y0,x1,y1],
                  saved_output_replay_max=reconstruction, renderer_sha256=digest,
                  stages=rows, blobs=blobs, layer_diagnostics=renderer.diagnostics,
                  source_agreement_rule='mean channel delta < 1 to sources1 and2')
    (out / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    if '--manual-ablation' in sys.argv:
        manual_ablation()
    elif '--motion' in sys.argv:
        motion_report()
    else:
        main()
