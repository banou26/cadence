"""Characterize native low-structure variation without changing inference.

Patches depend only on coarse gradients of the reference source image. Their
temporal residuals never select patches or choose a preferred motion. Spatial
texture, drawing detail, color variation, compression, and grain remain possible
contributors; this probe cannot establish their production origin.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.motion_evidence import spatial_noise
from tools.layered import load_frames, preview


SCALES = (0., .5, 1., 2., 4.)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def gaussian(image, sigma):
    if sigma == 0:
        return image
    size = 9 if sigma == 1 else 2 * int(np.ceil(3*sigma)) + 1
    return cv2.GaussianBlur(image,(size,size),sigma)


def robust_sigma(values, axis=0):
    middle = np.median(values,axis=axis,keepdims=True)
    return 1.4826*np.median(np.abs(values-middle),axis=axis)


def quantiles(values):
    values = np.asarray(values)
    return dict(p10=np.quantile(values,.1,axis=0).tolist(), median=np.median(values,axis=0).tolist(),
                p90=np.quantile(values,.9,axis=0).tolist())


def select_patches(source, *, size=64, quantile=.2):
    """Select source-only coarse-gradient patches on a fixed full-frame grid."""
    coarse = gaussian(source,8)
    gray = cv2.cvtColor(coarse,cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3,scale=1/8)
    gy = cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3,scale=1/8)
    gradient = np.hypot(gx,gy)
    rows = []
    for y in range(32,source.shape[0]-size-32+1,size):
        for x in range(32,source.shape[1]-size-32+1,size):
            values = gradient[y:y+size,x:x+size]
            rows.append(dict(bounds_xywh=[x,y,size,size], coarse_gradient_p90=float(np.quantile(values,.9)),
                             coarse_gradient_mean=float(values.mean())))
    threshold = float(np.quantile([row['coarse_gradient_p90'] for row in rows],quantile))
    for row in rows:
        row['selected'] = row['coarse_gradient_p90'] <= threshold
    return rows,threshold


def patch_stack(image, rows):
    return np.stack([image[y:y+h,x:x+w] for x,y,w,h in (row['bounds_xywh'] for row in rows)])


def demean(values):
    return values - np.median(values,axis=(1,2),keepdims=True)


def correlation(first, second):
    a,b = demean(first),demean(second)
    numerator = np.sum(a*b,axis=(0,1,2))
    denominator = np.sqrt(np.sum(a*a,axis=(0,1,2))*np.sum(b*b,axis=(0,1,2)))
    return np.divide(numerator,denominator,out=np.zeros(3),where=denominator>1e-12).tolist()


def patch_correlations(first,second):
    """Keep each preselected patch equally weighted despite redraw variance."""
    a,b=demean(first),demean(second)
    numerator=np.sum(a*b,axis=(1,2))
    denominator=np.sqrt(np.sum(a*a,axis=(1,2))*np.sum(b*b,axis=(1,2)))
    measured=np.divide(numerator,denominator,out=np.zeros_like(numerator),where=denominator>1e-12)
    return quantiles(measured)


def autocorrelation(values, max_lag=16):
    """Per-channel correlation after robust patch centering and four-sigma clipping."""
    centered = demean(values)
    sigma = robust_sigma(centered.reshape(-1,3))
    centered = np.clip(centered,-np.maximum(4*sigma,1e-5),np.maximum(4*sigma,1e-5))
    axes = {}
    for name in ('x','y'):
        output = [[1.,1.,1.]]
        for lag in range(1,max_lag+1):
            if name == 'x':
                a,b = centered[:,:,:-lag],centered[:,:,lag:]
            else:
                a,b = centered[:,:-lag],centered[:,lag:]
            numerator = np.sum(a*b,axis=(0,1,2))
            denominator = np.sqrt(np.sum(a*a,axis=(0,1,2))*np.sum(b*b,axis=(0,1,2)))
            output.append(np.divide(numerator,denominator,out=np.zeros(3),where=denominator>1e-12).tolist())
        half = []
        for channel in range(3):
            below = [lag for lag,row in enumerate(output) if row[channel] <= .5]
            half.append(below[0] if below else None)
        axes[name] = dict(correlation_bgr=output, first_lag_at_or_below_half_bgr=half)
    return axes


def spatial_characterization(source, rows):
    trend = gaussian(source,8)
    output = {}
    for sigma in SCALES:
        band = gaussian(source,sigma)-trend
        patches = patch_stack(band,rows)
        centered = demean(patches)
        per_patch = [robust_sigma(patch.reshape(-1,3)).tolist() for patch in patches]
        matrix = np.corrcoef(centered.reshape(-1,3),rowvar=False)
        output[str(sigma)] = dict(bandpass=f'Gaussian(sigma={sigma}) - Gaussian(sigma=8)',
            patch_robust_sigma_bgr=quantiles(per_patch), pooled_robust_sigma_bgr=robust_sigma(centered.reshape(-1,3)).tolist(),
            channel_correlation_bgr=matrix.tolist(), autocorrelation=autocorrelation(patches))
    return output


def align_target(target, matrix):
    transform = np.linalg.inv(matrix)
    shape = target.shape[1::-1]
    aligned = cv2.warpAffine(target,transform[:2],shape,flags=cv2.INTER_LINEAR)
    footprint = cv2.warpAffine(np.ones(target.shape[:2],np.float32),transform[:2],shape,flags=cv2.INTER_LINEAR)
    full = cv2.erode((footprint == 1).astype(np.uint8),np.ones((49,49),np.uint8),
                     borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    return aligned,full


def temporal_characterization(source,target,rows,matrix):
    aligned,valid = align_target(target,matrix)
    eligible = [row for row in rows if valid[row['bounds_xywh'][1]:row['bounds_xywh'][1]+row['bounds_xywh'][3],
                                             row['bounds_xywh'][0]:row['bounds_xywh'][0]+row['bounds_xywh'][2]].all()]
    if not eligible:
        return dict(patches=0,scales={})
    source_trend,target_trend = gaussian(source,8),gaussian(aligned,8)
    output = {}
    for sigma in SCALES:
        a,b = gaussian(source,sigma),gaussian(aligned,sigma)
        ap,bp = patch_stack(a,eligible),patch_stack(b,eligible)
        difference = bp-ap
        centered_difference = demean(difference)
        band_a,band_b = patch_stack(a-source_trend,eligible),patch_stack(b-target_trend,eligible)
        raw_mae = np.abs(difference).mean(axis=3)
        patch_color = np.median(difference,axis=(1,2))
        centered_sigma = robust_sigma(centered_difference.reshape(-1,3))
        output[str(sigma)] = dict(raw_absolute_rgb_error=quantiles(raw_mae.ravel()),
            raw_rgb_mae=float(raw_mae.mean()), fraction_raw_rgb_error_above_one=float((raw_mae>1).mean()),
            patch_rgb_mae=quantiles(raw_mae.mean(axis=(1,2))),
            patch_median_color_difference_bgr=quantiles(patch_color),
            centered_difference_robust_sigma_bgr=centered_sigma.tolist(),
            equivalent_independent_per_frame_sigma_bgr=(centered_sigma/np.sqrt(2)).tolist(),
            centered_rgb_mae=float(np.abs(centered_difference).mean()),
            bandpass_temporal_correlation_bgr=correlation(band_a,band_b),
            patch_bandpass_temporal_correlation_bgr=patch_correlations(band_a,band_b))
    return dict(patches=len(eligible),bounds_xywh=[row['bounds_xywh'] for row in eligible],scales=output,
                complete_operand_support='49x49 target-to-source linear-warp validity for the sigma8 trend')


def montage(source,target,rows,matrix,path):
    """Display source-gradient-ranked patches; residuals do not choose examples."""
    aligned,_ = align_target(target,matrix)
    ordered = sorted(rows,key=lambda row:row['coarse_gradient_p90'])
    chosen = [ordered[index] for index in np.linspace(0,len(ordered)-1,4).astype(int)]
    source_low,target_low,aligned_low = [gaussian(frame,1) for frame in (source,target,aligned)]
    fields = [source,target,aligned,128+20*(source_low-gaussian(source,8)),
              128+20*(target_low-source_low),128+20*(aligned_low-source_low)]
    labels = ['Source 9','Target 10, screen','Target 10, measured','Source band x20','Screen delta x20','Aligned delta x20']
    cell=192
    canvas=np.full((len(chosen)*(cell+32)+44,len(fields)*cell,3),32,np.uint8)
    for column,label in enumerate(labels):
        cv2.putText(canvas,label,(column*cell+5,25),cv2.FONT_HERSHEY_SIMPLEX,.43,(240,240,240),1)
    for row_index,row in enumerate(chosen):
        x,y,w,h=row['bounds_xywh']
        top=44+row_index*(cell+32)
        for column,field in enumerate(fields):
            crop=preview(field[y:y+h,x:x+w])
            canvas[top:top+cell,column*cell:(column+1)*cell]=cv2.resize(crop,(cell,cell),interpolation=cv2.INTER_NEAREST)
        cv2.putText(canvas,f'Native ({x},{y}), coarse-gradient p90={row["coarse_gradient_p90"]:.4f}',
                    (5,top+cell+21),cv2.FONT_HERSHEY_SIMPLEX,.45,(240,240,240),1)
    cv2.imwrite(str(path),canvas)


def run(args):
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('output directory must be new or empty')
    cv2.setNumThreads(4)
    code_paths = [Path(__file__),ROOT/'cadence/motion_evidence.py',ROOT/'tools/layered.py']
    hashes = {str(path.relative_to(ROOT)):digest(path) for path in code_paths}
    discovery = json.loads(args.discovery.read_text())
    native = discovery['native']['street-busy']
    manifest=[]
    frames,_=load_frames(args.shot,limit=12,manifest=manifest)
    if manifest != native['source_manifest'][:12]:
        raise ValueError('native source pixel manifests differ from discovery')
    motions=[]
    for index,pair in enumerate(native['pairs'][:11]):
        candidates=[(i,h) for i,h in enumerate(pair['discovery']['hypotheses']) if h['validated']]
        selected=max(candidates,key=lambda item:item[1]['source_coverage']['hull_fraction']) if candidates else None
        motions.append(None if selected is None else dict(candidate_index=selected[0],
            matrix=selected[1]['matrix'],source_coverage=selected[1]['source_coverage'],
            choice='largest native training-source convex-hull fraction among validated source-only proposals'))
    selections=[]
    spatial=[]
    for index,frame in enumerate(frames):
        rows,threshold=select_patches(frame,quantile=args.patch_quantile)
        chosen=[row for row in rows if row['selected']]
        selections.append(chosen)
        spatial.append(dict(source_index=index,selected_patches=len(chosen),all_grid_patches=len(rows),
            gradient_threshold=threshold,patches=rows,current_spatial_noise=float(spatial_noise(frame)),
            scales=spatial_characterization(frame,chosen)))
        print(json.dumps(dict(source=index,patches=len(chosen),spatial_noise=spatial[-1]['current_spatial_noise'])),flush=True)
    pairs=[(i,i+1) for i in range(11)]+[(0,3),(0,6),(1,4),(1,7),(9,11)]
    temporal=[]
    for first,second in pairs:
        transforms=[('identity',np.eye(3))]
        if all(motions[index] is not None for index in range(first,second)):
            composed=np.eye(3)
            for index in range(first,second):
                composed=np.asarray(motions[index]['matrix'])@composed
            transforms.append(('measured_broad_motion',composed))
        rows=selections[first]
        common_rows=[]
        validities=[align_target(frames[second],matrix)[1] for _,matrix in transforms]
        common=np.logical_and.reduce(validities)
        for row in rows:
            x,y,w,h=row['bounds_xywh']
            if common[y:y+h,x:x+w].all():
                common_rows.append(row)
        report=dict(first=first,second=second,patches=len(common_rows),alignments={})
        for name,matrix in transforms:
            report['alignments'][name]=dict(matrix=matrix.tolist(),
                **temporal_characterization(frames[first],frames[second],common_rows,matrix))
        temporal.append(report)
        print(json.dumps(dict(pair=[first,second],patches=len(common_rows))),flush=True)
    args.out.mkdir(parents=True)
    pair9=next(row for row in temporal if row['first']==9 and row['second']==10)
    matrix=np.asarray(pair9['alignments']['measured_broad_motion']['matrix'])
    montage(frames[9],frames[10],selections[9],matrix,args.out/'pair9-native-grain-montage.png')
    overlay=preview(frames[9])
    for row in selections[9]:
        x,y,w,h=row['bounds_xywh']
        cv2.rectangle(overlay,(x,y),(x+w,y+h),(60,240,240),1)
    cv2.imwrite(str(args.out/'source9-selected-patches.png'),overlay)
    report=dict(status='source_only_characterization_not_inference',source_manifest=manifest,
        discovery_report=str(args.discovery.resolve()),discovery_report_sha256=digest(args.discovery),
        code_sha256_at_start=hashes,code_sha256_at_end={str(path.relative_to(ROOT)):digest(path) for path in code_paths},
        patch_selection=dict(size=64,grid_origin_xy=[32,32],coarse_sigma=8,
            selected_gradient_quantile=args.patch_quantile,residuals_used=False,manual_regions_used=False),
        channel_order='BGR',intensity_units='native decoded levels on 0..255',
        spatial=spatial,temporal=temporal,measured_motions=motions,
        limitations=['Observed texture cannot establish a production film-grain process or author intent.',
                     'Low coarse gradients do not exclude clouds, shading, fine drawing texture, or compression.',
                     'Band-pass amplitude and residual floors are not uniquely identifiable noise variance.',
                     'Equivalent independent-frame sigma assumes equal independent noise and is diagnostic only.',
                     'Motion-compensated correlation includes persistent scene detail and resampling effects.',
                     'Displayed differences are amplified20x and clipped; native source patches are only enlarged.'],
        artifact_sha256={name:digest(args.out/name) for name in
                        ('pair9-native-grain-montage.png','source9-selected-patches.png')})
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot',type=Path,default=Path('work/shots/street-busy'))
    parser.add_argument('--discovery',type=Path,default=Path('work/motion-recovery/source-only-v2/report.json'))
    parser.add_argument('--patch-quantile',type=float,default=.2)
    parser.add_argument('--out',type=Path,default=Path('work/grain/native-characterization'))
    run(parser.parse_args())
