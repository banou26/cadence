"""Private automatically prompted CPU SAM2 foreground-veto proposals, never artwork."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from compare_layers import comparison_frame, digest, require, verify


def automatic_points(raw, contested, maximum=12, spacing=48):
    require(raw.dtype == contested.dtype == np.bool_ and raw.shape == contested.shape and raw.ndim == 2,
            'matching Boolean native seed maps required')
    require(8 <= maximum <= 16 and spacing > 0, 'bounded8..16 prompts and positive spacing required')
    interior = cv2.erode(raw.astype(np.uint8), np.ones((3, 3), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool) & contested
    distance = cv2.distanceTransform(np.pad(interior.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(contested.astype(np.uint8), 8)
    yy, xx = np.indices(raw.shape)
    points, records = [], []
    def select(weights, component):
        y, x = np.unravel_index(np.argmax(weights), weights.shape)
        if weights[y, x] <= 0:
            return
        points.append([int(x), int(y)])
        records.append(dict(component=int(labels[y, x]), first_for_component=component,
                            distance_inside_raw=float(distance[y, x])))
        distance[(xx-x)**2+(yy-y)**2 < spacing**2] = 0
    for component in sorted(range(1, count), key=lambda i: (-stats[i, cv2.CC_STAT_AREA], i)):
        if len(points) == maximum:
            break
        select(np.where(labels == component, distance, 0), True)
    while len(points) < maximum and distance.max() > 0:
        select(distance, False)
    require(points, 'no eroded raw foreground interior available')
    return np.asarray(points, np.float32), records


def run(source, seeds, repo, checkpoint, output, *, maximum=12):
    source, seeds, repo, checkpoint, output = map(lambda p: Path(p).resolve(), (source, seeds, repo, checkpoint, output))
    require(not output.exists() and all(not output.is_relative_to(p) for p in (seeds, repo, source.parent)),
            'fresh private output outside inputs required')
    config = 'configs/sam2.1/sam2.1_hiera_t.yaml'
    require(checkpoint.is_file() and (repo/'sam2/build_sam.py').is_file(), 'existing local SAM2 checkout/checkpoint required')
    cache_report_path, cache_path = seeds/'report.json', seeds/'masks.npz'
    seed_report = json.loads(cache_report_path.read_bytes())
    require(digest(cache_path) == seed_report['output_bindings']['masks.npz'], 'frozen seed maps changed')
    require(digest(source) == seed_report['input_bindings'][str(source)], 'source differs from frozen seed frame')
    with np.load(cache_path, allow_pickle=False) as cache:
        raw, contested = cache['raw'], cache['contested']
    original = cv2.imread(str(source), -1)
    require(original is not None and original.dtype == np.uint16 and original.shape == (*raw.shape, 3),
            'seed-sized uint16 BGR original required')
    files = [source, cache_report_path, cache_path, checkpoint, Path(__file__).resolve(), repo/'sam2'/config]
    files += sorted((repo/'sam2').rglob('*.py'))
    files += [Path(__file__).with_name(n) for n in ('compare_layers.py', 'plate_alpha.py', 'support_diagnostic.py', 'reconstruct.py')]
    bindings = {str(p): digest(p) for p in files}
    verify(bindings)
    old_cv_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    started = time.perf_counter()
    try:
        points, point_records = automatic_points(raw, contested, maximum)
        bgr = np.clip(np.rint(original.astype(np.float32)/257), 0, 255).astype(np.uint8)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        sys.path.insert(0, str(repo))
        try:
            import torch
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        finally:
            sys.path.pop(0)
        torch.set_num_threads(1)
        model = build_sam2(config, str(checkpoint), device='cpu', mode='eval').float().eval()
        predictor = SAM2ImagePredictor(model, max_hole_area=0, max_sprinkle_area=0)
        loaded = time.perf_counter()
        output.mkdir(parents=True)
        all_masks, best_masks, rows, low_logits = [], [], [], []
        with torch.inference_mode():
            predictor.set_image(rgb)
            encoded = time.perf_counter()
            for index, point in enumerate(points):
                logits, scores, low = predictor.predict(point_coords=point[None], point_labels=np.ones(1, np.int32),
                    normalize_coords=True, multimask_output=True, return_logits=True)
                require(logits.shape == (3, *raw.shape) and scores.shape == (3,)
                    and all(np.isfinite(a).all() for a in (logits, scores, low)), 'malformed SAM2 proposals')
                masks = logits > predictor.mask_threshold
                best = int(np.argmax(scores))
                best_masks.append(masks[best])
                low_logits.append(low)
                for variant, (mask, score) in enumerate(zip(masks, scores, strict=True)):
                    name = f'prompt-{index:02d}-variant-{variant}.png'
                    require(cv2.imwrite(str(output/name), mask.astype(np.uint8)*255), 'mask save failed')
                    x, y = np.rint(point).astype(int)
                    rows.append(dict(prompt=index, variant=variant, point_xy=point.tolist(), path=name,
                        quality=float(score), stability=float((logits[variant] > predictor.mask_threshold+1).sum()
                            / max(1, (logits[variant] > predictor.mask_threshold-1).sum())),
                        pixels=int(mask.sum()), outside_contested=int((mask & ~contested).sum()),
                        positive_point_included=bool(mask[y, x]), best_quality_for_prompt=variant == best))
                all_masks.extend(masks)
                print(f'SAM2 CPU prompt {index+1}/{len(points)}', flush=True)
        union, best_union = np.logical_or.reduce(all_masks), np.logical_or.reduce(best_masks)
        np.savez_compressed(output/'proposals.npz', masks=np.asarray(all_masks), low_res_logits=low_logits,
            points_xy=points, quality_scores=np.array([r['quality'] for r in rows]), raw=raw, contested=contested)
        def annotate(mask):
            result = bgr.copy()
            contours = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
            cv2.drawContours(result, contours, -1, (0, 230, 230), 1)
            for index, (x, y) in enumerate(np.rint(points).astype(int)):
                cv2.drawMarker(result, (x, y), (0, 255, 0), cv2.MARKER_CROSS, 11, 1)
                cv2.putText(result, str(index), (x+6, y-5), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 255, 0), 1)
            return result
        pictures = [('union-all.png', union.astype(np.uint8)*255), ('union-best.png', best_union.astype(np.uint8)*255),
            ('overlay-all.png', annotate(union)), ('overlay-best.png', annotate(best_union))]
        ys, xs = np.nonzero(contested)
        x0, y0, x1, y1 = max(0,int(xs.min())-24), max(0,int(ys.min())-24), min(raw.shape[1],int(xs.max())+25), min(raw.shape[0],int(ys.max())+25)
        pictures.append(('comparison.png', comparison_frame([p[y0:y1, x0:x1] for p in (bgr, annotate(union), annotate(best_union))],
            x1-x0, exact_height=y1-y0, labels=('ORIGINAL', 'ALL PROPOSALS / DIAGNOSTIC', 'BEST QUALITY PER POINT / DIAGNOSTIC'))))
        for name, picture in pictures:
            require(cv2.imwrite(str(output/name), picture), f'could not save {name}')
        verify(bindings)
        report = dict(status='private_automatic_sam_foreground_proposals', source=str(source), model=str(checkpoint),
            frame=seed_report['frame'], config=config, device='cpu', model_dtype='float32', threads=1,
            points_xy=points.tolist(), point_metadata=point_records, proposals=rows,
            union_all_pixels=int(union.sum()), union_best_pixels=int(best_union.sum()),
            source_input='native RGB uint8 from rounded original uint16/257; no RGB output used',
            prompt_policy='one eroded raw interior maximum per contested component, then separated48px maxima, max12; no manual boxes',
            scope='Proposals for possible foreground veto only; no world/screen gate, no plate/alpha/artwork update or semantic certification.',
            timing_seconds=dict(model_load_and_preparation=loaded-started, image_encode=encoded-loaded,
                                decode_and_outputs=time.perf_counter()-encoded, total=time.perf_counter()-started),
            input_bindings=bindings, output_bindings={p.name: digest(p) for p in output.iterdir() if p.is_file()},
            runtime=dict(torch=torch.__version__, opencv=cv2.__version__, numpy=np.__version__))
        (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        print(json.dumps({k: report[k] for k in ('union_all_pixels','union_best_pixels','timing_seconds')}))
        return report
    finally:
        cv2.setNumThreads(old_cv_threads)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'seeds', 'repo', 'checkpoint', 'out'):
        parser.add_argument('--'+name, required=True, type=Path)
    args = parser.parse_args()
    run(args.source, args.seeds, args.repo, args.checkpoint, args.out)
