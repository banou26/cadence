"""One-frame, automatically seeded GrabCut hypothesis; no plate or artwork is changed."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

import extract
import reconstruct
from compare_layers import comparison_frame, digest, require, verify


def seed_labels(raw, here, clear, moving):
    require(all(a.dtype == np.bool_ and a.shape == raw.shape for a in (raw, here, clear, moving)),
            'matching Boolean seed maps required')
    interior = cv2.erode(raw.astype(np.uint8), np.ones((3, 3), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    fg, bg = moving & interior & here, ~here | clear
    conflicts = fg & bg
    labels = np.where(raw, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    labels[bg & ~conflicts] = cv2.GC_BGD
    labels[fg & ~conflicts] = cv2.GC_FGD
    return labels, conflicts


def run(shot, layers, cache, motion, output, frame=84):
    shot, layers, cache, motion, output = map(lambda p: Path(p).resolve(), (shot, layers, cache, motion, output))
    require(not output.exists() and all(not output.is_relative_to(p) for p in (shot, layers, cache, motion)),
            'fresh private output outside all inputs required')
    source = shot/f'f{frame:05d}.png'
    names = [source, layers/'layers.json', layers/'plate-evidence.npz', cache/'initial-plate.png',
             cache/'initial-evidence.npz', cache/'report.json', motion/'motion.npz', motion/'report.json']
    names += [Path(__file__), Path(extract.__file__), Path(reconstruct.__file__),
              Path(__file__).with_name('compare_layers.py'), Path(__file__).with_name('support_diagnostic.py'),
              Path(__file__).with_name('plate_alpha.py')]
    bindings = {str(p.resolve()): digest(p) for p in names}
    cached = json.loads((cache/'report.json').read_bytes())
    for name in ('initial-plate.png', 'initial-evidence.npz'):
        path = str(cache/name)
        require(bindings[path] == cached['output_bindings'][path], 'cached initial plate/evidence changed')
    motion_report = json.loads((motion/'report.json').read_bytes())
    require(motion_report['target'] == frame, 'motion target differs')
    for name, sha in motion_report['input_bindings'].items():
        path = Path(name).resolve()
        require(digest(path) == sha, f'motion input changed: {path}')
        bindings[str(path)] = sha
    with np.load(layers/'plate-evidence.npz', allow_pickle=False) as evidence:
        contested, spots = evidence['contested'], evidence['spots']
    with np.load(cache/'initial-evidence.npz', allow_pickle=False) as evidence:
        require(np.array_equal(evidence['spots'], spots) and np.array_equal(evidence['contested'], contested),
                'cached geometry differs from baseline')
        trusted = evidence['trusted']
    require(type(frame) is int and 0 <= frame < len(spots), 'invalid frame ID')
    original = cv2.imread(str(source), -1)
    initial = cv2.imread(str(cache/'initial-plate.png'), -1)
    scene = json.loads((layers/'layers.json').read_bytes())
    require(original is not None and original.dtype == np.uint16 and original.shape == (*scene['size'][::-1], 3),
            'manifest-sized uint16 BGR original required')
    require(initial is not None and initial.dtype == np.uint16 and initial.shape == (*contested.shape, 3),
            'plate-sized uint16 initial image required')
    height, width = original.shape[:2]
    old_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    start = time.perf_counter()
    try:
        window = reconstruct.view_of(initial, *spots[frame], height, width)
        here = reconstruct.view_of(contested.astype(np.float32), *spots[frame], height, width) > .5
        near = reconstruct.view_of(trusted.astype(np.float32), *spots[frame], height, width) > .5
        _, _, raw = extract.split_frame(original, window, here, near)
        clear = extract.local_background_clear(original, window, here)
        with np.load(motion/'motion.npz', allow_pickle=False) as evidence:
            x0, y0, x1, y1 = evidence['bounds_xyxy']
            require([int(v) for v in (x0, y0, x1, y1)] == motion_report['bounds_xyxy'], 'motion bounds differ')
            move = evidence['moving'] & evidence['valid'] & evidence['consistent']
        yy, xx = np.indices((height, width), np.float32)
        moving = cv2.remap(move.astype(np.float32), xx+np.float32(spots[frame, 0]-x0),
            yy+np.float32(spots[frame, 1]-y0), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) == 1
        seeds, conflicts = seed_labels(raw, here, clear, moving)
        require(np.any(seeds == cv2.GC_FGD) and np.any(seeds == cv2.GC_BGD),
                'no nonconflicting hard foreground/background seeds; trial not run')
        labels = seeds.copy()
        image = np.clip(np.rint(original.astype(np.float32)/257), 0, 255).astype(np.uint8)
        cv2.setRNGSeed(0)
        cv2.grabCut(image, labels, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
        foreground = np.isin(labels, [cv2.GC_FGD, cv2.GC_PR_FGD])
        require(np.all(~foreground[seeds == cv2.GC_BGD]) and np.all(foreground[seeds == cv2.GC_FGD]),
                'GrabCut changed hard seeds')
        verify(bindings)
        output.mkdir(parents=True)
        np.savez_compressed(output/'masks.npz', raw=raw, contested=here, local_clear=clear, moving=moving,
                            seeds=seeds, conflicts=conflicts, result=foreground, final_labels=labels)
        def overlay(mask):
            result = image.copy()
            result[mask] = np.rint(.6*result[mask] + .4*np.array([40, 50, 240])).astype(np.uint8)
            return result
        pictures = [('source.png', image), ('raw-overlay.png', overlay(raw)),
                    ('grabcut-overlay.png', overlay(foreground)), ('grabcut-mask.png', foreground.astype(np.uint8)*255),
                    ('changed-to-background.png', (raw & ~foreground).astype(np.uint8)*255)]
        ys, xs = np.nonzero(here)
        bounds = [max(0, int(xs.min())-24), max(0, int(ys.min())-24),
                  min(width, int(xs.max())+25), min(height, int(ys.max())+25)]
        x0, y0, x1, y1 = bounds
        pictures.append(('comparison.png', comparison_frame([p[y0:y1, x0:x1] for p in
            (image, overlay(raw), overlay(foreground))], x1-x0, exact_height=y1-y0,
            labels=('ORIGINAL', 'RAW FOREGROUND', 'GRABCUT HYPOTHESIS'))))
        for name, picture in pictures:
            require(cv2.imwrite(str(output/name), picture), f'could not save {name}')
        verify(bindings)
        outputs = {p.name: digest(p) for p in output.iterdir() if p.is_file()}
        report = dict(status='private_one_frame_grabcut_hypothesis', frame=frame, iterations=5,
            rng_seed=0, elapsed_seconds=time.perf_counter()-start,
            seed_counts={str(i): int((seeds == i).sum()) for i in range(4)}, conflicting_seed_pixels=int(conflicts.sum()),
            raw_foreground_pixels=int(raw.sum()), result_foreground_pixels=int(foreground.sum()),
            raw_changed_to_background=int((raw & ~foreground).sum()), raw_changed_to_foreground=int((~raw & foreground).sum()),
            automatic_display_bounds=bounds, input_bindings=bindings, output_bindings=outputs,
            scope='One source frame; automatically inferred seeds, not ground truth. No plate/source/artwork changes.',
            seed_rule='outside envelope or local anchored clear -> hard BG; moving AND eroded raw interior -> hard FG; conflicts remain probable',
            limitations='Flow can be wrong; raw mask can contain background. Held artwork with no motion has only probable FG. '
                'Shared foreground/background colors are ambiguous; this is not a recovered background claim.',
            segmentation_input='rounded uint8 BGR from original uint16; no hand-selected ROI or semantic labels',
            runtime=dict(opencv=cv2.__version__, numpy=np.__version__))
        (output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps({k: report[k] for k in ('frame','seed_counts','conflicting_seed_pixels',
              'raw_foreground_pixels','result_foreground_pixels','raw_changed_to_background','elapsed_seconds')}))
        return report
    finally:
        cv2.setNumThreads(old_threads)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('shot', 'layers', 'cache', 'motion', 'out'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--frame', type=int, default=84)
    args = parser.parse_args()
    run(args.shot, args.layers, args.cache, args.motion, args.out, args.frame)
