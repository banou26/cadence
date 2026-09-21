"""Test semantic foreground protection in place of the fragmented flat-region guard."""
import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

from compare_layers import digest, require, verify
from motion_background import observed_median_sample
from reconstruct import sample_map, take


def anchored_support(counts, moving, veto, successful, here, whole, minimum=300):
    """A semantic non-detection is never a background vote, including failed components."""
    graph = (counts >= 2) & ~moving & ~veto & whole & (~here | successful)
    number, regions = cv2.connectedComponents(graph.astype(np.uint8), connectivity=4)
    sizes = np.bincount(regions.ravel(), minlength=number)
    outside = np.bincount(regions.ravel(), weights=(~here).ravel(), minlength=number)
    anchored = (outside >= minimum) & (outside >= .25*np.maximum(sizes, 1))
    anchored[0] = False
    return anchored[regions] & here & successful


def run(shot, layers, motion, semantic, output):
    cv2.setNumThreads(1)
    shot, layers, motion, semantic, output = [Path(p).resolve() for p in (shot, layers, motion, semantic, output)]
    require(not output.exists() and all(not output.is_relative_to(p) for p in (shot, layers, motion, semantic)),
            'fresh private output outside inputs required')
    motion_report = json.loads((motion/'report.json').read_bytes())
    semantic_report = json.loads((semantic/'report.json').read_bytes())
    require(digest(motion/'evidence.npz') == motion_report['output_bindings']['evidence.npz'],
            'motion evidence changed')
    require(semantic_report['status'] == 'private_semantic_veto_background_candidate', 'incomplete semantic run')
    baseline = {str(p.relative_to(layers)): digest(p) for p in layers.rglob('*') if p.is_file()}
    require(baseline == semantic_report['baseline_bindings'], 'baseline differs from semantic run')
    scene = json.loads((layers/'layers.json').read_bytes())
    plate = cv2.imread(str(layers/scene['plate']['file']), -1)
    with np.load(layers/'plate-evidence.npz', allow_pickle=False) as data:
        here, spots = data['contested'], data['spots']
    require(plate is not None and plate.dtype == np.uint16 and plate.shape == (*here.shape, 4), 'invalid BGRA plate')
    require(np.allclose(spots, scene['plate']['at'], rtol=0, atol=.005001), 'camera differs')
    with np.load(motion/'evidence.npz', allow_pickle=False) as data:
        targets = data['target_frames']
        counts, moving = data['donor_stationary_counts'], data['moving_veto']
    require(targets.tolist() == semantic_report['targets'] and counts.shape == moving.shape == (len(targets), *here.shape),
            'motion and semantic rosters differ')
    bindings = {str(p): digest(p) for p in [motion/'report.json', motion/'evidence.npz', semantic/'report.json',
        Path(__file__), Path(__file__).with_name('motion_background.py'), Path(__file__).with_name('reconstruct.py'),
        Path(__file__).with_name('compare_layers.py'), Path(__file__).with_name('plate_alpha.py')]}
    masks, rows = [], []
    for slot, index in enumerate(targets):
        path = semantic/'frames'/f'frame-{int(index):03d}.npz'
        require(digest(path) == semantic_report['output_bindings'][str(path.relative_to(semantic))], 'semantic mask changed')
        bindings[str(path)] = digest(path)
        with np.load(path, allow_pickle=False) as data:
            veto, successful, whole = [data[k] for k in
                ('world_semantic_veto', 'successful_world_components', 'whole_source_support')]
        clear = anchored_support(counts[slot], moving[slot], veto, successful, here, whole)
        masks.append(clear)
        rows.append(dict(frame=int(index), missing_clear=int((clear & (plate[..., 3] == 0)).sum())))
    counts = np.count_nonzero(masks, axis=0).astype(np.int16)
    accepted = here & (plate[..., 3] == 0) & (counts >= 10)
    samples = []
    for index in targets:
        source = shot/f'f{int(index):05d}.png'
        require(digest(source) == semantic_report['input_bindings'][str(source)]
                == motion_report['input_bindings'][str(source)], 'original source changed')
        bindings[str(source)] = digest(source)
        frame = cv2.imread(str(source), -1)
        require(frame is not None and frame.dtype == np.uint16 and frame.shape == (scene['size'][1], scene['size'][0], 3),
                'invalid original')
        sample, _ = take(frame, *sample_map(spots[index], 0, here.shape[1], 0, here.shape[0]))
        samples.append(sample[accepted])
    pixels, indices, spread = observed_median_sample(samples, [m[accepted] for m in masks], targets)
    candidate, chosen = plate.copy(), np.full(here.shape, -1, np.int16)
    candidate[..., :3][accepted], candidate[..., 3][accepted], chosen[accepted] = pixels, 65535, indices
    verify(bindings)
    require(all(digest(layers/name) == sha for name, sha in baseline.items()), 'baseline changed')
    output.mkdir()
    shutil.copytree(layers, output/'layers')
    require(cv2.imwrite(str(output/'layers'/scene['plate']['file']), candidate), 'candidate save failed')
    require(all(digest(output/'layers'/name) == sha for name, sha in baseline.items() if name != scene['plate']['file']),
            'artwork or placement changed')
    np.savez_compressed(output/'evidence.npz', target_frames=targets, target_clear=masks,
        distinct_target_counts=counts, accepted=accepted, chosen_source_frame=chosen)
    report = dict(status='private_semantic_contour_replacement', accepted_pixels=int(accepted.sum()),
        remaining_transparent_pixels=int((candidate[..., 3] == 0).sum()), frames=rows,
        minimum_distinct_originals=10, eligible_max_deviation_codes=spread,
        rule='2 stationary donors, any-motion veto, filled semantic foreground veto plus3px; '
             'failed components refuse recovery; source-support graph connects to300 exterior pixels with25%outside share.',
        source_rule='One eligible original sample nearest the channelwise median; no averaging or flow-warped RGB.',
        artwork_and_manifest_unchanged=True, candidate_only=True, quality_claim=False,
        semantic_absence_is_background=False, inpainting=False,
        unaccepted_rgba_unchanged=bool(np.array_equal(candidate[~accepted], plate[~accepted])),
        inherited_metadata='Copied baseline reports/previews are historical; use this evidence for candidate support.',
        input_bindings=bindings, baseline_bindings=baseline,
        output_bindings={str(p.relative_to(output)): digest(p) for p in output.rglob('*') if p.is_file()})
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k: report[k] for k in ('accepted_pixels', 'remaining_transparent_pixels', 'eligible_max_deviation_codes')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('shot', 'layers', 'motion', 'semantic', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.shot, args.layers, args.motion, args.semantic, args.out)
