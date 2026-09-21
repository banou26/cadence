"""Render a bound source-fringe hypothesis without modifying the current layers."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

from compare_layers import comparison_frame, digest, encode, manifest, metrics, picture, require, review_outputs, verify
from layer_files import state_paths
from plate_alpha import checkerboard, over_state, read_plate, sample_plate
from result_paths import RESULT_ROOT


def expand_mask(packed, shape):
    require(isinstance(shape, (list, tuple)) and len(shape) == 2
            and all(type(value) is int and value > 0 for value in shape), 'positive mask dimensions required')
    h, w = shape
    require(packed.dtype == np.uint8 and packed.shape == (h, (w+7)//8), 'packed mask shape differs')
    bits = np.unpackbits(packed, axis=-1)
    require(not bits[:, w:].any(), 'nonzero packed padding bits')
    return bits[:, :w].astype(bool)


def add_fringe(state, additions):
    require(state.dtype == np.uint16 and state.ndim == 3 and state.shape[2] == 4
            and additions.dtype == bool and additions.shape == state.shape[:2], 'source16 state and boolean mask required')
    require(np.all((state[..., 3] == 0) | (state[..., 3] == 65535))
            and not (additions & (state[..., 3] > 0)).any(), 'additions must be outside existing binary alpha')
    result = state.copy()
    result[..., 3][additions] = 65535
    return result


def run(shot, aligned=RESULT_ROOT/'aligned', output=RESULT_ROOT/'diagnostics', *, supported=False):
    shot, aligned, output = [Path(path).resolve() for path in (shot, aligned, output)]
    require(output.is_dir() and output != aligned, 'reuse separate existing diagnostics directory')
    scene, plate_path, _, placements, bindings = manifest(aligned)
    require(type(supported) is bool, 'supported mode must be boolean')
    stem = 'source-supported-outline' if supported else 'source-outline-context'
    output_stem = 'supported-outline' if supported else 'outline'
    report_path, archive_path = output/(stem+'.json'), output/(stem+'.npz')
    report = json.loads(report_path.read_bytes())
    expected = ('complete_unpromoted_source_supported_outline_control' if supported else
                'complete_unpromoted_source_outline_control')
    require(report['status'] == expected, 'completed outline diagnostic required')
    verify(report['input_bindings'])
    verify(report['output_bindings'])
    require(report['input_bindings'].get(str(aligned/'layers.json')) == bindings[str(aligned/'layers.json')],
            'outline control belongs to different current layers')
    bindings.update(report['input_bindings'])
    bindings.update({str(path): digest(path) for path in (report_path, archive_path)})
    for name in ('review_source_outline.py', 'test_review_source_outline.py', 'compare_layers.py',
                 'layer_files.py', 'plate_alpha.py', 'support_diagnostic.py', 'result_paths.py'):
        path = Path(__file__).with_name(name).resolve()
        bindings[str(path)] = digest(path)
    count = scene['frames']
    originals = [shot/f'f{index:05d}.png' for index in range(count)]
    require(scene['shot'] == shot.name and sorted(shot.glob('f*.png')) == originals,
            'matching complete source frame roster required')
    bindings.update({str(path): digest(path) for path in originals})
    rows = {(row['layer'], row['state']): row for row in report['states']}
    require(len(rows) == len(report['states']) == sum(layer['states'] for layer in scene['layers']),
            'unique full state roster required')
    masks = {}
    with np.load(archive_path, allow_pickle=False) as archive:
        for layer in scene['layers']:
            for index, path in enumerate(state_paths(aligned, layer)):
                row = rows[layer['layer'], index]
                accepted = expand_mask(archive[row['masks']['accepted']], row['shape'])
                proposed = expand_mask(archive[row['masks']['proposed']], row['shape'])
                require(not (accepted & ~proposed).any() and int(accepted.sum()) == row['accepted_pixels'],
                        'accepted mask differs from recorded proposal/count')
                masks[str(path)] = accepted
    movie_name, report_name, worst_name = [output_stem+suffix for suffix in
                                         ('-comparison.mp4', '-comparison-report.json', '-worst-regression.png')]
    names = [movie_name, report_name, worst_name]
    candidate_plate = output/'source-edge-context-plate.png' if supported else plate_path
    if supported:
        require(report['input_bindings'].get(str(candidate_plate)) == digest(candidate_plate),
                'supported outline and candidate plate binding differ')
        bindings[str(candidate_plate)] = digest(candidate_plate)
    outputs = review_outputs(output, names, bindings)
    verify(bindings)
    outputs[report_name].unlink(missing_ok=True)
    plate, alpha = read_plate(plate_path)
    fresh_plate, fresh_alpha = read_plate(candidate_plate)
    require(plate.shape == fresh_plate.shape and alpha.shape == fresh_alpha.shape,
            'same atlas geometry required for supported outline review')
    width, height = scene['size']
    before_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    cache = lru_cache(maxsize=8)(lambda path: picture(path, 4))
    frame_rows, worst = [], {}

    def frames():
        for index, path in enumerate(originals):
            original = picture(path, 3).astype(np.float32)/257
            require(original.shape == (height, width, 3), 'source frame dimensions differ')
            color, opacity = sample_plate(plate, alpha, *scene['plate']['at'][index], height, width)
            if supported:
                new_color, new_opacity = sample_plate(fresh_plate, fresh_alpha,
                                                      *scene['plate']['at'][index], height, width)
            else:
                new_color, new_opacity = color.copy(), opacity.copy()
            for state_path, x, y in placements.get(index, []):
                state = cache(state_path)
                over_state(color, opacity, state, x, y)
                over_state(new_color, new_opacity, add_fringe(state, masks[str(state_path)]), x, y)
            row = metrics(original, color, new_color, opacity, new_opacity)
            frame_rows.append(dict(frame=index, **row))
            rank = (row['new_bad_over30'], row['new_bad_over10'], row['positive_error_increase_sum'])
            if not worst or rank > tuple(worst['rank']):
                images = [original, checkerboard(color, opacity), checkerboard(new_color, new_opacity)]
                require(cv2.imwrite(str(outputs[worst_name]), comparison_frame(images,
                    width, exact_height=height, labels=('ORIGINAL', 'CURRENT',
                                                       'PLATE + SUPPORTED EDGE' if supported else 'FRINGE CONTROL'))),
                    'could not write regression review')
                worst.update(frame=index, rank=list(rank))
            print(f'outline review: {index+1}/{count}', flush=True)
            yield comparison_frame([original, checkerboard(new_color, new_opacity)], width,
                exact_height=height, labels=('ORIGINAL', 'EXPERIMENTAL PLATE + SUPPORTED EDGES' if supported
                                            else 'UNPROMOTED FRINGE CONTROL'))

    try:
        movie = encode(outputs[movie_name], frames(), (height+32, width*2, 3), count)
        verify(bindings)
        totals = {name: sum(row[name] for row in frame_rows) for name in
                  ('compared_pixels', 'new_bad_over30', 'new_bad_over10', 'healed_over30', 'healed_over10',
                   'newly_observed_pixels', 'newly_observed_over30', 'newly_observed_over10',
                   'newly_unknown_pixels', 'changed_composite_pixels', 'positive_error_increase_sum')}
        result = dict(status='complete_unpromoted_source_outline_review', supported=supported,
            frames=frame_rows, totals=totals,
            worst=worst, movie=movie, input_bindings=bindings,
            output_bindings={str(path): digest(path) for name, path in outputs.items()
                             if name != report_name},
            scope=dict(current_candidate_changed=False, plate_changed=supported, sprite_rgb_changed=False,
                       placements_changed=False, selection_by_review=False, retimed=False,
                       physical_matte=False, artifact_free_claim=False))
        outputs[report_name].write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        return result
    finally:
        cache.cache_clear()
        cv2.setNumThreads(before_threads)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=Path(__file__).resolve().parents[1]/'work/shots/market-pan')
    parser.add_argument('--aligned', type=Path, default=RESULT_ROOT/'aligned')
    parser.add_argument('--out', type=Path, default=RESULT_ROOT/'diagnostics')
    parser.add_argument('--supported', action='store_true', help='review observed-plate repair with supported edge additions')
    args = parser.parse_args()
    print(json.dumps(run(args.shot, args.aligned, args.out, supported=args.supported)['totals']))
