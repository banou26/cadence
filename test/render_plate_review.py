"""Native 24fps original/background-only review; checkerboard means missing plate data."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from compare_layers import comparison_frame, digest, encode, integer, manifest_path, picture, require, review_outputs, verify
from layer_files import state_paths
from plate_alpha import checkerboard, read_plate, sample_plate
from result_paths import RESULT_ROOT, result_directory


def run(shot, layers, output=None, *, panel_width=960, manifest_name='layers.json'):
    output = result_directory(layers, output)
    shot, layers, output = [Path(p).resolve() for p in (shot, layers, output)]
    require(output in (layers, layers/'review') or (layers == RESULT_ROOT and output == RESULT_ROOT/'aligned')
            or all(not output.is_relative_to(p) for p in (shot, layers)),
            'output must be outside inputs or the layer directory')
    require(type(panel_width) is int and panel_width >= 64 and panel_width % 2 == 0,
            'even panel width >=64 required')
    manifest = manifest_path(layers, manifest_name)
    raw = manifest.read_bytes()
    scene = json.loads(raw)
    count = integer(scene['frames'], 1)
    width, height = [integer(value, 1) for value in scene['size']]
    require(scene['shot'] == shot.name, 'source shot differs from manifest')
    spots = np.asarray(scene['plate']['at'], np.float64)
    require(spots.shape == (count, 2) and np.isfinite(spots).all(), 'invalid camera poses')
    plate_path = (layers/scene['plate']['file']).resolve()
    require(plate_path.parent == layers, 'plate must be inside its layer directory')
    sources = sorted(shot.glob('f*.png'))
    require([p.name for p in sources] == [f'f{i:05d}.png' for i in range(count)], 'original frame roster differs')
    bindings = {str(manifest): hashlib.sha256(raw).hexdigest(), str(plate_path): digest(plate_path),
                **{str(p): digest(p) for p in sources}}
    for name in ('render_plate_review.py', 'test_render_plate_review.py', 'compare_layers.py',
                 'plate_alpha.py', 'support_diagnostic.py', 'reconstruct.py', 'layer_files.py', 'result_paths.py'):
        path = Path(__file__).with_name(name).resolve()
        bindings[str(path)] = digest(path)
    artwork_paths = [path for layer in scene['layers'] for path in state_paths(layers, layer)]
    owned = review_outputs(output, ('background.mp4', 'background-overview.png', 'background-report.json'),
                           [*bindings, *artwork_paths])
    verify(bindings)
    plate, opacity = read_plate(plate_path)
    output.mkdir(parents=True, exist_ok=True)
    owned['background-report.json'].unlink(missing_ok=True)
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    rows, labels = [], ('ORIGINAL', 'BACKGROUND ONLY')

    def frames():
        for index, path in enumerate(sources):
            original = picture(path, 3).astype(np.float32)/np.float32(257)
            require(original.shape == (height, width, 3), 'original shape differs from manifest')
            color, alpha = sample_plate(plate, opacity, *spots[index], height, width)
            rows.append(dict(frame=index, pixels=height*width, unknown_pixels=int((alpha < 1).sum()),
                             transparent_pixels=int((alpha == 0).sum())))
            if index % 20 == 0 or index+1 == count:
                print(f'{shot.name}: background-only {index+1}/{count}', flush=True)
            yield comparison_frame([original, checkerboard(color, alpha)], panel_width, labels=labels)

    try:
        overview = output/'background-overview.png'
        require(cv2.imwrite(str(overview), comparison_frame([checkerboard(plate, opacity)],
            min(1600, plate.shape[1]), labels=('BACKGROUND ONLY',))), 'failed to write background overview')
        outputs = {str(overview): digest(overview)}
        shape = (max(2, 2*round(height*panel_width/width/2))+32, panel_width*2, 3)
        movie = encode(owned['background.mp4'], frames(), shape, count)
        require(len(rows) == count and sorted(shot.glob('f*.png')) == sources, 'original sequence changed or incomplete')
        verify(bindings)
        outputs[movie['path']] = digest(movie['path'])
        verify(outputs)
        report = dict(status='complete_native_background_only_review', shot=str(shot), layers=str(layers),
            manifest=str(manifest),
            frame_count=count, source_size=[width, height], frames=rows, labels=list(labels),
            movie=movie, overview=str(overview), input_bindings=bindings, output_bindings=outputs,
            scope=dict(native_only=True, fps=24, retimed=False, saved_sprites_read=False,
                inference=False, quality_claim=False, truth_used=False,
                sampling='manifest-rounded poses; premultiplied bilinear RGB/alpha, zero exterior coverage',
                alpha='exported plate opacity, not verified background separation; checkerboard is display only',
                display='8-bit PNG and lossy H.264, aspect-preserving resized panels; all originals retained'),
            runtime=dict(opencv=cv2.__version__, numpy=np.__version__))
        with owned['background-report.json'].open('w') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
        return report
    finally:
        cv2.setNumThreads(threads)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, required=True)
    parser.add_argument('--layers', type=Path, default=Path(__file__).resolve().parent/'out/layers-market-pan')
    parser.add_argument('--manifest', default='layers.json', help='JSON filename inside --layers')
    parser.add_argument('--out', type=Path, help='reuse this directory; defaults to --layers')
    parser.add_argument('--panel-width', type=int, default=960)
    args = parser.parse_args()
    run(args.shot, args.layers, args.out, panel_width=args.panel_width, manifest_name=args.manifest)
