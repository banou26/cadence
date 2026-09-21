"""Native 8-bit display sheets for existing extract.py layers; originals unchanged.

All saved states, including unused states, are shown over a gray checkerboard.
Thumbnails preserve aspect ratio and composite straight alpha after resizing
premultiplied color. These are viewing aids, not inference or quality results.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from layer_files import state_paths
from result_paths import RESULT_ROOT, result_directory


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checkerboard(size):
    width, height = size
    yy, xx = np.indices((height, width))
    gray = np.where((xx//12 + yy//12) % 2, 208, 160).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=2)


def thumbnail(image, size=(320, 220)):
    """Return uint8 BGR; hidden RGB cannot bleed across a transparent edge."""
    require(isinstance(image, np.ndarray) and image.dtype in (np.uint8, np.uint16)
        and image.ndim == 3 and image.shape[2] in (3, 4) and min(image.shape[:2]) > 0,
        'nonempty uint8/uint16 BGR or BGRA image required')
    require(len(size) == 2 and all(type(v) is int and v > 0 for v in size), 'positive thumbnail size required')
    width, height = size
    ih, iw = image.shape[:2]
    scale = min(width/iw, height/ih, 1.)
    w, h = max(1, round(iw*scale)), max(1, round(ih*scale))
    maximum = float(np.iinfo(image.dtype).max)
    rgb = image[..., :3].astype(np.float32) * (255./maximum)
    alpha = image[..., 3].astype(np.float32)/maximum if image.shape[2] == 4 else np.ones((ih, iw), np.float32)
    color = cv2.resize(rgb*alpha[..., None], (w, h), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA)
    result = checkerboard(size)
    x, y = (width-w)//2, (height-h)//2
    patch = color + result[y:y+h, x:x+w].astype(np.float32)*(1-alpha[..., None])
    result[y:y+h, x:x+w] = np.clip(np.rint(patch), 0, 255).astype(np.uint8)
    return result


def run(source, output=None, *, columns=3):
    source = Path(source).resolve()
    manifest_path = source/'layers.json' if source.is_dir() else source
    root = manifest_path.parent
    output = result_directory(root, output)
    shared = output == root or (root == RESULT_ROOT and output == RESULT_ROOT/'aligned')
    require(shared or not output.is_relative_to(root),
        'output must be the source layer directory itself or outside it')
    require(type(columns) is int and 1 <= columns <= 6, 'columns must be an integer between1 and6')
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    sources = {str(manifest_path): hashlib.sha256(raw).hexdigest()}
    require(type(manifest['frames']) is int and manifest['frames'] > 0, 'positive original frame count required')
    layers, seen = [], set()
    for layer in manifest['layers']:
        lid, count = layer['layer'], layer['states']
        require(type(lid) is int and lid > 0 and lid not in seen
            and type(count) is int and count >= 0, 'unique layer IDs and nonnegative state counts required')
        seen.add(lid)
        paths = state_paths(root, layer)
        require(all(path.is_file() for path in paths), f'layer {lid}: saved PNG roster is incomplete')
        if 'files' not in layer:
            require(set((root/f'layer-{lid}').glob('state-*.png')) == set(paths),
                f'layer {lid}: saved PNG roster differs from declared states')
        uses, frames = Counter(), set()
        for placement in layer['placements']:
            frame, state = placement['frame'], placement['state']
            require(type(frame) is int and 0 <= frame < manifest['frames'] and frame not in frames
                and type(state) is int and 0 <= state < count, 'placement frame/state association differs')
            frames.add(frame)
            uses[state] += 1
        layers.append((lid, paths, uses))
    plate_name = 'sheets-background.png' if shared else 'background-plate.png'
    report_name = 'sheets-report.json' if shared else 'report.json'
    def sheet_name(lid):
        return f'sheets-layer-{lid:03d}.png' if shared else f'layer-{lid:03d}-states.png'
    declared = {manifest_path.resolve(), (root/manifest['plate']['file']).resolve(),
                *(path.resolve() for _, paths, _ in layers for path in paths)}
    for name in (plate_name, report_name, *(sheet_name(lid) for lid, _, _ in layers)):
        destination = output/name
        require(not destination.is_symlink() and destination.resolve() not in declared,
            'display output overlaps a source or follows a symlink')
    output.mkdir(parents=True, exist_ok=True)
    old_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    outputs, records = {}, []

    def read_image(path, channels):
        path = path.resolve(strict=True)
        require(path.is_relative_to(root), 'image path escapes source directory')
        encoded = path.read_bytes()
        image = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_UNCHANGED)
        allowed = (channels,) if isinstance(channels, int) else channels
        require(image is not None and image.dtype in (np.uint8, np.uint16)
            and image.ndim == 3 and image.shape[2] in allowed, f'invalid {allowed}-channel PNG: {path}')
        sources[str(path)] = hashlib.sha256(encoded).hexdigest()
        info = dict(path=str(path), sha256=sources[str(path)], width=image.shape[1], height=image.shape[0],
            dtype=str(image.dtype), channels=image.shape[2])
        if image.shape[2] == 4:
            a, maximum = image[..., 3], np.iinfo(image.dtype).max
            info.update(positive_alpha_pixels=int((a > 0).sum()), transparent_pixels=int((a == 0).sum()),
                fractional_alpha_pixels=int(((a > 0) & (a < maximum)).sum()))
        return image, info

    def save(name, image):
        path = output/name
        require(cv2.imwrite(str(path), image), 'failed to write display sheet')
        outputs[str(path)] = sha(path)
        return dict(path=str(path), sha256=outputs[str(path)], width=image.shape[1], height=image.shape[0], dtype='uint8')

    try:
        plate_path = Path(manifest['plate']['file'])
        require(not plate_path.is_absolute(), 'plate filename must be relative')
        plate, plate_source = read_image(root/plate_path, (3, 4))
        plate_output = save(plate_name, thumbnail(plate, (1280, 720)))
        del plate
        tw, th, label, header, gap = 320, 220, 26, 34, 10
        for lid, paths, uses in layers:
            cols = min(columns, max(1, len(paths)))
            rows = max(1, (len(paths)+cols-1)//cols)
            sheet = np.full((header+gap+rows*(th+label+gap), gap+cols*(tw+gap), 3), 38, np.uint8)
            cv2.putText(sheet, f'Layer {lid} | {len(paths)} saved states', (gap, 24),
                cv2.FONT_HERSHEY_SIMPLEX, .6, (235, 235, 235), 1, cv2.LINE_AA)
            states = []
            for sid, path in enumerate(paths):
                image, info = read_image(path, 4)
                x, y = gap+(sid % cols)*(tw+gap), header+gap+(sid//cols)*(th+label+gap)
                sheet[y:y+th, x:x+tw] = thumbnail(image, (tw, th))
                text = f'State {sid:03d} | uses {uses[sid]} | {image.shape[1]}x{image.shape[0]}'
                cv2.putText(sheet, text, (x, y+th+19), cv2.FONT_HERSHEY_SIMPLEX,
                    .43, (235, 235, 235), 1, cv2.LINE_AA)
                states.append(dict(state=sid, use_count=uses[sid], source=info))
            if not paths:
                cv2.putText(sheet, 'No saved states', (gap, header+36), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, (235, 235, 235), 1, cv2.LINE_AA)
            records.append(dict(layer=lid, states=states, sheet=save(sheet_name(lid), sheet)))
        require(all(sha(path) == digest for path, digest in sources.items()), 'source changed during display export')
        require(all(sha(path) == digest for path, digest in outputs.items()), 'display output changed during export')
        report = dict(status='complete_native_layer_display_sheets', shot=manifest['shot'],
            source_manifest=str(manifest_path), source_bindings=sources, output_bindings=outputs,
            plate=dict(source=plate_source, overview=plate_output), layers=records,
            state_count=sum(len(record['states']) for record in records),
            display_scope='8-bit aspect-preserving thumbnails over a gray checkerboard; original8/16-bit files unchanged',
            alpha='straight alpha; premultiplied color and alpha resized before checkerboard composition',
            inference=False, whole_clip_decoded=False, quality_claim=False, native_only=True,
            runtime=dict(opencv=cv2.__version__, numpy=np.__version__), utility_sha256=sha(__file__))
        with (output/report_name).open('w') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
        return report
    finally:
        cv2.setNumThreads(old_threads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='existing layer directory or layers.json')
    parser.add_argument('--out', type=Path, help='defaults to the layer folder; overwrites display files')
    parser.add_argument('--columns', type=int, default=3)
    args = parser.parse_args()
    run(args.source, args.out, columns=args.columns)


if __name__ == '__main__':
    main()
