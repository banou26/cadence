"""Private source-only foreground veto experiment; never modifies the input extraction."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

import extract
import reconstruct
import recover_background


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def attached_mismatches(raw, here, trusted, matches):
    """Keep only nonmatching interior components that touch existing raw foreground."""
    arrays = (raw, here, trusted, matches)
    require(raw.ndim == 2 and raw.size > 0 and all(
        a.dtype == np.bool_ and a.shape == raw.shape for a in arrays), 'equal nonempty bool masks required')
    require(not (raw & ~here).any(), 'raw foreground outside contested region')
    candidates = here & trusted & ~matches & ~raw
    count, labels = cv2.connectedComponents((raw | candidates).astype(np.uint8), connectivity=8)
    touches = np.zeros(count, bool)
    touches[np.unique(labels[raw])] = True
    touches[0] = False
    added = candidates & touches[labels]
    return raw | added, added, candidates


def repair_frame(frame, window, raw, here, trusted):
    require(frame.dtype == np.uint16 and frame.shape == (*raw.shape, 3)
            and window.shape == frame.shape and np.isfinite(window).all(), 'invalid original/plate sample')
    matches = np.abs(window - frame.astype(np.float32)).max(axis=2) / 257 <= reconstruct.tolerance_of(window)
    corrected, added, candidates = attached_mismatches(raw, here, trusted, matches)
    return extract.cleaned(corrected, here), corrected, added, candidates


def run(shot, baseline, archive, initial_cache, mask_cache, output, *,
        mask_report_sha256, initial_report_sha256, write_layers=False):
    shot, baseline, archive, initial_cache, mask_cache = [Path(p).resolve()
        for p in (shot, baseline, archive, initial_cache, mask_cache)]
    output = Path(output).absolute()
    require(not output.exists() and not output.is_symlink(), 'fresh private output required')
    require(all(not output.resolve().is_relative_to(p) for p in (shot, baseline, archive, initial_cache, mask_cache)),
            'output must be outside all inputs')
    report_path = mask_cache / 'final-observations-report.json'
    require(sha(report_path) == mask_report_sha256, 'final split report hash mismatch')
    cache_report = json.loads(report_path.read_text())
    require(cache_report['status'] == 'final_split_observation_consistency_trial', 'wrong cached split')
    manifest = json.loads((baseline / 'layers.json').read_text())
    sources = sorted(shot.glob('f*.png'))
    require(shot.name == manifest['shot'] and len(sources) == manifest['frames'] == cache_report['frames'],
            'source roster differs')
    bindings = {str(p): sha(p) for p in sources}
    require(bindings == cache_report['source_bindings'], 'cached split sources differ')
    plate_name = manifest['plate']['file']
    require(plate_name == 'layer-0-plate.png', 'unsupported plate association')
    declared = {'layers.json', plate_name, 'plate-evidence.npz'}
    declared.update(f'layer-{layer["layer"]}/state-{p["state"]:03d}.png'
                    for layer in manifest['layers'] for p in layer['placements'])
    for name in sorted(declared):
        path = baseline / name
        digest = sha(path)
        require(cache_report['baseline_bindings'].get(name) == digest, f'baseline changed: {name}')
        bindings[str(path)] = digest
    for module in (extract, reconstruct):
        path = Path(module.__file__).resolve()
        require(cache_report['producer_bindings'].get(str(path)) == sha(path), 'cached numerical producer changed')
        bindings[str(path)] = sha(path)
    archive_plate = archive / plate_name
    require(sha(archive_plate) == cache_report['archived_bindings'].get(plate_name), 'final opaque plate changed')
    bindings[str(archive_plate)] = sha(archive_plate)
    bindings[str(report_path)] = mask_report_sha256
    mask_path = mask_cache / 'final-split-masks.npz'
    require(sha(mask_path) == cache_report['output_bindings'].get(mask_path.name), 'cached masks changed')
    bindings[str(mask_path)] = sha(mask_path)
    with np.load(baseline / 'plate-evidence.npz', allow_pickle=False) as saved:
        contested, old_clear, spots, recovered = [saved[k] for k in ('contested', 'clear_seen', 'spots', 'recovered')]
    require(np.array_equal(recovered, contested & (old_clear >= extract.REVEALS)), 'invalid recovered mask')
    required = {str(p): bindings[str(p)] for p in sources}
    required.update({str(baseline / name): bindings[str(baseline / name)]
                     for name in ('layers.json', plate_name, 'plate-evidence.npz')})
    required.update({str(Path(m.__file__).resolve()): bindings[str(Path(m.__file__).resolve())]
                     for m in (extract, reconstruct)})
    _, _, _, trusted, cache_bindings = recover_background.load_initial_cache(
        initial_cache, initial_report_sha256, required, contested, old_clear, spots)
    trusted |= recovered
    bindings.update(cache_bindings)
    bindings.update({str(Path(m.__file__).resolve()): sha(m.__file__) for m in (recover_background,)})
    bindings[str(Path(__file__).resolve())] = sha(__file__)
    plate = cv2.imread(str(archive_plate), cv2.IMREAD_UNCHANGED)
    require(plate is not None and plate.dtype == np.uint16 and plate.shape[:2] == contested.shape
            and plate.shape[2] in (3, 4), 'invalid archived final plate')
    require(plate.shape[2] == 3 or np.all(plate[..., 3] == 65535), 'archived plate is not opaque')
    plate = plate[..., :3]
    with np.load(mask_path, allow_pickle=False) as saved:
        raw_packed, old_packed, shape = saved['raw'], saved['cleaned'], tuple(saved['shape'])
    width, height = manifest['size']
    require(shape == (len(sources), height, width) and raw_packed.dtype == old_packed.dtype == np.uint8
            and raw_packed.shape == old_packed.shape == (len(sources), height, (width + 7) // 8), 'invalid cached masks')
    require(np.allclose(spots, manifest['plate']['at'], rtol=0, atol=.005001), 'camera poses differ')
    rows, marks, corrected_packed, added_packed, boxes = [], [], [], [], []
    cv2.setNumThreads(1)
    for index, source in enumerate(sources):
        frame = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
        raw = np.unpackbits(raw_packed[index], axis=-1)[:, :width].astype(bool)
        old = np.unpackbits(old_packed[index], axis=-1)[:, :width].astype(bool)
        cached_row = cache_report['mask_rows'][index]
        require(cached_row['frame'] == index and hashlib.sha256(raw.tobytes()).hexdigest() == cached_row['raw_sha256']
                and hashlib.sha256(old.tobytes()).hexdigest() == cached_row['cleaned_sha256'], 'mask row/hash mismatch')
        require(np.array_equal(extract.cleaned(raw, reconstruct.view_of(contested.astype(np.float32)*255,
            *spots[index], height, width) > 127), old), 'cached cleanup differs')
        here = reconstruct.view_of(contested.astype(np.float32)*255, *spots[index], height, width) > 127
        near = reconstruct.view_of(trusted.astype(np.float32)*255, *spots[index], height, width) > 127
        window = reconstruct.view_of(plate, *spots[index], height, width)
        mark, corrected, added, candidates = repair_frame(frame, window, raw, here, near)
        require(not (old & ~mark).any(), 'additive foreground repair removed previous cleaned foreground')
        marks.append(mark)
        corrected_packed.append(np.packbits(corrected, axis=-1))
        added_packed.append(np.packbits(added, axis=-1))
        boxes.append(extract.boxes_of(here, extract.PAD, (height, width)))
        rows.append(dict(frame=index, original_raw_pixels=int(raw.sum()), original_cleaned_pixels=int(old.sum()),
            mismatch_candidate_pixels=int(candidates.sum()), attached_raw_added_pixels=int(added.sum()),
            detached_candidate_pixels=int((candidates & ~added).sum()), cleaned_added_pixels=int((mark & ~old).sum())))
        if index % 20 == 0 or index + 1 == len(sources):
            print(f'foreground masks {index + 1}/{len(sources)}: {rows[-1]}', flush=True)
    require(all(sha(p) == digest for p, digest in bindings.items()), 'input changed before output')
    output.mkdir(parents=True)
    layer_summary = None
    if write_layers:
        _, frames = reconstruct.read_shot(shot)
        layers = extract.layers_from(frames, spots, marks, boxes)
        extract.write_out(output / 'layers', shot, frames, spots, plate, layers)
        shutil.copyfile(baseline / plate_name, output / 'layers' / plate_name)
        shutil.copyfile(baseline / 'plate-evidence.npz', output / 'layers/plate-evidence.npz')
        require(sha(output / 'layers' / plate_name) == bindings[str(baseline / plate_name)], 'baseline plate changed')
        rendered_manifest = json.loads((output / 'layers/layers.json').read_text())
        layer_summary = dict(layers=len(layers), states=sum(l['states'] for l in rendered_manifest['layers']),
                             placements=sum(len(l['placements']) for l in rendered_manifest['layers']))
    np.savez_compressed(output / 'foreground-masks.npz', raw=np.stack(corrected_packed),
        added=np.stack(added_packed), cleaned=np.stack([np.packbits(m, axis=-1) for m in marks]), shape=np.array(shape))
    require(all(sha(p) == digest for p, digest in bindings.items()), 'input changed during extraction')
    totals = {name: sum(row[name] for row in rows) for name in rows[0] if name != 'frame'}
    report = dict(status='private_source_only_foreground_repair', frames=len(sources), counts=totals,
        frame_rows=rows, layer_summary=layer_summary, baseline_plate_byte_identical=bool(write_layers),
        drawing_holds_retested=bool(write_layers), holds_inherited_without_retesting=False,
        rule='8-connected components of raw | (here & trusted & ~matches), retaining only components touching raw',
        matching_tolerance='unchanged reconstruct.tolerance_of(final archived opaque plate)',
        cleanup='unchanged extract.cleaned', region_of_interest_selection=False,
        recomposition_scores_used=False, independent_visibility_certification=False,
        scope='Additive source-only mask trial. Existing trust is heuristic, not guaranteed clean background. '
              'No plate recovery, hold guarantees, pixel-perfect claim, or stable publication.',
        input_bindings=bindings, output_bindings={str(p.relative_to(output)): sha(p)
            for p in output.rglob('*') if p.is_file()})
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(counts=totals, layer_summary=layer_summary)), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('shot', 'baseline', 'archive', 'initial-cache', 'mask-cache', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--mask-report-sha256', required=True)
    parser.add_argument('--initial-report-sha256', required=True)
    parser.add_argument('--write-layers', action='store_true')
    args = parser.parse_args()
    run(args.shot, args.baseline, args.archive, args.initial_cache, args.mask_cache, args.out,
        mask_report_sha256=args.mask_report_sha256, initial_report_sha256=args.initial_report_sha256,
        write_layers=args.write_layers)


if __name__ == '__main__':
    main()
