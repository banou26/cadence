"""Recover background from observed frame samples, without filling or changing drawings."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

import extract
import reconstruct


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clear_counts(masks, spots, shape, columns):
    """Replay build_plate's whole-sample support without resampling any artwork."""
    result = np.full(shape, -1, np.int32)
    low, high = columns
    result[:, low:high] = 0
    for mask, spot in zip(masks, spots, strict=True):
        keep = (~mask).astype(np.float32)
        for start in range(low, high, reconstruct.BAND):
            stop = min(start + reconstruct.BAND, high)
            if not (spot[0] < stop and spot[0] + mask.shape[1] > start):
                continue
            mx, my = reconstruct.sample_map(spot, start, stop, 0, shape[0])
            whole = cv2.remap(keep, mx, my, cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0.) > .999
            result[:, start:stop] += whole
    return result


def corrected_mask(raw, clear, *, preserve_clear=False):
    require(raw.dtype == np.bool_ and clear.dtype == np.bool_ and raw.shape == clear.shape,
            'matching bool raw/clear masks required')
    result = cv2.dilate((raw & ~clear).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return result & ~clear if preserve_clear else result


def load_initial_cache(directory, expected_sha256, required_bindings, contested, old_clear, spots):
    directory = Path(directory).resolve()
    path = directory/'report.json'
    require(sha(path) == expected_sha256, 'initial cache report hash mismatch')
    report = json.loads(path.read_bytes())
    require(report['status'] == 'complete_actual_source_rejection_diagnostic'
            and report['initial_envelope_difference'] == 0, 'cache is not an exact initial replay')
    require(all(report['input_bindings'].get(name) == digest for name, digest in required_bindings.items()),
            'cache source/baseline/initial producer bindings differ')
    bindings = {str(path): expected_sha256}
    for name in ('initial-plate.png', 'initial-evidence.npz'):
        file = directory/name
        expected = report['output_bindings'].get(str(file))
        require(expected is not None and sha(file) == expected, f'cached {name} hash mismatch')
        bindings[str(file)] = expected
    initial = cv2.imread(str(directory/'initial-plate.png'), cv2.IMREAD_UNCHANGED)
    require(initial is not None and initial.dtype == np.uint16
            and initial.shape == (*contested.shape, 3), 'invalid initial RGB cache')
    with np.load(directory/'initial-evidence.npz', allow_pickle=False) as saved:
        seen, agree, trusted = saved['seen'], saved['agree'], saved['trusted']
        require(np.array_equal(saved['contested'], contested)
                and np.array_equal(saved['old_clear_seen'], old_clear)
                and np.array_equal(saved['spots'], spots), 'cache geometry/baseline evidence differs')
    require(seen.dtype == agree.dtype == np.int32 and seen.shape == agree.shape == contested.shape
            and np.all((seen >= 0) & (seen <= len(spots))) and np.all((agree >= 0) & (agree <= seen)),
            'invalid cached observation counts')
    expected_trust = ~contested | ((seen >= extract.WITNESSES) & (agree/np.maximum(seen, 1) < extract.CUT))
    require(trusted.dtype == np.bool_ and np.array_equal(trusted, expected_trust)
            and np.array_equal(extract.contested_of(seen, agree), contested), 'cached initial masks differ')
    return initial, seen, agree, trusted, bindings


def recover_pixels(plate, patch, contested, old_clear, new_clear, minimum):
    require(plate.dtype == np.uint16 and plate.ndim == 3 and plate.shape[2] == 4,
            '16-bit BGRA baseline required')
    require(patch.dtype == np.uint16 and patch.shape == (*plate.shape[:2], 3), 'invalid source sample patch')
    require(contested.dtype == np.bool_ and contested.shape == plate.shape[:2]
            and all(c.dtype == np.int32 and c.shape == contested.shape and np.all(c >= -1)
                    for c in (old_clear, new_clear)), 'invalid support evidence')
    require(type(minimum) is int and minimum > 0, 'positive integer observation threshold required')
    require(np.all(new_clear[contested] >= old_clear[contested]), 'corrected support lost original witnesses')
    accepted = contested & (old_clear < minimum) & (new_clear >= minimum)
    result = plate.copy()
    result[..., :3][accepted] = patch[accepted]
    result[..., 3][accepted] = 65535
    require(np.array_equal(result[~accepted], plate[~accepted]), 'unaccepted plate pixels changed')
    return result, accepted


def copy_with_plate(source, output, plate_relative, plate, bindings):
    require(not output.exists() and not output.is_symlink(), 'fresh output directory required')
    require(not output.resolve().is_relative_to(source.resolve()), 'output must be outside the baseline')
    require(all(sha(source/name) == digest for name, digest in bindings.items()), 'baseline changed before copy')
    shutil.copytree(source, output)
    require(cv2.imwrite(str(output/plate_relative), plate), 'could not write candidate plate')
    require(np.array_equal(cv2.imread(str(output/plate_relative), -1), plate), 'candidate plate did not round trip')
    require(all(sha(output/name) == digest for name, digest in bindings.items() if name != str(plate_relative)),
            'copied baseline metadata or artwork changed')


def run(shot, layers, output, *, preserve_clear=False, initial_cache=None, initial_cache_sha256=None):
    shot, layers, output = Path(shot).resolve(), Path(layers).resolve(), Path(output).absolute()
    require(not output.exists() and not output.is_symlink(), 'fresh output directory required')
    require(not output.resolve().is_relative_to(layers), 'output must be outside the baseline')
    require((initial_cache is None) == (initial_cache_sha256 is None), 'cache path and report SHA required together')
    require(all(not p.is_symlink() for p in layers.rglob('*')), 'baseline symlinks are not supported')
    baseline = {str(p.relative_to(layers)): sha(p) for p in sorted(layers.rglob('*')) if p.is_file()}
    require('background-recovery-evidence.npz' not in baseline, 'baseline is already a recovery candidate')
    frame_paths = sorted(shot.glob('f*.png'))
    sources = {str(p): sha(p) for p in frame_paths}
    producers = {str(Path(m.__file__).resolve()): sha(m.__file__) for m in (extract, reconstruct)}
    producers[str(Path(__file__).resolve())] = sha(__file__)
    manifest = json.loads((layers/'layers.json').read_bytes())
    require(len(frame_paths) == manifest['frames'] > 0 and shot.name == manifest['shot'], 'source shot differs')
    for path in frame_paths:
        with path.open('rb') as stream:
            header = stream.read(29)
        require(header[:8] == b'\x89PNG\r\n\x1a\n' and header[24:26] == bytes([16, 2]),
                f'16-bit RGB source PNG required: {path}')
    relative = Path(manifest['plate']['file'])
    require(not relative.is_absolute() and '..' not in relative.parts and str(relative) in baseline,
            'manifest plate must be inside baseline')
    plate = cv2.imread(str(layers/relative), cv2.IMREAD_UNCHANGED)
    require(plate is not None and plate.dtype == np.uint16 and plate.ndim == 3 and plate.shape[2] == 4,
            '16-bit BGRA baseline required')
    with np.load(layers/'plate-evidence.npz', allow_pickle=False) as evidence:
        contested, old_clear, spots = evidence['contested'], evidence['clear_seen'], evidence['spots']
    require(contested.dtype == np.bool_ and contested.shape == plate.shape[:2]
            and old_clear.dtype == np.int32 and old_clear.shape == contested.shape
            and np.all(old_clear >= -1), 'invalid baseline support evidence')
    require(spots.dtype == np.float64 and spots.shape == (len(frame_paths), 2) and np.isfinite(spots).all()
            and np.asarray(manifest['plate']['at']).shape == spots.shape
            and np.allclose(spots, manifest['plate']['at'], rtol=0., atol=.005001), 'camera evidence differs')
    columns = np.flatnonzero(contested.any(axis=0))
    require(columns.size > 0, 'no contested background to recover')
    band = int(columns[0]), int(columns[-1]) + 1
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    cache_bindings = {}
    try:
        _, frames = reconstruct.read_shot(shot)
        height, width = frames.shape[1:3]
        require([width, height] == manifest['size'], 'source dimensions differ')
        if initial_cache is None:
            print(f'{shot.name}: rebuilding initial plate from {len(frames)} source frames', flush=True)
            initial, seen = reconstruct.build_plate(frames, spots, shape=plate.shape[:2])
            reconstruct.patch_rim(frames, spots, initial, seen)
            seen, agree = reconstruct.agreement(frames, spots, initial)
            trusted = ~contested | ((seen >= extract.WITNESSES) & (agree / np.maximum(seen, 1) < extract.CUT))
        else:
            print(f'{shot.name}: using authenticated original-plate cache', flush=True)
            required = {**sources, **{str(layers/name): baseline[name]
                for name in ('layers.json', 'plate-evidence.npz', str(relative))},
                **{str(Path(m.__file__).resolve()): producers[str(Path(m.__file__).resolve())]
                   for m in (extract, reconstruct)}}
            initial, seen, agree, trusted, cache_bindings = load_initial_cache(
                initial_cache, initial_cache_sha256, required, contested, old_clear, spots)
        envelope_difference = int(np.count_nonzero(extract.contested_of(seen, agree) != contested))
        original_masks, corrected_masks, votes = [], [], []
        kernel = np.ones((3, 3), np.uint8)
        for index, (frame, spot) in enumerate(zip(frames, spots, strict=True)):
            here = reconstruct.view_of(contested.astype(np.float32)*255., *spot, height, width) > 127
            raw = np.zeros((height, width), bool)
            clear = raw.copy()
            if here.any():
                window = reconstruct.view_of(initial, *spot, height, width)
                near = reconstruct.view_of(trusted.astype(np.float32)*255., *spot, height, width) > 127
                _, _, raw = extract.split_frame(frame, window, here, near)
                clear = extract.local_background_clear(frame, window, here)
            original_masks.append(cv2.dilate(raw.astype(np.uint8), kernel).astype(bool))
            corrected_masks.append(corrected_mask(raw, clear, preserve_clear=preserve_clear))
            votes.append(dict(frame=index, original_raw_pixels=int(raw.sum()),
                              locally_cleared_raw_pixels=int((raw & clear).sum())))
            if index % 20 == 0 or index + 1 == len(frames):
                print(f'  local clear votes {index + 1}/{len(frames)}', flush=True)
        reproduced = clear_counts(original_masks, spots, plate.shape[:2], band)
        mismatch = int(np.count_nonzero(reproduced[contested] != old_clear[contested]))
        require(mismatch == 0, f'baseline clear-count replay failed at {mismatch} contested pixels; nothing published')
        print('  original clear counts reproduce exactly; rebuilding from corrected source support', flush=True)
        patch, corrected_clear = reconstruct.build_plate(frames, spots, masks=corrected_masks,
                                                         columns=band, shape=plate.shape[:2])
        corrected_clear[:, :band[0]] = corrected_clear[:, band[1]:] = -1
        candidate, accepted = recover_pixels(plate, patch, contested, old_clear, corrected_clear, extract.REVEALS)
    finally:
        cv2.setNumThreads(threads)
    require(all(sha(path) == digest for path, digest in {**sources, **producers, **cache_bindings}.items()),
            'source frames or producer changed during recovery')
    require(all(sha(layers/name) == digest for name, digest in baseline.items()), 'baseline changed during recovery')
    copy_with_plate(layers, output, relative, candidate, baseline)
    np.savez_compressed(output/'background-recovery-evidence.npz', contested=contested, spots=spots,
        original_clear_seen=old_clear, reproduced_clear_seen=reproduced, corrected_clear_seen=corrected_clear,
        accepted=accepted, added_clear_samples=corrected_clear-reproduced)
    report = dict(status='source_sample_background_recovery_candidate', shot=str(shot), baseline=str(layers),
        output=str(output.resolve()), frames=len(frame_paths), accepted_pixels=int(accepted.sum()),
        recovered_transparent_pixels=int((accepted & (plate[..., 3] == 0)).sum()),
        updated_low_confidence_opaque_pixels=int((accepted & (plate[..., 3] > 0)).sum()),
        remaining_transparent_pixels=int((candidate[..., 3] == 0).sum()),
        unchanged_unaccepted_pixels=int((~accepted).sum()), baseline_count_mismatches=mismatch,
        initial_envelope_difference=envelope_difference, minimum_clear_views=extract.REVEALS,
        acceptance='contested & (original_clear_seen < REVEALS) & (corrected_clear_seen >= REVEALS)',
        preserve_clear_after_dilation=preserve_clear,
        corrected_mask_rule='dilate(raw & ~clear) & ~clear' if preserve_clear else 'dilate(raw & ~clear)',
        initial_cache_bindings=cache_bindings,
        cache_scope='Reuses initial RGB and geometry only; pins original sources/baseline/extract/reconstruct. '
            'Historical recovery-runner binding is not required to equal this opt-in runner.',
        sampling='Existing build_plate selects the real resampled observation nearest the channelwise median.',
        limitation='Clear votes depend on inferred connected matching regions, not ground truth.',
        inpainting=False, synthesized_content=False, artwork_and_manifest_byte_identical=True,
        inherited_metadata='Copied scores/support reports describe the baseline. Original plate-evidence.npz '
            'is unchanged; candidate counts are in background-recovery-evidence.npz. Do not rerun mark_missing.',
        frame_votes=votes, source_bindings=sources, baseline_bindings=baseline, producer_bindings=producers,
        output_bindings={str(p.relative_to(output)): sha(p) for p in sorted(output.rglob('*')) if p.is_file()},
        runtime=dict(opencv=cv2.__version__, numpy=np.__version__))
    (output/'background-recovery-report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(f"  candidate: {report['accepted_pixels']} recovered pixels; {report['remaining_transparent_pixels']} remain transparent", flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, required=True)
    parser.add_argument('--layers', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--preserve-clear', action='store_true')
    parser.add_argument('--initial-cache', type=Path)
    parser.add_argument('--initial-cache-sha256')
    args = parser.parse_args()
    run(args.shot, args.layers, args.out, preserve_clear=args.preserve_clear,
        initial_cache=args.initial_cache, initial_cache_sha256=args.initial_cache_sha256)
