"""Compare first-relearn clear counts with the unchanged final extraction split."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

import extract
import reconstruct
import recover_background

ROOT = Path(__file__).resolve().parents[1]
SHOT = ROOT/'work/shots/market-pan'
ARCHIVE = ROOT/'test/out/claude-market-plate-v1/baseline'
BASELINE = ROOT/'test/out/layers-market-pan'
OUTPUT = ROOT/'test/out/.market-final-observations'
CACHE = ROOT/'test/out/.market-rejection-diagnostic'
CACHE_SHA = 'de8e3157e224051246aeceb975552f13af9a9457d4a71b792aacbdfcb606e4a5'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run():
    cv2.setNumThreads(1)
    require(not OUTPUT.exists(), 'fresh output required')
    require(extract.ROUNDS == 2, 'this diagnostic reproduces the existing two-split pipeline only')
    baseline = {str(p.relative_to(BASELINE)): sha(p) for p in BASELINE.rglob('*') if p.is_file()}
    archived = {str(p.relative_to(ARCHIVE)): sha(p) for p in ARCHIVE.rglob('*') if p.is_file()}
    source_files = sorted(SHOT.glob('f*.png'))
    sources = {str(p): sha(p) for p in source_files}
    producers = {str(Path(m.__file__).resolve()): sha(m.__file__)
                 for m in (extract, reconstruct, recover_background)}
    producers[str(Path(__file__).resolve())] = sha(__file__)
    manifest = json.loads((BASELINE/'layers.json').read_text())
    plate_relative = Path(manifest['plate']['file'])
    require(not plate_relative.is_absolute() and '..' not in plate_relative.parts, 'invalid plate path')
    require(all(baseline.get(name) == digest for name, digest in archived.items()
                if name != str(plate_relative)), 'archived/stable artwork or evidence differ')
    final_plate = cv2.imread(str(ARCHIVE/plate_relative), cv2.IMREAD_UNCHANGED)
    require(final_plate is not None and final_plate.dtype == np.uint16 and final_plate.ndim == 3
            and final_plate.shape[2] in (3, 4), 'archived uint16 plate required')
    if final_plate.shape[2] == 4:
        require(np.all(final_plate[..., 3] == 65535), 'archive lost opaque background RGB')
    final_plate = final_plate[..., :3].copy()
    baseline_plate = cv2.imread(str(BASELINE/plate_relative), cv2.IMREAD_UNCHANGED)
    require(baseline_plate.shape == (*final_plate.shape[:2], 4), 'transparent baseline required')
    with np.load(BASELINE/'plate-evidence.npz', allow_pickle=False) as data:
        contested, old_clear, spots, recovered = [data[n] for n in
                                                ('contested', 'clear_seen', 'spots', 'recovered')]
    require(contested.shape == final_plate.shape[:2] and recovered.dtype == bool
            and recovered.shape == contested.shape, 'invalid recovered evidence')
    require(np.array_equal(recovered, contested & (old_clear >= extract.REVEALS)),
            'recovered map is not the first-relearn acceptance')
    require(len(source_files) == manifest['frames'] == len(spots)
            and np.allclose(manifest['plate']['at'], spots, rtol=0, atol=.005001), 'frame/pose mismatch')
    required = {**sources, **{str(BASELINE/name): baseline[name]
        for name in ('layers.json', 'plate-evidence.npz', str(plate_relative))},
        **{str(Path(m.__file__).resolve()): producers[str(Path(m.__file__).resolve())]
           for m in (extract, reconstruct)}}
    _, seen, agree, original_trusted, cache_bindings = recover_background.load_initial_cache(
        CACHE, CACHE_SHA, required, contested, old_clear, spots)
    trusted = original_trusted | recovered
    _, frames = reconstruct.read_shot(SHOT)
    height, width = frames.shape[1:3]
    require([width, height] == manifest['size'], 'source dimensions differ')
    columns = np.flatnonzero(contested.any(axis=0))
    band = int(columns[0]), int(columns[-1])+1
    kernel = np.ones((3, 3), np.uint8)
    masks, packed_raw, packed_marks, rows = [], [], [], []
    print('replaying final split of117 originals against archived finalopaque plate', flush=True)
    for index, (frame, spot) in enumerate(zip(frames, spots, strict=True)):
        here = reconstruct.view_of(contested.astype(np.float32)*255, *spot, height, width) > 127
        box = extract.boxes_of(here, extract.PAD, (height, width))
        if box is None:
            raw = mark = np.zeros((height, width), bool)
        else:
            window = reconstruct.view_of(final_plate, *spot, height, width)
            near = reconstruct.view_of(trusted.astype(np.float32)*255, *spot, height, width) > 127
            mark, _, raw = extract.split_frame(frame, window, here, near)
        masks.append(cv2.dilate(raw.astype(np.uint8), kernel).astype(bool))
        packed_raw.append(np.packbits(raw, axis=-1))
        packed_marks.append(np.packbits(mark, axis=-1))
        rows.append({'frame': index, 'raw_foreground_pixels': int(raw.sum()),
                     'cleaned_foreground_pixels': int(mark.sum()),
                     'raw_sha256': hashlib.sha256(raw.tobytes()).hexdigest(),
                     'cleaned_sha256': hashlib.sha256(mark.tobytes()).hexdigest()})
        if index % 20 == 0 or index == len(frames)-1:
            print(f'  final split {index+1}/{len(frames)}', flush=True)
    print('collecting actual-source observations from final raw verdicts', flush=True)
    patch, final_counts = reconstruct.build_plate(frames, spots, masks=masks,
                                                  columns=band, shape=contested.shape)
    final_counts[:, :band[0]] = final_counts[:, band[1]:] = -1
    accepted = contested & (old_clear < extract.REVEALS) & (final_counts >= extract.REVEALS)
    candidate = baseline_plate.copy()
    candidate[..., :3][accepted] = patch[accepted]
    candidate[..., 3][accepted] = 65535
    require(np.array_equal(candidate[~accepted], baseline_plate[~accepted]), 'unaccepted pixels changed')
    require(all(sha(p) == h for p, h in {**sources, **producers, **cache_bindings}.items()),
            'source/producer/cache changed')
    require(all(sha(ARCHIVE/name) == h for name, h in archived.items()), 'archived final plate changed')
    require(all(sha(BASELINE/name) == h for name, h in baseline.items()), 'baseline changed')
    recover_background.copy_with_plate(BASELINE, OUTPUT, plate_relative, candidate, baseline)
    np.savez_compressed(OUTPUT/'final-observations-evidence.npz', first_clear_seen=old_clear,
        final_clear_seen=final_counts, accepted=accepted, recovered=recovered,
        original_trusted=original_trusted, final_trusted=trusted, spots=spots, contested=contested)
    np.savez_compressed(OUTPUT/'final-split-masks.npz', raw=np.stack(packed_raw),
                        cleaned=np.stack(packed_marks), shape=np.array((len(frames), height, width)))
    witnesses = []
    for x, y in ((2403, 760), (2434, 818), (2406, 650), (2400, 728)):
        witnesses.append({'plate_xy': [x, y], 'first_clear': int(old_clear[y, x]),
            'final_clear': int(final_counts[y, x]), 'accepted': bool(accepted[y, x]),
            'recovered_first_pass': bool(recovered[y, x]),
            'original_trusted': bool(original_trusted[y, x]), 'final_trusted': bool(trusted[y, x])})
    report = dict(status='final_split_observation_consistency_trial', frames=len(frames),
        accepted_pixels=int(accepted.sum()), recovered_transparent_pixels=int((accepted & (baseline_plate[..., 3] == 0)).sum()),
        remaining_transparent_pixels=int((candidate[..., 3] == 0).sum()),
        first_supported_now_below_minimum=int((contested & (old_clear >= extract.REVEALS)
                                             & (final_counts < extract.REVEALS)).sum()),
        fewer_final_observations=int((contested & (final_counts < old_clear)).sum()),
        minimum_clear_views=extract.REVEALS, rounds=extract.ROUNDS, source_samples_only=True,
        final_trust_added_pixels=int((trusted & ~original_trusted).sum()),
        raw_mask_rule='unchanged final split_frame with final opaqueplate and originaltrusted | recovered',
        observation_rule='existing3x3 raw foreground dilation then existing whole-sample median-nearest source selection',
        proposal_rule='contested & first_clear<10 & final_clear>=10; other baseline pixels preserved',
        mask_rows=rows, witnesses=witnesses, artwork_and_manifest_byte_identical=True,
        limitation='Inferred clear observations, not physically verified visibility. No new split iteration or art regeneration.',
        inherited_metadata='Copied support/scores describe baseline; current counts are final-observations-evidence.npz.',
        source_bindings=sources, baseline_bindings=baseline, archived_bindings=archived,
        producer_bindings=producers, initial_cache_bindings=cache_bindings,
        output_bindings={str(p.relative_to(OUTPUT)): sha(p) for p in OUTPUT.rglob('*') if p.is_file()})
    (OUTPUT/'final-observations-report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: report[k] for k in ('accepted_pixels', 'recovered_transparent_pixels',
        'remaining_transparent_pixels', 'first_supported_now_below_minimum', 'witnesses')}), flush=True)


if __name__ == '__main__':
    run()
