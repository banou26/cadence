"""Trace three reported native foreground holes without modifying any extraction."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

import extract
import reconstruct

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'test/out/layers-market-pan'
ARCHIVE = ROOT / 'test/out/claude-market-plate-v1/baseline'
CACHE = ROOT / 'test/out/.market-rejection-diagnostic'
FINAL = ROOT / 'test/out/.market-final-observations'
OUT = ROOT / 'test/out/.market-foreground-alpha-diagnostic'
POINTS = ((22, 1868, 748), (27, 1765, 784), (28, 1741, 784))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run():
    cv2.setNumThreads(1)
    if OUT.exists():
        raise FileExistsError(OUT)
    manifest = json.loads((BASE / 'layers.json').read_text())
    paths = [BASE / 'layers.json', BASE / 'plate-evidence.npz',
             ARCHIVE / 'layer-0-plate.png', CACHE / 'initial-evidence.npz',
             FINAL / 'final-split-masks.npz', Path(__file__),
             Path(extract.__file__), Path(reconstruct.__file__)]
    paths += [ROOT / f'work/shots/market-pan/f{i:05d}.png' for i, _, _ in POINTS]
    paths += [BASE / f'layer-{layer["layer"]}/state-{p["state"]:03d}.png'
              for layer in manifest['layers'] for p in layer['placements']
              if p['frame'] in [point[0] for point in POINTS]]
    bindings = {str(path.resolve()): sha(path) for path in paths}
    with np.load(BASE / 'plate-evidence.npz', allow_pickle=False) as data:
        spots, contested, recovered = [data[k] for k in ('spots', 'contested', 'recovered')]
    with np.load(CACHE / 'initial-evidence.npz', allow_pickle=False) as data:
        trusted = data['trusted'] | recovered
    with np.load(FINAL / 'final-split-masks.npz', allow_pickle=False) as data:
        packed = {key: data[key] for key in ('raw', 'cleaned')}
    plate = cv2.imread(str(ARCHIVE / 'layer-0-plate.png'), cv2.IMREAD_UNCHANGED)[..., :3]
    records = []
    for index, x, y in POINTS:
        frame = cv2.imread(str(ROOT / f'work/shots/market-pan/f{index:05d}.png'), cv2.IMREAD_UNCHANGED)
        h, w = frame.shape[:2]
        window = reconstruct.view_of(plate, *spots[index], h, w)
        here = reconstruct.view_of(contested.astype(np.float32) * 255, *spots[index], h, w) > 127
        near = reconstruct.view_of(trusted.astype(np.float32) * 255, *spots[index], h, w) > 127
        cleaned, matches, raw = extract.split_frame(frame, window, here, near)
        assert np.array_equal(raw, np.unpackbits(packed['raw'][index], axis=-1)[:, :w])
        assert np.array_equal(cleaned, np.unpackbits(packed['cleaned'][index], axis=-1)[:, :w])
        _, regions, lines = reconstruct.flat_regions(frame)
        assert not lines[y, x], 'these fixed diagnostic witnesses are non-ink pixels'
        region_id = int(regions[y, x])
        region = regions == region_id
        size = int(region.sum())
        inside = int((region & here).sum())
        outside = size - inside
        agree_in = int((region & here & matches & near).sum())
        agree_out = int((region & ~here & matches).sum())
        additions = here & near & ~matches & ~raw
        _, components = cv2.connectedComponents((additions | raw).astype(np.uint8), connectivity=8)
        component = components == components[y, x]
        layers = []
        for layer in manifest['layers']:
            placements = [p for p in layer['placements'] if p['frame'] == index]
            for placement in placements:
                state = cv2.imread(str(BASE / f'layer-{layer["layer"]}/state-{placement["state"]:03d}.png'),
                                   cv2.IMREAD_UNCHANGED)
                sx, sy = x - placement['x'], y - placement['y']
                if not (0 <= sx < state.shape[1] and 0 <= sy < state.shape[0]):
                    continue
                crop = frame[placement['y']:placement['y'] + state.shape[0],
                             placement['x']:placement['x'] + state.shape[1]]
                peers = []
                for peer in layer['placements']:
                    if peer['state'] == placement['state']:
                        px, py = peer['x'] + sx, peer['y'] + sy
                        peers.append(dict(frame=peer['frame'], screen_xy=[px, py],
                            raw=bool(packed['raw'][peer['frame'], py, px // 8] & (128 >> (px % 8))),
                            cleaned=bool(packed['cleaned'][peer['frame'], py, px // 8] & (128 >> (px % 8)))))
                layers.append(dict(layer=layer['layer'], state=placement['state'],
                    state_xy=[sx, sy], state_shape=list(state.shape), alpha=int(state[sy, sx, 3]),
                    all_state_RGB_exact_source_crop=bool(np.array_equal(state[..., :3], crop)),
                    hidden_RGB_codes=(state[sy, sx, :3] / 257).tolist(), same_state_mapped_samples=peers))
        records.append(dict(frame=index, screen_xy=[x, y], source_BGR=(frame[y, x] / 257).tolist(),
            here=bool(here[y, x]), trusted=bool(near[y, x]), matches=bool(matches[y, x]), ink=False,
            raw=bool(raw[y, x]), cleaned=bool(cleaned[y, x]),
            pixel_gap=float(np.abs(window[y, x] - frame[y, x].astype(np.float32)).max() / 257),
            allowance=float(reconstruct.tolerance_of(window)[y, x]),
            region=dict(id=region_id, size=size, inside=inside, outside=outside,
                agree_inside=agree_in, agree_outside=agree_out,
                speaks=outside >= extract.MIN_OUT and outside >= extract.OUT_SHARE * size,
                continues=agree_out / max(outside, 1) >= extract.AGREES,
                settled=agree_in / max(inside, 1) >= extract.INSIDE_AGREES),
            diagnostic_candidate=dict(rule='here & trusted & ~matches & ~raw',
                witness_included=bool(additions[y, x]),
                union_component_existing_raw_pixels=int((component & raw).sum()),
                union_component_new_pixels=int((component & additions).sum())),
            saved_layers=layers, full_cached_raw_and_cleaned_replay_exact=True))
    assert all(sha(path) == digest for path, digest in bindings.items()), 'inputs changed'
    report = dict(status='complete_three_original_frame_alpha_diagnosis', records=records,
        input_bindings=bindings,
        scope='Reported coordinates only; source segmentation diagnosis, not a new candidate or full-clip audit.',
        conclusion='Nonmatching non-ink interior inherits distant outside scenery vote before layer grouping. '
                   'Raw and cleaned masks omit it; original RGB is already retained under zero saved alpha.',
        proposal_scope='Local foreground veto before cleanup, then unchanged hold/state identity and placement. '
                       'The diagnostic candidate is not applied, tuned, or claimed generally correct.')
    OUT.mkdir()
    (OUT / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    run()
