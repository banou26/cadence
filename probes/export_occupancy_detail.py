"""Post-fit oracle diagnostic: fixed native crop of the actual exported result."""
from fractions import Fraction
import argparse
import hashlib
import json
from pathlib import Path
import sys

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.hd_entry_fixture import make_hd_entry_case
from probes.hd_video import CheckedVideo, compatible_preview

OUT = ROOT/'work/decomposition-v10/occupancy-independent-audit'
RUN = ROOT/'work/decomposition-v10/occupancy-review-v2'


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert load(RUN/'report.json')['status'] == 'complete'
    frozen = load(RUN/'all-fits-frozen.json')
    assert frozen['all_candidates_fixed_before_any_oracle_scoring']
    audit = load(OUT/'pixel-audit.json')
    assert audit['original_freeze_sha256'] == sha(RUN/'all-fits-frozen.json')
    worst = audit['cases']['grain']['worst']
    report = load(RUN/'grain/review/report.json')
    master = Path(report['exports']['result']['path'])
    fit = load(RUN/'grain/fit-frozen.json')
    metadata = load(Path(fit['imported_baseline']['directory'])/'report.json')
    case = make_hd_entry_case(noise_sigma=metadata['noise_sigma'],
        screen_shape=tuple(metadata['native_shape']), local_shape=tuple(metadata['local_shape']))
    x, y = worst['xy']
    width, height = 480, 360
    x0, y0 = max(0, min(x-width//2, case.screen_shape[1]-width)), max(0, min(y-height//2, case.screen_shape[0]-height))
    crop = np.s_[y0:y0+height, x0:x0+width]
    records, previous, source_digest = [], None, hashlib.sha256()
    path = OUT/'occupancy-detail-rgb8.mp4'
    cv2.setNumThreads(2)
    with av.open(str(master)) as container, CheckedVideo(path, (2*height+48, 4*width), rate=60, expected_frames=121) as writer:
        stream = container.streams.video[0]
        for index, frame in enumerate(container.decode(stream)):
            assert frame.pts*frame.time_base == Fraction(index, 60)
            pixels = frame.to_ndarray(format='bgr24')
            source_digest.update(pixels.tobytes())
            source_id = index*24//60
            if source_id != previous:
                previous = source_id
                observation = case.source_observation(source_id)
                residual = observation.image.astype(float)-case.truth.render(observation.time)
            reference = np.clip(case.truth.render(index/60).astype(float)+residual, 0, 255).astype(np.float32)
            left = np.repeat(np.repeat(np.clip(np.rint(reference[crop]), 0, 255).astype(np.uint8), 2, axis=0), 2, axis=1)
            right = np.repeat(np.repeat(pixels[crop], 2, axis=0), 2, axis=1)
            panel = np.zeros((2*height+48, 4*width, 3), np.uint8)
            panel[48:, :2*width], panel[48:, 2*width:] = left, right
            for offset, label in ((16, 'ORACLE DIAGNOSTIC: fixture + held source grain'),
                                  (2*width+16, 'CURRENT OCCUPANCY RESULT: fixed 2x native crop')):
                cv2.putText(panel, label, (offset, 31), cv2.FONT_HERSHEY_SIMPLEX, .7, (235, 235, 235), 1, cv2.LINE_AA)
            writer.write(panel)
            if index == worst['output_index']:
                cv2.imwrite(str(OUT/'current-worst-oracle-comparison.png'), panel)
            records.append(dict(index=index, source_id=source_id))
    assert len(records) == 121
    assert source_digest.hexdigest() == report['exports']['result']['decoded_pixel_sha256']
    preview = compatible_preview(path, OUT/'occupancy-detail-preview.mp4')
    result = dict(status='complete', producer_sha256=sha(__file__), audit_sha256=sha(OUT/'pixel-audit.json'),
        source_master=str(master), source_file_sha256=sha(master),
        source_decoded_sha256=source_digest.hexdigest(), postfit_worst=worst,
        native_crop_xywh=[x0, y0, width, height], scale=2, interpolation='nearest',
        master=writer.report, preview=preview, frames=records,
        selection='fixed crop selected from largest supported post-fit maximum error; not model selection',
        reference='exact supplied fixture query plus held original-source minus fixture-source residual',
        scope='oracle diagnostic only; no old treatment or candidate rerendering')
    with (OUT/'detail-report.json').open('x') as handle:
        handle.write(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(status='complete', preview=str(OUT/'occupancy-detail-preview.mp4'))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    RUN, OUT = args.run.resolve(), args.out.resolve()
    if not (OUT/'pixel-audit.json').is_file():
        parser.error('detail export requires a completed independent pixel audit')
    if any((OUT/name).exists() for name in ('detail-report.json', 'occupancy-detail-rgb8.mp4',
            'occupancy-detail-preview.mp4', 'current-worst-oracle-comparison.png')):
        parser.error('detail outputs already exist; historical artifacts are never overwritten')
    main()
