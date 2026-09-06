"""Persist manually located screenshot RGB features, without reading fit/truth art."""
import argparse
from fractions import Fraction
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes.audit_v11_conditioned_grain import read, write, sha

# Native screen ROIs were declared from visually matched screenshots before
# inspecting post-fit attribution. Masonry uses the seam column, not plaster.
FEATURES = {
    'tree_two': [('upper', (247, 240, 6, 6)), ('lower', (247, 246, 6, 6))],
    'tree_many': [('upper', (135, 220, 3, 3)), ('lower', (136, 235, 3, 3))],
    'masonry': [('upper', (126, 670, 1, 1)), ('middle', (126, 686, 1, 1)), ('lower', (126, 707, 1, 1))],
}


def coordinates(index, screen_xy, transforms, identities):
    """Use source-anchor metadata only; round the interpolated query once."""
    position = Fraction(index*24, 60)
    source_id = position.numerator//position.denominator
    fraction = float(position-source_id)
    source = np.asarray(transforms[source_id])[:2, 2]
    following = np.asarray(transforms[min(source_id+1, len(transforms)-1)])[:2, 2]
    query = np.rint((1-fraction)*source+fraction*following).astype(int)
    xy = np.asarray(screen_xy, int)
    return dict(source_id=source_id, drawing_id=identities[source_id],
        source_translation=source.astype(int).tolist(), query_translation=query.tolist(),
        screen_xy=xy.tolist(), query_local_xy=(xy-query).tolist(), held_local_xy=(xy-source).astype(int).tolist())


def brightest(crop, crop_xywh, screen_roi):
    x, y, _, _ = crop_xywh
    rx, ry, rw, rh = screen_roi
    if not (rw > 0 and rh > 0 and x <= rx and y <= ry and rx+rw <= x+crop.shape[1] and ry+rh <= y+crop.shape[0]):
        raise ValueError('complete declared RGB feature ROI must be inside matched native crop')
    values = crop[ry-y:ry-y+rh, rx-x:rx-x+rw]
    yy, xx = np.unravel_index(values.astype(float).mean(2).argmax(), values.shape[:2])
    return [int(rx+xx), int(ry+yy)], values[yy, xx].tolist()


def main(directory):
    from eval.hd_entry_fixture import make_hd_entry_case
    matching = read(directory/'matches.json')
    assert sha(matching['video']) == matching['video_sha256']
    case = make_hd_entry_case()
    transforms = [case.source_local_to_screen(i) for i in range(49)]
    identities = [case.drawing_id_at_source(i) for i in range(49)]
    rows = {}
    crop_hashes = {}
    for name, features in FEATURES.items():
        match = matching['matches'][name]
        assert sha(match['screenshot']) == match['screenshot_sha256']
        path = directory/(name+'-matched-native.png')
        crop = cv2.imread(str(path))
        crop_hashes[str(path)] = sha(path)
        rows[name] = []
        for label, rectangle in features:
            xy, bgr = brightest(crop, match['best']['xywh'], rectangle)
            rows[name].append(dict(name=label, source_rgb_roi=list(rectangle), observed_bgr=bgr,
                **coordinates(match['best']['index'], xy, transforms, identities)))
    write(directory/'source-selected-points.json', dict(producer_sha256=sha(__file__),
        matches_sha256=sha(directory/'matches.json'), native_crop_sha256=crop_hashes,
        geometry_producer_sha256=sha(ROOT/'eval/hd_entry_fixture.py'), rows=rows,
        selection='Fixed manually located screenshot RGB feature ROIs, then maximum mean BGR within each ROI; no alpha or oracle error selection.',
        geometry='Supplied source-anchor metadata only; no truth artwork, oracle composites, or candidate alpha read.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args().out)
