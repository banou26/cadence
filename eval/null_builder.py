#!/usr/bin/env python3
"""A deliberately broken plate builder: it hands back its input and claims full knowledge.

    ./py eval/null_builder.py <occluded-dataset> <out-plates>

It exists to test the scoreboard, not the plate. Every number the scorer prints for this builder
is the number a do nothing implementation earns, so anything a real builder produces has to beat
it. If the scorer ever reports this one as acceptable, the scorer is broken.
"""
import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cadence.io import frame_names   # noqa: E402

ds, out = sys.argv[1], sys.argv[2]
os.makedirs(os.path.join(out, 'unknown'), exist_ok=True)
names = frame_names(os.path.join(ds, 'frames'))
blank = None
for nm in names:
    shutil.copyfile(os.path.join(ds, 'frames', nm), os.path.join(out, nm))
    if blank is None:
        h, w = cv2.imread(os.path.join(ds, 'frames', nm), cv2.IMREAD_UNCHANGED).shape[:2]
        blank = np.zeros((h, w), np.uint8)
    cv2.imwrite(os.path.join(out, 'unknown', nm), blank)
print('null builder wrote %d frames' % len(names))
