"""Run the original Python extraction in isolation and retain comparison artifacts.

This is a migration oracle, never called by TypeScript production commands.
"""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

import cv2
import extract

cv2.setNumThreads(1)
root = Path(__file__).resolve().parent.parent
output = root/'test/out/layers-market-pan/diagnostics'
output.mkdir(parents=True, exist_ok=True)
started = time.monotonic()
with tempfile.TemporaryDirectory(prefix='cadence-python-extraction-') as folder:
    sys.argv = ['extract.py', str(root/'work/shots/market-pan'), '--out', folder]
    extract.main()
    folder = Path(folder)
    scene = json.loads((folder/'layers.json').read_text())
    sources = {}
    for path in folder.glob('*.png'):
        image = cv2.imread(str(path), -1)
        sources[path.name] = dict(shape=list(image.shape), dtype=str(image.dtype),
                                 pixels_sha256=hashlib.sha256(image.tobytes()).hexdigest())
        if path.name != 'layer-0-plate.png':
            shutil.copyfile(path, output / ('python-extraction-' + path.name))
    shutil.copyfile(folder/'layer-0-plate.png', output/'python-extraction-plate.png')
    shutil.copyfile(folder/'plate-evidence.npz', output/'python-extraction-evidence.npz')
    (output/'python-extraction-reference.json').write_text(json.dumps(dict(scene=scene,
        sources=sources, seconds=time.monotonic()-started, opencv=cv2.__version__), indent=2)+'\n')
print(f'Python reference complete: {time.monotonic()-started:.1f}s', flush=True)
