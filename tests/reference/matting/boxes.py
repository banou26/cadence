# The crops of the matting track: common.boxes(t) for every frame (boxes round each connected group of the v20 mask,
# grown by 48 px and merged), as JSON {"<t>": [[x0, y0, x1, y1], ...]}, which toonout.ts reads.
# Usage: py boxes.py [out file, default work/reference/market-pan/matting/boxes.json]
import json
import os
import sys
import common as c

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(c.OUT, 'boxes.json')
json.dump({str(t): [[int(v) for v in b] for b in c.boxes(t)] for t in range(c.T)}, open(out, 'w'))
