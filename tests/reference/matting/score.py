# Scores a candidate folder on a set of frames with tests/reference/score-animated.ts (one run per frame, JSON totals
# summed), printing woman on plate / over 5 px in / she frames (deep) / scenery near, far / others / all figures frame.
# Usage: py score.py <dir> <frames: 24,48,72,96 | tune | held | all>
import sys
import json
import subprocess
import os
import common as c

d, spec = sys.argv[1], sys.argv[2]
sets = {'tune': [24, 48, 72, 96], 'held': [12, 36, 60, 84]}
frames = sets.get(spec) or [int(x) for x in spec.split(',')]
tot = {}
per = []
for t in frames:
  r = subprocess.run(['node', '--import', 'tsx', 'tests/reference/score-animated.ts', d, str(t), str(t)], cwd=c.ROOT, env={**os.environ, 'JSON': '1'}, capture_output=True, text=True)
  j = json.loads(r.stdout.strip().split('\n')[-1])
  per.append((t, j))
  for k, v in j.items():
    tot[k] = tot.get(k, 0) + v


def line(j, label):
  pct = lambda a, b: 100 * a / max(1, b)
  return (f"{label}: woman {pct(j['womanOnPlate'], j['woman']):.2f}% / {j['womanFar']} over 5 px / she frames {pct(j['framedAnimated'], j['framed']):.1f}% "
          f"(deep {pct(j['framedDeepAnimated'], j['framedDeep']):.1f}%, {j['framedDeepAnimated']} of {j['framedDeep']}) / scenery {j['sceneryNear']}, {j['sceneryFar']} / "
          f"others {pct(j['othersAnimated'], j['othersInner']):.2f}% / all frame {pct(j['framedAllAnimated'], j['framedAll']):.1f}% ({j['framedAllAnimated']} of {j['framedAll']})")


if os.environ.get('PER'):
  for t, j in per:
    print(line(j, str(t)))
print(line(tot, f'{d.split("/")[-1]} {spec}'))
if os.environ.get('JSON'):
  print(json.dumps(tot))
