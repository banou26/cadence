# The discover.py that made the tracking run d2, kept as its own tool because discover.py was rewritten after d2 (clicks
# per object, refinement rounds, an eroded redraw share, MAX 20): that version does not make d2 (REVIEW-round2.md).
# Recovered from the earlier agent's transcript by work/reference/market-pan/repro/recover-discover-d2.py, which
# replays its three writes to discover.py in order; everything below the line of dashes is that output, byte for byte
# (sha256 d6a5ec09d28d022d893bbc32dcd7040957ef377819df8036f57eeb826e6f84f3). d2 was made with crops.json and the crop
# frames from `PAD=100 crops.py` and no knob set: `env/py tools/discover_d2.py d2`.
# ----------------------------------------------------------------------------------------------------------------------
# Explain every redraw with a tracked object. Usage: discover.py <run> [crops comma list]
# Per crop of crops.json: repeatedly find the largest component of transient points (a drawing held for at most a few
# frames between two dense changes, transient.bin) that no tracked object covers, prompt SAM 2.1 with points well
# inside it on its frame (negatives on certain scenery and on the other objects), and track every object forward and
# backward through the shot. An object that never redraws is scenery
# SAM grew from a flash, or scenery a drawing's prompt spilled onto: an object whose mask is never over SUPPORT (0.15)
# transient at any one frame is dropped and its area ignored from then on. Stops when the largest unexplained component
# has under MIN points (400) or at MAX objects (12). Writes <OUT>/<run>/crop<c>/obj<k>.f16 (T x h x w logits),
# meta.json (prompts, supports, the loop's log).
import json, os, sys, time, numpy as np, torch
from scipy import ndimage
from common import OUT, T, AW, AH
from sam2.build_sam import build_sam2_video_predictor
run = sys.argv[1]; only = sys.argv[2].split(',') if len(sys.argv) > 2 else None
MIN, MAX, SUPPORT = int(os.environ.get('MIN', 400)), int(os.environ.get('MAX', 12)), float(os.environ.get('SUPPORT', 0.15))
NPOS, NNEG, COVER = int(os.environ.get('NPOS', 5)), int(os.environ.get('NNEG', 8)), int(os.environ.get('COVER', 4))
model = os.environ.get('MODEL', 'large')
cfg = {'large': ('configs/sam2.1/sam2.1_hiera_l.yaml', 'sam2.1_hiera_large.pt'), 'base_plus': ('configs/sam2.1/sam2.1_hiera_b+.yaml', 'sam2.1_hiera_base_plus.pt')}[model]
env = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'env')
predictor = build_sam2_video_predictor(cfg[0], os.path.join(env, cfg[1]), device='cuda')
crops = json.load(open(f'{OUT}/crops.json'))['crops']
packed = (AW * AH + 7) // 8
tb = np.fromfile(f'{OUT}/transient.bin', np.uint8)
ever_full = np.fromfile(f'{OUT}/ever.bin', np.uint8).reshape(AH, AW).astype(bool)
scenery_full = ndimage.distance_transform_edt(~ever_full) > 30
began = time.time()

def spread(points, k, first=None):
    """Up to k of points (N x 2, row col) far apart, starting at index `first` (default 0)."""
    if len(points) == 0: return []
    chosen = [first or 0]; best = np.full(len(points), np.inf)
    while len(chosen) < min(k, len(points)):
        d = ((points - points[chosen[-1]]) ** 2).sum(1); best = np.minimum(best, d)
        i = int(best.argmax())
        if best[i] <= 0: break
        chosen.append(i)
    return [points[i] for i in chosen]

for c, crop in enumerate(crops):
    if only and str(c) not in only: continue
    x0, y0, w, h = crop['x'], crop['y'], crop['width'], crop['height']
    d = f'{OUT}/{run}/crop{c}'; os.makedirs(d, exist_ok=True)
    valid = np.load(f'{OUT}/crop{c}/valid.npy')
    transient = np.zeros((T, h, w), bool)
    for t in range(1, T):
        transient[t] = np.unpackbits(tb[t * packed:(t + 1) * packed])[:AW * AH].reshape(AH, AW)[y0:y0 + h, x0:x0 + w]
    ever = ever_full[y0:y0 + h, x0:x0 + w]; scenery = scenery_full[y0:y0 + h, x0:x0 + w]
    objects, rejected, history = [], np.zeros((T, h, w), bool), []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        state = predictor.init_state(video_path=f'{OUT}/crop{c}/frames', offload_video_to_cpu=os.environ.get('OFFLOAD') == '1', async_loading_frames=False)
        def track(objects):
            predictor.reset_state(state)
            for k, o in enumerate(objects):
                pts = [[p[1], p[0]] for p in o['positive'] + o['negative']]
                labels = [1] * len(o['positive']) + [0] * len(o['negative'])
                predictor.add_new_points_or_box(state, frame_idx=o['frame'], obj_id=k, points=np.array(pts, np.float32), labels=np.array(labels, np.int32))
            # float16 logits, the forward and backward passes averaged where both reach a frame (memory: K x T x h x w x 2).
            out = np.zeros((len(objects), T, h, w), np.float16); counts = np.zeros(T, np.int32)
            for reverse in (False, True):
                for t, ids, logits in predictor.propagate_in_video(state, reverse=reverse):
                    l = logits[:, 0].float().clamp(-60, 60)
                    out[:, t] = (l if counts[t] == 0 else (torch.from_numpy(out[:, t]).to(l.device).float() + l) / 2).half().cpu().numpy(); counts[t] += 1
            return out
        logits = np.zeros((0, T, h, w), np.float16)
        while len(objects) < MAX:
            masks = logits > 0
            anymask = masks.any(0) if len(objects) else np.zeros((T, h, w), bool)
            best = (0, None, None)
            for t in range(1, T):
                covered = ndimage.binary_dilation(anymask[t], iterations=COVER) if anymask[t].any() else anymask[t]
                u = transient[t] & ~covered & ~rejected[t] & valid[t]
                if u.sum() < MIN: continue
                lab, n = ndimage.label(ndimage.binary_dilation(u, iterations=2), np.ones((3, 3)))
                sizes = ndimage.sum(u, lab, range(1, n + 1))
                i = int(sizes.argmax())
                if sizes[i] > best[0]: best = (int(sizes[i]), t, (lab == i + 1) & u)
            size, t, comp = best
            if size < MIN: break
            depth = ndimage.distance_transform_edt(ndimage.binary_closing(comp, iterations=2))
            pts = np.argwhere(comp); pos = spread(pts, NPOS, int(depth[comp].argmax()))
            far = ndimage.distance_transform_edt(~comp)
            cand = np.argwhere(scenery & valid[t] & (far < 150))
            neg = spread(cand, NNEG)
            for k in range(len(objects)):
                m = masks[k, t] & (far > 15)
                if m.sum() > 200:
                    inner = ndimage.distance_transform_edt(m)
                    neg.append(np.unravel_index(int(inner.argmax()), m.shape))
            o = {'frame': t, 'size': size, 'positive': [list(map(int, p)) for p in pos], 'negative': [list(map(int, p)) for p in neg]}
            objects.append(o)
            logits = track(objects)
            m = logits[-1] > 0
            area = (m & valid).sum(); everShare = float((m & valid & ever[None]).sum() / max(1, area))
            # Redraw share: the most of the object's mask that is transient at one frame (a drawing redraws, scenery never).
            per = (m & valid).reshape(T, -1).sum(1); hit = (m & valid & transient).reshape(T, -1).sum(1)
            support = float(max((hit[t] / per[t] for t in range(T) if per[t] >= 300), default=0))
            o['support'] = support; o['everShare'] = everShare; o['area'] = int(area)
            history.append({'frame': t, 'size': size, 'support': support, 'everShare': everShare, 'area': int(area), 'kept': support >= SUPPORT})
            print(f'crop {c} object {len(objects) - 1}: frame {t}, {size} unexplained points, redraw share {support:.2f}, ever share {everShare:.2f}, area {area}, {"kept" if support >= SUPPORT else "dropped"}, {time.time() - began:.0f} s', flush=True)
            if support < SUPPORT:
                rejected |= m; rejected[t] |= ndimage.binary_dilation(comp, iterations=COVER)
                objects.pop(); logits = logits[:-1]
        for k in range(len(objects)):
            logits[k].tofile(f'{d}/obj{k}.f16')
        predictor.reset_state(state)
    json.dump({'height': h, 'width': w, 'x': x0, 'y': y0, 'objects': len(objects), 'prompts': objects, 'history': history, 'seconds': time.time() - began,
               'peak_gpu_gb': torch.cuda.max_memory_allocated() / 2**30, 'peak_rss_gb': __import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss / 2**20, 'MIN': MIN, 'MAX': MAX, 'SUPPORT': SUPPORT, 'model': model}, open(f'{d}/meta.json', 'w'), indent=1)
    print('crop', c, 'objects', len(objects), f'{time.time() - began:.0f} s', f'gpu {torch.cuda.max_memory_allocated() / 2**30:.2f} GB', flush=True)
