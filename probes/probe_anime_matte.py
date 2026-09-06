#!/usr/bin/env python3
"""Bounded anime-specific foreground baseline using official SkyTNT IS-Net code.

Model outputs are foreground probabilities, not measured compositing coverage or
screen-motion labels. Original RGB is never replaced or passed to a renderer.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.io import frame_names, load16

MODEL_REVISION = '493cb60893f47441b26ec4fb9a306bce9e342982'
MODEL_SHA256 = '2c8f6b9a77386c54dcdbf55b6c917108c4bdf4328abca9152c7bce5727b74d18'
MODEL_URL = f'https://huggingface.co/skytnt/anime-seg/resolve/{MODEL_REVISION}/isnetis.ckpt'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_official_model(repo, checkpoint):
    """Load only the published inference network, omitting unused training code."""
    architecture = repo / 'model' / 'isnet.py'
    specification = importlib.util.spec_from_file_location('cadence_probe_anime_isnet', architecture)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if 'state_dict' in state:
        state = state['state_dict']
    if any(key.startswith('net.') for key in state):
        unexpected = [key for key in state if not key.startswith(('net.', 'gt_encoder.'))]
        if unexpected:
            raise ValueError('unexpected checkpoint state namespaces: ' + str(unexpected[:5]))
        network_state = {key.removeprefix('net.'): value for key, value in state.items() if key.startswith('net.')}
    else:
        network_state = state
    network = module.ISNetDIS().float().eval()
    network.load_state_dict(network_state, strict=True)

    class InferenceModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = network
            self.device = torch.device('cpu')

        def forward(self, image):
            return self.net(image)[0][0].sigmoid()

    # Execute the official preprocessing function without importing training-only
    # Lightning, dataset, or optional architecture dependencies.
    inference = repo / 'inference.py'
    parsed = ast.parse(inference.read_text(), filename=str(inference))
    functions = [node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name == 'get_mask']
    if len(functions) != 1:
        raise ValueError('official inference helper was not found uniquely')
    namespace = dict(cv2=cv2, np=np, torch=torch)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(inference), 'exec'), namespace)
    return InferenceModel().eval(), namespace['get_mask'], dict(
        loaded_network_tensors=len(network_state), omitted_training_tensors=len(state) - len(network_state),
        network_parameters=sum(value.numel() for value in network.parameters()),
        architecture_sha256=digest(architecture), preprocessing_sha256=digest(inference),
        inference_forward='official train.py ISNetDIS path: net(input)[0][0].sigmoid()',
        checkpoint_weights_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('work/shots/street-busy'))
    parser.add_argument('--indices', default='0,1')
    parser.add_argument('--repo', type=Path, default=Path('work/models/anime-segmentation'))
    parser.add_argument('--checkpoint', type=Path, default=Path('work/models/anime-isnetis.ckpt'))
    parser.add_argument('--size', type=int, default=1024)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--gamma', type=float, default=1.0,
                        help='fixed model-input-only gamma; original source and overlay RGB are unchanged')
    parser.add_argument('--check-official-example', action='store_true')
    parser.add_argument('--out', type=Path, default=Path('work/anime-matte/source0-1'))
    args = parser.parse_args()
    indices = [int(value) for value in args.indices.split(',')]
    names = frame_names(args.source)
    if (not indices or len(set(indices)) != len(indices) or any(index < 0 or index >= len(names) for index in indices)
            or args.threads < 1 or args.size < 32 or not np.isfinite(args.gamma) or args.gamma <= 0):
        raise ValueError('invalid source indices or inference configuration')
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('use an empty output directory')
    checksum = digest(args.checkpoint)
    if checksum != MODEL_SHA256:
        raise ValueError('checkpoint does not match the official pinned model SHA256')
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    revision = subprocess.run(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'],
                              check=True, capture_output=True, text=True).stdout.strip()
    report = dict(status='running', model='SkyTNT anime-segmentation ISNet with intermediate supervision',
                  code_repo='https://github.com/SkyTNT/anime-segmentation', code_revision=revision,
                  model_card='https://huggingface.co/skytnt/anime-seg', checkpoint_url=MODEL_URL,
                  checkpoint_sha256=checksum, checkpoint_bytes=args.checkpoint.stat().st_size,
                  model_revision=MODEL_REVISION, license='Apache-2.0',
                  source=str(args.source.resolve()), source_indices=indices,
                  source_only=True, prompted=False, motion_classification=False, generated_rgb=False,
                  probability_is_physical_alpha=False,
                  scope='whole foreground baseline only; no screen/world ownership inference or compositing',
                  input='native source uint16 BGR rounded /257 to RGB8 for model only',
                  preprocessing='official aspect-preserving bilinear resize, centered zero padding, RGB/255',
                  inference_input_gamma=args.gamma, source_rgb_gamma=1.0,
                  model_input_size=args.size, model_dtype='float32', autocast=False, device='cpu',
                  torch_version=torch.__version__, python_version=sys.version, cpu_threads=args.threads,
                  probe_sha256=digest(__file__), frames=[])
    path = args.out / 'report.json'
    path.write_text(json.dumps(report, indent=2) + '\n')
    started = time.perf_counter()
    model, get_mask, load_info = load_official_model(args.repo, args.checkpoint)
    report['load'] = load_info
    report['model_load_seconds'] = time.perf_counter() - started
    alphas, panels = [], []
    try:
        if args.check_official_example:
            example_path = args.repo / 'doc' / 'banner.jpg'
            montage = cv2.imread(str(example_path))
            if montage is None:
                raise ValueError('official example montage is missing')
            # The first column's second row is a source illustration, not its
            # adjacent extracted foreground or displayed ground-truth mask.
            example = montage[581:1328, :528]
            with torch.inference_mode():
                probability = get_mask(model, cv2.cvtColor(example, cv2.COLOR_BGR2RGB),
                                       use_amp=False, s=args.size)[:, :, 0]
            report['official_example_control'] = dict(
                source=str(example_path.resolve()), source_sha256=digest(example_path),
                manually_selected_montage_source_crop=[0, 581, 528, 1328], input_gamma=1.0,
                purpose='inference-positive sanity control, not a video segmentation accuracy benchmark',
                maximum_probability=float(probability.max()), foreground_pixels=int((probability >= .5).sum()),
                foreground_fraction=float((probability >= .5).mean()))
            marked = example.copy()
            contours, _ = cv2.findContours((probability >= .5).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(marked, contours, -1, (30, 230, 230), 1)
            cv2.imwrite(str(args.out / 'official-example-control.png'), np.hstack([example, marked]))
            np.savez_compressed(args.out / 'official-example-control.npz', alpha=probability)
            print(json.dumps(report['official_example_control']), flush=True)
        for index in indices:
            source_path = args.source / names[index]
            image16 = load16(str(source_path))
            bgr = np.clip(np.rint(image16.astype(np.float32) / 257), 0, 255).astype(np.uint8)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if args.gamma != 1:
                rgb = np.rint(255 * np.power(rgb.astype(np.float32) / 255, args.gamma)).astype(np.uint8)
            before = time.perf_counter()
            with torch.inference_mode():
                alpha = get_mask(model, rgb, use_amp=False, s=args.size)[:, :, 0]
            if alpha.shape != image16.shape[:2] or not np.isfinite(alpha).all() or alpha.min() < 0 or alpha.max() > 1:
                raise RuntimeError('model returned invalid native foreground probabilities')
            alpha = alpha.astype(np.float32)
            alphas.append(alpha)
            foreground = alpha >= .5
            count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground.astype(np.uint8), 8)
            components = [dict(component=int(i), bounds=stats[i, :4].tolist(), pixels=int(stats[i, 4]))
                          for i in sorted(range(1, count), key=lambda i: stats[i, 4], reverse=True)[:20]]
            row = dict(source_index=index, source_name=names[index], source_sha256=digest(source_path),
                       inference_seconds=time.perf_counter() - before, native_shape=list(alpha.shape),
                       probability_min=float(alpha.min()), probability_max=float(alpha.max()),
                       foreground_pixels=int(foreground.sum()), foreground_fraction=float(foreground.mean()),
                       components=components)
            report['frames'].append(row)
            cv2.imwrite(str(args.out / f'probability-source-{index:05d}.png'), np.rint(alpha * 65535).astype(np.uint16))
            cv2.imwrite(str(args.out / f'mask-source-{index:05d}.png'), foreground.astype(np.uint8) * 255)
            overlay = bgr.copy()
            overlay[foreground] = np.rint(.8 * overlay[foreground] + .2 * np.array([30, 230, 230])).astype(np.uint8)
            contours, _ = cv2.findContours(foreground.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, (30, 230, 230), 2)
            cv2.imwrite(str(args.out / f'overlay-source-{index:05d}.png'), overlay)
            preview_size = (960, round(bgr.shape[0] * 960 / bgr.shape[1]))
            panels.append(np.hstack([cv2.resize(bgr, preview_size, interpolation=cv2.INTER_AREA),
                                    cv2.resize(overlay, preview_size, interpolation=cv2.INTER_AREA)]))
            print(json.dumps(row), flush=True)
        np.savez_compressed(args.out / 'masks.npz', alpha=np.stack(alphas),
                            masks=np.stack(alphas) >= .5, source_indices=np.asarray(indices))
        cv2.imwrite(str(args.out / 'comparison.png'), np.vstack(panels))
        report.update(status='complete', total_seconds=time.perf_counter() - started)
    except BaseException as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        path.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
