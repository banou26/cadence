"""Six fixed toy source-fold diagnostics, with no policy selection or native data.

Supplied background groups are enumerated before fitting. A separate guarded
reader then excludes those entire original observations. The toy generator is
not a truth input to fitting: only its CompositeObservation facade is supplied.
"""
import argparse
from pathlib import Path
import time

import numpy as np

from cadence.inverse_drawing import CompositeObservation
from probes.run_regression import atomic_json
from probes.source_fold_prefix import fit_source_fold_prefix
from probes.source_fold_scoring import STAGES, score_fold_pair
from probes.source_fold_view import FoldSourceView


SOURCE_IDS = tuple(range(8))
DRAWING_IDS = ('front', 'turned')
LOCAL_SHAPE, SCREEN_SHAPE = (16, 24), (192, 256)
QUERY_ID, HELD_ID, SCREEN_XY = 2, 1, (42, 84)
CONDITIONS = tuple((step, grain) for step in (0, 1, 7) for grain in (False, True))
RECIPE = dict(source_ids=list(SOURCE_IDS), drawing_ids=list(DRAWING_IDS),
    local_shape=list(LOCAL_SHAPE), screen_shape=list(SCREEN_SHAPE),
    background_steps=[0, 1, 7], background_base_bgr=[70, 100, 90],
    background_formula='base_bgr + step * absolute_source_id',
    alpha_rectangle_yx=[3, 13, 4, 20], alpha=.6,
    colors_bgr=dict(front=[30, 180, 80], turned=[180, 40, 100]),
    translation_formula_xy=['28 + 2 * source_id', '76'],
    shared_seed=5200, independent_seed_base=6200,
    shared_gray_sigma=.8, shared_channel_sigma=.2, independent_channel_sigma=.2,
    query_source_id=QUERY_ID, held_source_id=HELD_ID, screen_xy=list(SCREEN_XY),
    config='unchanged fit_source_fold_prefix defaults; no search')


def _art(source_id):
    return DRAWING_IDS[source_id // 4]


def _position(source_id):
    return 28 + 2 * source_id, 76


def _background(source_id, step):
    return np.broadcast_to(np.array([70, 100, 90], np.float32) + step * source_id,
        (*SCREEN_SHAPE, 3)).copy()


def _original(source_id, step, grain):
    background = _background(source_id, step)
    image = background.copy()
    dx, dy = _position(source_id)
    alpha = np.zeros((*LOCAL_SHAPE, 1), np.float32)
    alpha[3:13, 4:20] = .6
    color = np.asarray(RECIPE['colors_bgr'][_art(source_id)], np.float32)
    local = image[dy:dy+LOCAL_SHAPE[0], dx:dx+LOCAL_SHAPE[1]]
    local[:] = alpha * color + (1 - alpha) * local
    if grain:
        shared = np.random.default_rng(RECIPE['shared_seed'])
        independent = np.random.default_rng(RECIPE['independent_seed_base'] + source_id)
        image += (shared.normal(size=(*SCREEN_SHAPE, 1)) * .8
            + shared.normal(size=(*SCREEN_SHAPE, 3)) * .2
            + independent.normal(size=(*SCREEN_SHAPE, 3)) * .2).astype(np.float32)
    matrix = np.eye(3)
    matrix[:2, 2] = dx, dy
    return CompositeObservation(source_id, _art(source_id), source_id / 24, image,
        background, matrix, np.ones(SCREEN_SHAPE, bool))


def context_groups(step):
    """Enumerate exact supplied B groups at the two queried canonical texels.

    Only same-art sources with visible in-canvas samples are eligible. No
    composite pixels, alpha, or noise are read to select the excluded union.
    """
    groups = {}
    for side, endpoint in (('query', QUERY_ID), ('held', HELD_ID)):
        dx, dy = _position(endpoint)
        canonical = SCREEN_XY[0] - dx, SCREEN_XY[1] - dy
        wanted = _background(endpoint, step)[SCREEN_XY[1], SCREEN_XY[0]]
        ids = []
        for source_id in SOURCE_IDS:
            if _art(source_id) != _art(endpoint):
                continue
            px, py = _position(source_id)
            x, y = px + canonical[0], py + canonical[1]
            if (0 <= x < SCREEN_SHAPE[1] and 0 <= y < SCREEN_SHAPE[0]
                    and np.array_equal(_background(source_id, step)[y, x], wanted)):
                ids.append(source_id)
        groups[side] = dict(endpoint_source_id=endpoint, canonical_xy=list(canonical),
            background_bgr=wanted.tolist(), source_ids=ids)
    excluded = tuple(sorted(set(groups['query']['source_ids']) | set(groups['held']['source_ids'])))
    return groups, excluded


class ToyTrainingSources:
    """Original-only reader with whole-source exclusions enforced before rendering.

    Private generator parameters are not consumer capabilities. This guards API
    access, not Python introspection. No target or alpha accessor is provided.
    """

    source_ids, drawing_ids = SOURCE_IDS, DRAWING_IDS
    local_shape, screen_shape = LOCAL_SHAPE, SCREEN_SHAPE

    def __init__(self, step, grain, excluded):
        self._step, self._grain, self._excluded = step, grain, frozenset(excluded)
        self.reads = []

    def source_observation(self, source_id):
        if source_id not in SOURCE_IDS or source_id in self._excluded:
            raise AssertionError('unknown or excluded whole original requested by training')
        self.reads.append(source_id)
        return _original(source_id, self._step, self._grain)


def _stage_details(prefix, score):
    details = {}
    for stage in STAGES:
        drawings = prefix.stages.get(stage, {})
        details[stage] = dict(artworks={})
        for art, drawing in drawings.items():
            original = prefix.stages['original_gls'][art]
            shift = drawing.alpha.astype(np.float64) - original.alpha.astype(np.float64)
            details[stage]['artworks'][art] = dict(
                supported_pixels=int(drawing.supported.sum()), canvas_pixels=int(drawing.supported.size),
                alpha_min=float(drawing.alpha.min()), alpha_max=float(drawing.alpha.max()),
                maximum_alpha_shift_from_original_gls=float(np.abs(shift).max()),
                alpha_shifts_include_unsupported_estimates=True)
        endpoints = {}
        for side, endpoint in score['endpoints'].items():
            art = endpoint['drawing_id']
            if art not in drawings or endpoint['outside_canvas']:
                endpoints[side] = None
                continue
            x, y = endpoint['canonical_xy']
            drawing = drawings[art]
            original = prefix.stages['original_gls'][art]
            endpoints[side] = dict(supported=bool(drawing.supported[y, x]),
                alpha=float(drawing.alpha[y, x]),
                alpha_shift_from_original_gls=float(drawing.alpha[y, x])-float(original.alpha[y, x]),
                information_ratio=float(drawing.information_ratio[y, x]),
                observation_count=int(drawing.observation_count[y, x]))
        details[stage]['endpoint_estimates'] = endpoints
    return details


def run_condition(step, grain):
    """Fit one fixed condition and score its excluded originals without selection."""
    if (step, grain) not in CONDITIONS or type(step) is not int or type(grain) is not bool:
        raise ValueError('only the six fixed background/noise conditions are supported')
    started = time.monotonic()
    groups, excluded = context_groups(step)
    training = ToyTrainingSources(step, grain, excluded)
    fold = FoldSourceView(training, excluded)
    prefix = fit_source_fold_prefix(fold)
    # Held RGB is created only after every training fit is complete.
    query, held = _original(QUERY_ID, step, grain), _original(HELD_ID, step, grain)
    score = score_fold_pair(prefix, query, held, SCREEN_XY)
    return dict(key=f'step{step}-'+('correlated-grain' if grain else 'clean'),
        background_step=step, correlated_grain=grain, context_groups=groups,
        excluded_source_ids=list(excluded), training_source_ids=list(fold.source_ids),
        missing_drawing_ids=list(fold.missing_drawing_ids),
        training_reader_calls=len(training.reads), training_ids_read=sorted(set(training.reads)),
        no_excluded_training_reads=set(training.reads).isdisjoint(excluded),
        prefix=prefix.report, score=score, stage_details=_stage_details(prefix, score),
        elapsed_seconds=time.monotonic()-started,
        constant_background_nonidentifiable_control=step == 0,
        constant_control_excludes_entire_endpoint_artwork=step == 0,
        alpha_truth_used_for_training_or_scoring=False, automatic_winner=False)


def run(output):
    """Persist all six fixed outcomes, including unavailable fits, in a fresh path."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output/'recipe.json', RECIPE, exclusive=True)
    records = []
    for step, grain in CONDITIONS:
        result = run_condition(step, grain)
        path = output/(result['key']+'.json')
        atomic_json(path, result, exclusive=True)
        records.append(dict(key=result['key'], path=path.name,
            prefix_status=result['prefix']['status'], score_status=result['score']['status'],
            available_stages=result['score']['available_stages'],
            elapsed_seconds=result['elapsed_seconds']))
    report = dict(status='complete_fixed_toy_source_fold_diagnostic', recipe=RECIPE, conditions=records,
        no_threshold_search=True, automatic_winner=False, native_data_used=False,
        interpretation='raw held noisy contrasts and estimated alpha shifts; no reliability guarantee')
    atomic_json(output/'report.json', report, exclusive=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args().out)
