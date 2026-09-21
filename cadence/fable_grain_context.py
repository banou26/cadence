"""Same-context composite evidence under grain, without any fitted RGBA.

For fixed artwork I = P + (1-alpha) B at every original. Two originals that
show the same canonical texel over the same background value observe the same
composite C(u, B), each plus its own grain. This module keeps, per drawing,
every original's visible texels with their exact background and image values,
so a later stage can count and estimate those composites. It never reads
target artwork, error maps, fitted coefficients or canonical state.

Public surface:
- collect_context_tables(observations, shape): stream one drawing's originals
  into a ContextTable. Refuses non-translation transforms and mixed drawings.
- ContextTable.count(background, translation, unoccluded): per screen pixel,
  how many originals observed the texel at that pixel over exactly the given
  background value, and whether any of them carries a censored sample (a
  channel at exactly 0 or 255, where clipping hides the latent grain).
- support_mask(supported, translation, screen_shape, front_a, outside_known):
  the standing auditor's notion of a known composite pixel, replicated so the
  census can prove it reproduces the accepted unknown counts.
- classify_occurrences(query, source): the census classes for one output
  frame from the query side and the held-source side evidence.
"""
from dataclasses import dataclass
import hashlib
import json

import numpy as np


COUNT_BINS = ((0, 0), (1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, None))


def _readonly(value):
    value = np.ascontiguousarray(value)
    value.setflags(write=False)
    return value


def extent(translation, shape, screen_shape):
    """Local and screen slices of a canvas placed at an integer translation."""
    dx, dy = (int(v) for v in translation)
    h, w = shape
    sh, sw = screen_shape
    x0, x1, y0, y1 = max(0, -dx), min(w, sw-dx), max(0, -dy), min(h, sh-dy)
    if x1 <= x0 or y1 <= y0:
        return None
    return np.s_[y0:y1, x0:x1], np.s_[y0+dy:y1+dy, x0+dx:x1+dx]


def _translation(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or not np.array_equal(matrix[:2, :2], np.eye(2)) or not np.array_equal(matrix[2], [0, 0, 1])
            or not np.array_equal(matrix[:2, 2], np.rint(matrix[:2, 2]))):
        raise ValueError('whole-pixel translation transform required')
    return int(matrix[0, 2]), int(matrix[1, 2])


def _screen_arrays(observation):
    image, background = np.asarray(observation.image), np.asarray(observation.background)
    unoccluded = np.asarray(observation.unoccluded)
    if (image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.float32 or background.shape != image.shape
            or background.dtype != np.float32 or unoccluded.shape != image.shape[:2] or unoccluded.dtype != np.bool_
            or not np.isfinite(image).all() or not np.isfinite(background).all()
            or (image < 0).any() or (image > 255).any() or (background < 0).any() or (background > 255).any()):
        raise ValueError('bounded float32 screen image/background and boolean visibility required')
    return image, background, unoccluded


@dataclass(frozen=True)
class ContextTable:
    drawing_id: str
    source_ids: tuple
    fingerprints: tuple
    translations: np.ndarray
    visible: np.ndarray
    background: np.ndarray
    image: np.ndarray

    def __post_init__(self):
        ids = tuple(int(i) for i in self.source_ids)
        if not ids or any(a >= b for a, b in zip(ids, ids[1:])) or len(self.fingerprints) != len(ids):
            raise ValueError('chronological distinct source ids with one fingerprint each required')
        m = len(ids)
        translations = np.asarray(self.translations)
        visible = np.asarray(self.visible)
        if (translations.shape != (m, 2) or translations.dtype != np.int64 or visible.ndim != 3
                or visible.shape[0] != m or visible.dtype != np.bool_ or min(visible.shape[1:]) < 1):
            raise ValueError('per-observation translations and canonical visibility required')
        shape = visible.shape
        for name in ('background', 'image'):
            value = np.asarray(getattr(self, name))
            if (value.shape != (*shape, 3) or value.dtype != np.float32 or not np.isfinite(value).all()
                    or (value < 0).any() or (value > 255).any() or np.any(value[~visible] != 0)):
                raise ValueError('bounded float32 canonical values, zero where not visible: '+name)
        object.__setattr__(self, 'source_ids', ids)
        object.__setattr__(self, 'fingerprints', tuple(str(f) for f in self.fingerprints))
        object.__setattr__(self, 'translations', _readonly(translations))
        object.__setattr__(self, 'visible', _readonly(visible))
        object.__setattr__(self, 'background', _readonly(np.asarray(self.background)))
        object.__setattr__(self, 'image', _readonly(np.asarray(self.image)))
        censored = ((self.image == 0) | (self.image == 255)).any(-1) & self.visible
        object.__setattr__(self, 'censored', _readonly(censored))

    @property
    def shape(self):
        return self.visible.shape[1:]

    @property
    def observed(self):
        return self.visible.sum(0)

    def digest(self):
        digest = hashlib.sha256()
        digest.update(json.dumps(dict(drawing_id=self.drawing_id, source_ids=list(self.source_ids),
            fingerprints=list(self.fingerprints), shape=list(self.shape)), sort_keys=True).encode('ascii'))
        for name in ('translations', 'visible', 'background', 'image'):
            value = getattr(self, name)
            digest.update(name.encode('ascii'))
            digest.update(value.dtype.str.encode('ascii'))
            digest.update(str(value.shape).encode('ascii'))
            digest.update(value.tobytes())
        return digest.hexdigest()

    def summary(self):
        observed = self.observed
        return dict(schema='fable_grain_context_table_v1', drawing_id=self.drawing_id,
            source_ids=list(self.source_ids), shape=list(self.shape), digest=self.digest(),
            observed_texels=int((observed > 0).sum()), never_observed_texels=int((observed == 0).sum()),
            observation_occurrences=int(observed.sum()), censored_occurrences=int(self.censored.sum()),
            contents='exact per-original background and image values at visible texels; no fitted RGBA')

    def count(self, background, translation, *, unoccluded):
        """Per screen pixel: same-context observation count and censoring flag.

        A pixel outside this drawing's canvas or occluded at query time counts
        zero. Equality is float32 bit-exact on all three channels.
        """
        background, visible = np.asarray(background), np.asarray(unoccluded)
        if (background.ndim != 3 or background.shape[-1] != 3 or background.dtype != np.float32
                or visible.shape != background.shape[:2] or visible.dtype != np.bool_):
            raise ValueError('float32 screen background and boolean query visibility required')
        count = np.zeros(visible.shape, np.int32)
        censored = np.zeros(visible.shape, bool)
        selection = extent(translation, self.shape, visible.shape)
        if selection is None:
            return count, censored
        local, screen = selection
        match = self.visible[(slice(None), *local)] & np.all(
            self.background[(slice(None), *local)] == background[screen][None], axis=-1)
        match &= visible[screen][None]
        count[screen] = match.sum(0, dtype=np.int32)
        censored[screen] = (match & self.censored[(slice(None), *local)]).any(0)
        return count, censored


def collect_context_tables(observations, shape, *, fingerprints=None):
    """Stream one drawing's chronological originals into a ContextTable.

    fingerprints, when given, is a mapping source_id -> hash recorded by the
    caller; otherwise the table records the observation's own attribute or
    an empty string. The table stores values only where the texel is in frame
    and unoccluded, so covered or cropped texels never look observed.
    """
    h, w = (int(v) for v in shape)
    if h < 1 or w < 1:
        raise ValueError('positive canvas shape required')
    ids, prints, translations, visible, backgrounds, images, identity = [], [], [], [], [], [], None
    for observation in observations:
        if identity is not None and observation.drawing_id != identity:
            raise ValueError('one drawing per context table')
        if ids and int(observation.source_id) <= ids[-1]:
            raise ValueError('strictly chronological distinct source ids required')
        identity = observation.drawing_id
        image, background, unoccluded = _screen_arrays(observation)
        dx, dy = _translation(observation.local_to_screen)
        seen = np.zeros((h, w), bool)
        b_local, i_local = np.zeros((h, w, 3), np.float32), np.zeros((h, w, 3), np.float32)
        selection = extent((dx, dy), (h, w), image.shape[:2])
        if selection is not None:
            local, screen = selection
            seen[local] = unoccluded[screen]
            b_local[local] = np.where(seen[local][..., None], background[screen], 0)
            i_local[local] = np.where(seen[local][..., None], image[screen], 0)
        ids.append(int(observation.source_id))
        prints.append(str(fingerprints[observation.source_id]) if fingerprints is not None
                      else str(getattr(observation, 'fingerprint', '')))
        translations.append((dx, dy))
        visible.append(seen)
        backgrounds.append(b_local)
        images.append(i_local)
    if not ids:
        raise ValueError('at least one observation required')
    return ContextTable(identity, tuple(ids), tuple(prints), np.array(translations, np.int64),
        np.stack(visible), np.stack(backgrounds), np.stack(images))


def support_mask(supported, translation, screen_shape, front_a, outside_known):
    """The auditor's known-composite mask for one placement of one drawing.

    Replicates probes.audit_occupancy_graph.composite plus the outside_known
    restriction of probes.audit_v15_scenes.compose, without composing colors.
    """
    supported, front_a = np.asarray(supported), np.asarray(front_a)
    if supported.dtype != np.bool_ or supported.ndim != 2 or front_a.shape != tuple(screen_shape):
        raise ValueError('boolean canonical support and screen front alpha required')
    known = np.ones(tuple(screen_shape), bool)
    inside = np.zeros(tuple(screen_shape), bool)
    selection = extent(translation, supported.shape, screen_shape)
    if selection is not None:
        local, screen = selection
        known[screen] = supported[local]
        inside[screen] = True
    fitted = known & inside
    known |= front_a == 1
    if not outside_known:
        known &= inside | (front_a == 1)
    return known, inside, fitted


def histogram(values, mask):
    values = np.asarray(values)[np.asarray(mask)]
    result = {}
    for low, high in COUNT_BINS:
        label = str(low) if low == high else (f'{low}-{high}' if high is not None else f'{low}+')
        selected = values >= low if high is None else (values >= low) & (values <= high)
        result[label] = int(selected.sum())
    return result


def classify_occurrences(query, source):
    """Census classes for one output frame.

    query and source are dicts with keys known, inside, fitted, count and
    censored, all screen arrays: the first three from support_mask, the last
    two from ContextTable.count for that placement and background. A pixel is
    unknown when either side's composite is unknown. It is context-resolvable
    when every unknown side has at least one same-context original. A side
    that is already known through the canonical fit is fit-reliant; when no
    original observed that texel over that background the fit is extrapolating
    to a novel context, which is where the accepted output's own errors live.
    """
    unknown = ~(query['known'] & source['known'])
    query_cause = unknown & ~query['known']
    source_cause = unknown & ~source['known']
    query_ok = ~query_cause | (query['count'] >= 1)
    source_ok = ~source_cause | (source['count'] >= 1)
    resolvable = unknown & query_ok & source_ok
    censored = resolvable & ((query_cause & query['censored']) | (source_cause & source['censored']))
    fit_reliant = resolvable & ((~query_cause & query['fitted']) | (~source_cause & source['fitted']))
    fit_novel = resolvable & ((~query_cause & query['fitted'] & (query['count'] == 0))
                             | (~source_cause & source['fitted'] & (source['count'] == 0)))
    minimum = np.where(query_cause, query['count'], np.iinfo(np.int32).max)
    minimum = np.minimum(minimum, np.where(source_cause, source['count'], np.iinfo(np.int32).max))
    return dict(
        unknown=int(unknown.sum()),
        query_cause_only=int((query_cause & ~source_cause).sum()),
        source_cause_only=int((source_cause & ~query_cause).sum()),
        both_causes=int((query_cause & source_cause).sum()),
        query_outside_canvas_unknown=int((unknown & ~query['inside']).sum()),
        resolvable=int(resolvable.sum()),
        resolvable_uncensored=int((resolvable & ~censored).sum()),
        resolvable_no_fit_reliance=int((resolvable & ~fit_reliant).sum()),
        resolvable_fit_reliant_observed_context=int((fit_reliant & ~fit_novel).sum()),
        resolvable_fit_reliant_novel_context=int(fit_novel.sum()),
        resolvable_uncensored_no_fit_reliance=int((resolvable & ~censored & ~fit_reliant).sum()),
        query_novel_context=int((query_cause & (query['count'] == 0)).sum()),
        source_novel_context=int((source_cause & (source['count'] == 0)).sum()),
        query_count_histogram=histogram(query['count'], query_cause),
        source_count_histogram=histogram(source['count'], source_cause),
        resolvable_minimum_count_histogram=histogram(minimum, resolvable),
    )


def merge_counts(total, counts):
    for key, value in counts.items():
        if isinstance(value, dict):
            bucket = total.setdefault(key, {})
            for label, n in value.items():
                bucket[label] = bucket.get(label, 0)+int(n)
        else:
            total[key] = total.get(key, 0)+int(value)
    return total
