"""Exact-clean constant-paint components with an explicit opaque-material prior.

Constant observed RGB and adjacency to accepted opaque paint do not identify
opacity. This source-only helper proposes previously unsupported texels; it
never changes canonical coefficients or renders a query.
"""
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from types import MappingProxyType

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .contextual_composite import _same_pixels, _slices, observation_fingerprint
from .inverse_drawing import CompositeObservation, _readonly


DEFAULT_MINIMUM_VIEWS = 2
DEFAULT_MAXIMUM_PIXELS = 4_194_304
DEFAULT_MAXIMUM_SOURCES = 128


def _integer(value, name, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(name+' must be an integer >= '+str(minimum))
    return value


def _array_sha(value):
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(value.dtype.str.encode('ascii'))
    digest.update(str(value.shape).encode('ascii'))
    digest.update(value.tobytes())
    return digest.hexdigest()


def _source_roster(expected, maximum_sources):
    if not isinstance(expected, Mapping) or not 1 <= len(expected) <= maximum_sources:
        raise ValueError('bounded nonempty complete same-art source hash mapping required')
    result = dict(expected)
    for source_id, digest in result.items():
        if (type(source_id) is not int or not 0 <= source_id <= np.iinfo(np.int64).max
                or not isinstance(digest, str) or len(digest) != 64
                or any(c not in '0123456789abcdef' for c in digest)):
            raise ValueError('integer original IDs and lowercase SHA256 fingerprints required')
    return dict(sorted(result.items()))


@dataclass(frozen=True)
class CleanOpaqueComponentResult:
    """Immutable source evidence, not an inferred opaque layer or output image."""

    _arrays: object
    _report_json: str

    @property
    def proposal(self):
        return self._arrays['proposal']

    @property
    def source_rgb(self):
        """Copied first-original RGB at proposals only; zeros elsewhere are invalid."""
        return self._arrays['source_rgb']

    @property
    def report(self):
        return json.loads(self._report_json)

    def to_arrays(self):
        return dict(self._arrays)


def fit_clean_opaque_components(observations, shape, *, drawing_id,
                               expected_source_hashes, existing_supported,
                               existing_alpha, existing_premultiplied,
                               zero_noise_confirmed=False,
                               zero_noise_provenance=None,
                               minimum_views=DEFAULT_MINIMUM_VIEWS,
                               maximum_pixels=DEFAULT_MAXIMUM_PIXELS,
                               maximum_sources=DEFAULT_MAXIMUM_SOURCES):
    """Propose same-paint unsupported nodes connected to accepted opaque seeds.

    Every node needs bit-identical RGB in all its visible originals and at least
    ``minimum_views`` distinct sources. Four-neighbor edges need that many
    jointly visible, equal-RGB sources. Supported nodes participate only when
    their accepted alpha is exactly one and their premultiplied color has the
    same bits as the constant original RGB. Every other supported node blocks
    propagation. A component without an accepted seed never proposes anything.

    ``expected_source_hashes`` is the complete same-art roster, with integer
    original IDs. Every source must occur once, chronologically, with its exact
    fingerprint and supplied drawing identity. Completeness relative to the
    scene and provenance of the accepted arrays remain caller contracts.
    Grain-disabled calls still validate the full roster but retain no RGB
    evidence or proposals. No source opacity labels are accepted.
    """
    minimum_views = _integer(minimum_views, 'minimum_views', 2)
    maximum_pixels = _integer(maximum_pixels, 'maximum_pixels', 1)
    maximum_sources = _integer(maximum_sources, 'maximum_sources', 2)
    try:
        shape = tuple(shape)
    except TypeError as error:
        raise ValueError('bounded positive canonical shape required') from error
    if (len(shape) != 2 or any(type(n) is not int or n < 1 for n in shape)
            or shape[0]*shape[1] > min(maximum_pixels, np.iinfo(np.int32).max)
            or minimum_views > maximum_sources):
        raise ValueError('bounded positive canonical shape and view settings required')
    if not isinstance(drawing_id, str) or not drawing_id:
        raise ValueError('explicit nonempty artwork identity required')
    if type(zero_noise_confirmed) is not bool:
        raise ValueError('independent boolean clean confirmation required')
    if (zero_noise_provenance is not None and
            (not isinstance(zero_noise_provenance, str) or not zero_noise_provenance.strip())):
        raise ValueError('clean provenance must be a nonempty string or None')
    if zero_noise_confirmed and zero_noise_provenance is None:
        raise ValueError('independent clean confirmation requires provenance')
    expected = _source_roster(expected_source_hashes, maximum_sources)
    supported, alpha, premultiplied = map(np.asarray,
        (existing_supported, existing_alpha, existing_premultiplied))
    if (supported.shape != shape or supported.dtype != bool
            or alpha.shape != shape or alpha.dtype != np.float32
            or premultiplied.shape != (*shape, 3) or premultiplied.dtype != np.float32
            or not np.isfinite(alpha).all() or not np.isfinite(premultiplied).all()
            or np.any((alpha < 0) | (alpha > 1))
            or np.any((premultiplied < 0) | (premultiplied > 255))):
        raise ValueError('finite float32 accepted P/alpha and boolean support required')
    inputs = dict(supported=supported, alpha=alpha, premultiplied=premultiplied)
    input_hashes = {name: _array_sha(value) for name, value in inputs.items()}
    h, w = shape
    count = np.zeros(shape, np.int64)
    first_source = np.full(shape, -1, np.int64)
    first_image = np.zeros((*shape, 3), np.float32)
    same_image = np.ones(shape, bool)
    horizontal = np.zeros((h, max(0, w-1)), np.int64)
    vertical = np.zeros((max(0, h-1), w), np.int64)
    source_ids, times, fingerprints = [], [], []
    screen_shape = None
    for raw in observations:
        try:
            obs = raw if isinstance(raw, CompositeObservation) else CompositeObservation(**vars(raw))
        except (TypeError, AttributeError) as error:
            raise ValueError('original CompositeObservation-compatible object required') from error
        source_id = int(obs.source_id)
        if (source_id not in expected or obs.drawing_id != drawing_id
                or (source_ids and (source_id <= source_ids[-1] or obs.time <= times[-1]))
                or (screen_shape is not None and obs.image.shape[:2] != screen_shape)
                or obs.known_opaque.any() or obs.known_transparent.any()):
            raise ValueError('complete chronological same-art unlabelled originals required')
        matrix = obs.local_to_screen
        if (not np.array_equal(matrix[:2, :2], np.eye(2))
                or not np.array_equal(matrix[2], [0, 0, 1])
                or not np.array_equal(matrix[:2, 2], np.rint(matrix[:2, 2]))):
            raise ValueError('whole-pixel original translations required')
        fingerprint = observation_fingerprint(obs)
        if fingerprint != expected[source_id]:
            raise ValueError('original source fingerprint differs from complete bound roster')
        source_ids.append(source_id)
        times.append(float(obs.time))
        fingerprints.append(fingerprint)
        screen_shape = obs.image.shape[:2]
        if not zero_noise_confirmed:
            continue
        selection = _slices(matrix, shape, screen_shape)
        if selection is None:
            continue
        local, screen = selection
        visible, image = obs.unoccluded[screen], obs.image[screen]
        fresh = visible & (count[local] == 0)
        first_image[local][fresh] = image[fresh]
        first_source[local][fresh] = source_id
        same_image[local] &= ~visible | _same_pixels(first_image[local], image)
        count[local] += visible
        y, x = local
        horizontal[y, slice(x.start, x.stop-1)] += (
            visible[:, :-1] & visible[:, 1:] & _same_pixels(image[:, :-1], image[:, 1:]))
        vertical[slice(y.start, y.stop-1), x] += (
            visible[:-1] & visible[1:] & _same_pixels(image[:-1], image[1:]))
    if source_ids != list(expected):
        raise ValueError('missing original from complete same-art source roster')
    same_image[count == 0] = False
    constant = (count >= minimum_views) & same_image & zero_noise_confirmed
    seed = constant & supported & (alpha == 1) & _same_pixels(first_image, premultiplied)
    protected = supported & ~seed
    eligible = constant & ~protected
    horizontal_used = ((horizontal >= minimum_views) & eligible[:, :-1]
        & eligible[:, 1:] & _same_pixels(first_image[:, :-1], first_image[:, 1:]))
    vertical_used = ((vertical >= minimum_views) & eligible[:-1] & eligible[1:]
        & _same_pixels(first_image[:-1], first_image[1:]))
    node = np.full(shape, -1, np.int32)
    node[eligible] = np.arange(int(eligible.sum()), dtype=np.int32)
    component = np.full(shape, -1, np.int32)
    proposal = np.zeros(shape, bool)
    if eligible.any():
        first = np.concatenate((node[:, :-1][horizontal_used], node[:-1][vertical_used]))
        second = np.concatenate((node[:, 1:][horizontal_used], node[1:][vertical_used]))
        graph = coo_matrix((np.ones(len(first), bool), (first, second)),
            shape=(int(eligible.sum()), int(eligible.sum()))).tocsr()
        number, labels = connected_components(graph, directed=False, return_labels=True)
        component[eligible] = labels
        seeded = np.zeros(number, bool)
        seeded[component[seed]] = True
        proposal[eligible] = seeded[labels] & ~supported[eligible]
    else:
        number, seeded = 0, np.zeros(0, bool)
    source_rgb = np.zeros_like(first_image)
    source_rgb[proposal] = first_image[proposal]
    arrays = dict(proposal=proposal, source_rgb=source_rgb, first_image=first_image,
        first_source=first_source, observation_count=count, same_image=same_image,
        constant_observed=constant, existing_supported=supported,
        accepted_opaque_seed=seed, protected_supported=protected, eligible=eligible,
        horizontal_joint_count=horizontal, vertical_joint_count=vertical,
        horizontal_used=horizontal_used, vertical_used=vertical_used, component_id=component)
    if any(_array_sha(value) != input_hashes[name] for name, value in inputs.items()):
        raise ValueError('accepted canonical inputs changed during source collection')
    report = dict(schema='clean_constant_opaque_component_prior_v1', drawing_id=drawing_id,
        shape=list(shape), screen_shape=list(screen_shape), minimum_views=minimum_views,
        maximum_pixels=maximum_pixels, maximum_sources=maximum_sources,
        source_ids=source_ids, source_times=times, source_fingerprints=fingerprints,
        source_hashes={str(i): value for i, value in expected.items()},
        all_expected_sources_verified=True, zero_noise_confirmed=zero_noise_confirmed,
        zero_noise_provenance=zero_noise_provenance, input_array_sha256=input_hashes,
        observed_pixels=int((count > 0).sum()), constant_observed_pixels=int(constant.sum()),
        source_varying_pixels=int(((count > 0) & ~same_image).sum()),
        eligible_pixels=int(eligible.sum()), accepted_seed_pixels=int(seed.sum()),
        protected_supported_pixels=int(protected.sum()), component_count=int(number),
        seeded_component_count=int(seeded.sum()), proposal_pixels=int(proposal.sum()),
        positive_horizontal_edges=int(horizontal_used.sum()),
        positive_vertical_edges=int(vertical_used.sum()),
        retained_evidence_bytes=sum(value.nbytes for value in arrays.values()),
        existing_supported_proposed=bool((proposal & supported).any()),
        source_rgb_valid_only_on_proposal=True, proposed_rgb_copied_from_first_original=True,
        coefficient_arrays_modified=False, renderer_support_modified=False,
        query_or_target_artwork_access=False, source_opacity_labels_used=False,
        grain_enabled=False, source_rgb_collection_enabled=zero_noise_confirmed,
        semantics='explicit constant-opaque-material continuity prior, NOT identified opacity or material',
        opacity_or_pixel_perfect_certificate=False,
        limitations=[
            'Caller binds the complete scene roster, accepted canonical archive, clean declaration, geometry and visibility.',
            'An accepted exact-alpha-one seed is an input estimate, not an independently certified material label.',
            'A transparent region over the seed color can join the component and be falsely painted at a new background.',
            'Fractional same-color edges can also satisfy every equality while requiring a different novel-background composite.',
            'Repeated edgewise joint visibility does not guarantee one original contains the entire connected path.',
            'Different colors, all other supported states, unseen nodes and unseeded components block propagation.',
            'Only original integer-translated, unoccluded samples are used; no automatic segmentation is established.',
            'No native overlay, interpolation, output support or noisy-input proposal is produced.'])
    immutable = MappingProxyType({name: _readonly(value) for name, value in arrays.items()})
    return CleanOpaqueComponentResult(immutable, json.dumps(report, sort_keys=True, allow_nan=False))
