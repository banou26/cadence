"""Image-only shape features from color regions, never layer or artwork labels.

Segmentation and padded binary-mask SIFT are proposal generators. Region bounds,
areas and colors are diagnostics; region centroids are not correspondences.
Original input pixels are retained only by hash, not modified or rendered.
"""
from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
from types import MappingProxyType

import cv2
import numpy as np
from scipy.ndimage import find_objects
from skimage.segmentation import felzenszwalb


MAXIMUM_PIXELS = 4_194_304


def _immutable(value):
    if isinstance(value, np.ndarray):
        value = np.ascontiguousarray(value)
        return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)
    if isinstance(value, Mapping):
        return MappingProxyType({key: _immutable(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_immutable(item) for item in value)
    return value


@dataclass(frozen=True)
class RegionFeatureConfig:
    scale: float = 120.
    sigma: float = .8
    min_size: int = 24
    max_regions: int = 512
    max_features_per_region: int = 64
    mask_padding: int = 32

    def __post_init__(self):
        for name in ('scale', 'sigma'):
            value = getattr(self, name)
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
                    or not np.isfinite(value) or value < 0 or (name == 'scale' and value == 0)):
                raise ValueError('finite positive scale and nonnegative spatial sigma required')
            object.__setattr__(self, name, float(value))
        bounds = dict(min_size=(1, MAXIMUM_PIXELS), max_regions=(1, MAXIMUM_PIXELS),
                      max_features_per_region=(1, 4096), mask_padding=(8, 512))
        for name, (lower, upper) in bounds.items():
            value = getattr(self, name)
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
                    or not lower <= value <= upper):
                raise ValueError(f'{name} must be an integer in [{lower},{upper}]')
            object.__setattr__(self, name, int(value))


@dataclass(frozen=True)
class RegionFeatures:
    """Detached feature coordinates and complete region proposal accounting.

    Coordinates are SIFT locations in the supplied image, not region centers.
    A descriptor may lie just outside its binary region. Different region masks
    can generate the same XY; their region IDs remain distinct and must not be
    mistaken for independent whole-layer evidence by a matching consumer.
    Synthetic tables may supply only ``region_id`` in each region record.
    """
    points: np.ndarray
    descriptors: np.ndarray
    region_ids: np.ndarray
    colors: np.ndarray
    region_records: tuple
    image_shape: tuple
    source_pixel_sha256: str
    source_dtype: str
    config: RegionFeatureConfig = field(default_factory=RegionFeatureConfig)

    def __post_init__(self):
        if (not isinstance(self.config, RegionFeatureConfig) or len(self.image_shape) != 2
                or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 1
                       for v in self.image_shape)
                or int(self.image_shape[0])*int(self.image_shape[1]) > MAXIMUM_PIXELS):
            raise ValueError('bounded image shape and RegionFeatureConfig required')
        shape = tuple(map(int, self.image_shape))
        n = len(self.points)
        for name, dtype, expected in (('points', np.float32, (n, 2)),
                ('descriptors', np.float32, (n, 128)), ('region_ids', np.int64, (n,)),
                ('colors', np.float32, (n, 3))):
            value = getattr(self, name)
            if not isinstance(value, np.ndarray) or value.dtype != dtype or value.shape != expected:
                raise ValueError('exact feature dtype and shape required: '+name)
            if not np.isfinite(value).all():
                raise ValueError('finite region features required')
        if (np.any(self.points < 0) or np.any(self.points[:, 0] >= shape[1])
                or np.any(self.points[:, 1] >= shape[0])
                or np.any((self.colors < 0) | (self.colors > 255))):
            raise ValueError('feature points must be in-image and colors must be in [0,255]')
        records = tuple(self.region_records)
        if (any(not isinstance(row, Mapping) or type(row.get('region_id')) is not int
                or row['region_id'] < 0 for row in records)
                or len({row['region_id'] for row in records}) != len(records)
                or not set(self.region_ids.tolist()).issubset({row['region_id'] for row in records})):
            raise ValueError('all feature IDs require distinct nonnegative region records')
        if (type(self.source_pixel_sha256) is not str or len(self.source_pixel_sha256) != 64
                or any(c not in '0123456789abcdef' for c in self.source_pixel_sha256)
                or self.source_dtype not in ('uint8', 'float32')):
            raise ValueError('exact original pixel hash and input dtype required')
        for name in ('points', 'descriptors', 'region_ids', 'colors'):
            object.__setattr__(self, name, _immutable(getattr(self, name)))
        object.__setattr__(self, 'region_records', _immutable(records))
        object.__setattr__(self, 'image_shape', shape)


def extract_region_features(image, *, config=None):
    """Segment one BGR image and detect features on each padded binary mask.

    The input is uint8 or float32 BGR in [0,255], at least16 pixels per side and
    at most4,194,304 pixels. Felzenszwalb sees a separate normalized color copy.
    SIFT sees only0/255 binary region shapes, never source texture. A conservative
    ``5.5 * keypoint.size + 2`` footprint excludes viewport-border evidence and
    descriptors reaching the padded mask crop boundary, with separate counts.
    This is an analysis exclusion, not a proven material/visibility footprint.
    Regions are budgeted by descending area, then label ID; every region remains
    recorded. Feature coordinates are never derived from a region centroid.
    """
    config = RegionFeatureConfig() if config is None else config
    if not isinstance(config, RegionFeatureConfig):
        raise ValueError('RegionFeatureConfig required')
    if (not isinstance(image, np.ndarray) or image.dtype not in (np.dtype('uint8'), np.dtype('float32'))
            or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 16
            or image.shape[0]*image.shape[1] > MAXIMUM_PIXELS
            or not np.isfinite(image).all() or np.any((image < 0) | (image > 255))):
        raise ValueError('bounded finite uint8 or float32 BGR image in [0,255] required')
    original_hash = hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()
    shape = image.shape[:2]
    analysis = np.ascontiguousarray(image, dtype=np.float32)/np.float32(255)
    labels = felzenszwalb(analysis, scale=config.scale, sigma=config.sigma,
                         min_size=config.min_size, channel_axis=-1)
    ids, areas = np.unique(labels, return_counts=True)
    if (labels.shape != shape or labels.dtype.kind not in 'iu'
            or not np.array_equal(ids, np.arange(len(ids)))):
        raise ValueError('segmentation must return contiguous nonnegative region IDs')
    boxes = find_objects(labels+1, max_label=len(ids))
    colors = np.column_stack([np.bincount(labels.ravel(), weights=image[..., channel].ravel(),
                              minlength=len(ids))/areas for channel in range(3)]).astype(np.float32)
    records = []
    for region_id, (box, area, color) in enumerate(zip(boxes, areas, colors, strict=True)):
        ys, xs = box
        records.append(dict(region_id=region_id, area=int(area),
            bbox=[xs.start, ys.start, xs.stop-xs.start, ys.stop-ys.start], color=color.tolist(),
            touches_viewport=xs.start == 0 or ys.start == 0 or xs.stop == shape[1] or ys.stop == shape[0],
            feature_count=0, detected_keypoints=0, viewport_excluded=0, mask_crop_excluded=0, duplicate_xy_excluded=0,
            feature_budget_excluded=0, status='region_budget_excluded'))
    order = sorted(range(len(records)), key=lambda i: (-records[i]['area'], i))[:config.max_regions]
    detector = cv2.SIFT_create(nfeatures=4*config.max_features_per_region)
    points, descriptors, owners, feature_colors = [], [], [], []
    for region_id in order:
        record = records[region_id]
        x, y, width, height = record['bbox']
        mask = np.pad((labels[y:y+height, x:x+width] == region_id).astype(np.uint8)*255,
                      config.mask_padding, mode='constant')
        keypoints, values = detector.detectAndCompute(mask, None)
        if values is None:
            record['status'] = 'no_shape_features'
            continue
        if (values.dtype != np.float32 or values.shape != (len(keypoints), 128)
                or not np.isfinite(values).all()):
            raise ValueError('SIFT returned invalid binary-shape descriptors')
        record['detected_keypoints'] = len(keypoints)
        ranked = sorted(range(len(keypoints)), key=lambda i: (
            -keypoints[i].response, keypoints[i].pt[1], keypoints[i].pt[0],
            keypoints[i].size, keypoints[i].angle, keypoints[i].octave,
            keypoints[i].class_id, values[i].tobytes()))
        seen = set()
        for index in ranked:
            keypoint = keypoints[index]
            px, py = keypoint.pt[0]+x-config.mask_padding, keypoint.pt[1]+y-config.mask_padding
            radius = 5.5*keypoint.size+2
            if (not np.isfinite((px, py, radius, keypoint.response, keypoint.angle)).all()
                    or radius <= 2):
                raise ValueError('SIFT returned invalid binary-shape keypoint geometry')
            if min(px, py, shape[1]-1-px, shape[0]-1-py) <= radius:
                record['viewport_excluded'] += 1
                continue
            mx, my = keypoint.pt
            if min(mx, my, mask.shape[1]-1-mx, mask.shape[0]-1-my) <= radius:
                record['mask_crop_excluded'] += 1
                continue
            position = (np.float32(px), np.float32(py))
            if position in seen:
                record['duplicate_xy_excluded'] += 1
                continue
            seen.add(position)
            if record['feature_count'] >= config.max_features_per_region:
                record['feature_budget_excluded'] += 1
                continue
            points.append(position)
            descriptors.append(values[index])
            owners.append(region_id)
            feature_colors.append(colors[region_id])
            record['feature_count'] += 1
        record['status'] = 'shape_features' if record['feature_count'] else 'shape_features_excluded'
    if hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest() != original_hash:
        raise ValueError('input pixels changed during region feature extraction')
    return RegionFeatures(points=np.asarray(points, np.float32).reshape(-1, 2),
        descriptors=np.asarray(descriptors, np.float32).reshape(-1, 128),
        region_ids=np.asarray(owners, np.int64), colors=np.asarray(feature_colors, np.float32).reshape(-1, 3),
        region_records=tuple(records), image_shape=shape,
        source_pixel_sha256=original_hash, source_dtype=str(image.dtype), config=config)
