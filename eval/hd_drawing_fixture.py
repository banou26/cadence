"""Lazy native-resolution drawing controls with integer-only scene placement.

Artwork is drawn procedurally at the requested canonical resolution, never
enlarged from another raster. Identity, background and visibility are supplied
controls. Only yielded InverseObservation objects belong in recovery input.
"""
from dataclasses import dataclass
from functools import cached_property
import math

import cv2
import numpy as np

from eval.decomposition_fixture import OracleLayers
from eval.inverse_drawing_fixture import InverseObservation


CONTEXT_PROVENANCE = ('supplied clean native background and binary foreground occlusion; '
                      'procedural controlled scene, not automatic inference')
EXPOSURE_RULE = 'drawing a/b alternate every six source frames; right-continuous 24fps exposure'
QUERY_ROUNDING = 'linear interpolation of integer source anchors, then numpy.rint ties-to-even'
GRAIN_MODEL = ('sigma times sqrt(.75)*(cos(.08*source_id)*fixed0 + sin(.08*source_id)*fixed1) '
               '+ sqrt(.25)*independent_source; spatial Gaussian sigma .65; shared BGR noise')


def _readonly(value, dtype=None):
    result = np.ascontiguousarray(value, dtype=dtype)
    return np.frombuffer(result.tobytes(), dtype=result.dtype).reshape(result.shape)


def _shape(value):
    value = tuple(value)
    if (len(value) != 2 or any(not isinstance(part, (int, np.integer))
                             or isinstance(part, (bool, np.bool_)) or part < 32 for part in value)):
        raise ValueError('canvas shapes must be integer H,W with dimensions at least 32')
    return tuple(map(int, value))


def _paste(local, matrix, screen_shape):
    """Exact integer copy, including clipped support; no image resampling."""
    if not np.array_equal(matrix[:2, :2], np.eye(2)) or not np.array_equal(matrix[:2, 2], np.rint(matrix[:2, 2])):
        raise ValueError('HD control requires integer translation with no scale or rotation')
    tx, ty = matrix[:2, 2].astype(int)
    height, width = screen_shape
    result = np.zeros((*screen_shape, *local.shape[2:]), local.dtype)
    x0, y0, x1, y1 = max(0, tx), max(0, ty), min(width, tx + local.shape[1]), min(height, ty + local.shape[0])
    if x1 > x0 and y1 > y0:
        result[y0:y1, x0:x1] = local[y0 - ty:y1 - ty, x0 - tx:x1 - tx]
    return result


class _Painter:
    def __init__(self, shape):
        self.shape = shape
        self.p = np.zeros((*shape, 3), np.float32)
        self.a = np.zeros(shape, np.float32)
        self.sx, self.sy = shape[1] / 520, shape[0] / 680
        self.outline = max(1, round(3 * min(self.sx, self.sy)))
        self.ink = (28, 32, 35)

    def point(self, xy):
        return round(xy[0] * self.sx), round(xy[1] * self.sy)

    def paint(self, mask, color):
        alpha = mask.astype(np.float32) / 255
        self.p = alpha[..., None] * np.asarray(color, np.float32) + (1 - alpha[..., None]) * self.p
        self.a = alpha + (1 - alpha) * self.a

    def polygon(self, points, color, outline=True):
        points = np.array([self.point(point) for point in points], np.int32)
        mask = np.zeros(self.shape, np.uint8)
        cv2.fillPoly(mask, [points], 255, lineType=cv2.LINE_AA)
        self.paint(mask, color)
        if outline:
            mask[:] = 0
            cv2.polylines(mask, [points], True, 255, self.outline, cv2.LINE_AA)
            self.paint(mask, self.ink)

    def line(self, points, color=None, width=None, antialias=True):
        mask = np.zeros(self.shape, np.uint8)
        points = np.array([self.point(point) for point in points], np.int32)
        cv2.polylines(mask, [points], False, 255, self.outline if width is None else width,
                      cv2.LINE_AA if antialias else cv2.LINE_8)
        self.paint(mask, self.ink if color is None else color)
        return mask

    def ellipse(self, center, axes, color, outline=True):
        mask = np.zeros(self.shape, np.uint8)
        axes = max(1, round(axes[0] * self.sx)), max(1, round(axes[1] * self.sy))
        cv2.ellipse(mask, self.point(center), axes, 0, 0, 360, 255, -1, cv2.LINE_AA)
        self.paint(mask, color)
        if outline:
            mask[:] = 0
            cv2.ellipse(mask, self.point(center), axes, 0, 0, 360, 255, self.outline, cv2.LINE_AA)
            self.paint(mask, self.ink)


def _artwork(identity, shape):
    painter = _Painter(shape)
    poly, line, ellipse = painter.polygon, painter.line, painter.ellipse
    skin, cloth, shadow = (167, 207, 232), (172, 169, 153), (118, 124, 116)
    poly([(166, 253), (280, 247), (327, 388), (339, 600), (290, 622), (249, 600),
          (213, 629), (124, 613), (132, 424)], cloth)
    poly([(143, 393), (171, 421), (169, 588), (200, 619), (124, 613)], shadow, False)
    poly([(273, 309), (297, 388), (293, 549), (321, 607), (339, 600), (327, 388)], shadow, False)
    poly([(174, 614), (209, 614), (215, 648), (185, 659), (147, 655), (146, 644)], (61, 64, 61))
    poly([(267, 612), (301, 606), (321, 646), (331, 655), (281, 659), (267, 647)], (61, 64, 61))
    if identity == 'a':
        poly([(165, 270), (134, 289), (108, 357), (120, 411), (162, 406), (158, 366), (184, 312)], cloth)
        poly([(124, 404), (156, 401), (161, 424), (145, 441), (128, 432)], skin)
        poly([(279, 269), (311, 274), (349, 326), (403, 279), (424, 304), (354, 366), (330, 359), (287, 319)], cloth)
        hand = [(399, 282), (413, 267), (430, 267), (442, 278), (437, 303), (421, 309), (410, 300)]
        staff_top, staff_bottom = (430, 93), (430, 655)
    else:
        poly([(165, 270), (134, 290), (104, 346), (91, 319), (66, 337), (103, 391), (124, 388), (182, 310)], cloth)
        poly([(69, 338), (55, 325), (59, 302), (68, 293), (82, 300), (94, 322)], skin)
        poly([(279, 268), (311, 273), (358, 314), (422, 251), (445, 276), (363, 359), (343, 357), (286, 316)], cloth)
        hand = [(418, 253), (430, 239), (449, 238), (461, 253), (455, 276), (440, 282), (429, 269)]
        staff_top, staff_bottom = (455, 105), (413, 655)
    line([staff_top, staff_bottom], (30, 38, 43), width=max(3, round(10 * painter.sx)))
    line([staff_top, staff_bottom], (103, 142, 169), width=max(1, round(4 * painter.sx)))
    ellipse(staff_top, (15, 19), (83, 132, 119))
    poly([(staff_top[0], staff_top[1] - 13), (staff_top[0] + 8, staff_top[1]),
          (staff_top[0], staff_top[1] + 12), (staff_top[0] - 8, staff_top[1])], (131, 210, 185), False)
    cord_start = (staff_top[0] + 17, staff_top[1])
    cord_end = (staff_top[0] + 44, staff_top[1])
    thin = line([cord_start, cord_end], width=1, antialias=False) > 0
    poly(hand, skin)
    line([(hand[1][0] + 2, hand[1][1] + 8), (hand[2][0] - 2, hand[2][1] + 11)], width=1)
    poly([(208, 198), (267, 195), (276, 258), (247, 280), (207, 251)], skin)
    poly([(198, 230), (218, 247), (244, 258), (269, 231), (290, 252), (251, 294), (221, 280), (184, 251)], (76, 88, 85))
    poly([(190, 101), (265, 85), (299, 122), (292, 173), (277, 199), (256, 218), (218, 204), (192, 172)], skin)
    ellipse((294, 154), (10, 18), skin)
    poly([(171, 124), (175, 91), (193, 67), (205, 41), (224, 64), (246, 37), (263, 61),
          (291, 72), (309, 104), (303, 133), (292, 162), (278, 121), (262, 147),
          (244, 111), (224, 135), (211, 103), (199, 147), (184, 133)], (67, 81, 98))
    for points in ([(193, 80), (188, 105), (194, 125)], [(218, 75), (227, 91), (230, 113)],
                   [(250, 65), (265, 87), (271, 108)], [(284, 87), (294, 106), (291, 122)]):
        line(points, (111, 129, 148), width=max(1, round(2 * painter.sx)))
    line([(246, 38), (240, 23)], width=1, antialias=False)
    line([(205, 42), (197, 30)], width=1, antialias=False)
    eye_y = 145 if identity == 'a' else 148
    poly([(238, eye_y - 8), (258, eye_y - 7), (265, eye_y + 5), (243, eye_y + 7)], (218, 224, 223))
    ellipse((254, eye_y), (5, 8), (93, 134, 124), False)
    ellipse((255, eye_y), (2, 6), (23, 35, 35), False)
    ellipse((256, eye_y - 3), (1, 2), (246, 248, 244), False)
    line([(237, eye_y - 8), (258, eye_y - 7), (265, eye_y - 1)])
    line([(213, 144), (226, 140)], width=max(1, round(2 * painter.sx)))
    line([(273, 155), (281, 170), (273, 172)], width=max(1, round(2 * painter.sx)))
    line([(258, 189), (277, 185 if identity == 'a' else 192)], width=1)
    line([(239, 131), (259, 130 if identity == 'a' else 135)], width=max(1, round(2 * painter.sx)))
    poly([(139, 421), (307, 416), (311, 443), (140, 446)], (63, 71, 78))
    poly([(230, 417), (258, 417), (258, 444), (230, 445)], (135, 163, 179))
    poly([(236, 422), (253, 422), (253, 439), (236, 440)], (58, 63, 64), False)
    poly([(154, 444), (188, 446), (193, 489), (166, 502), (146, 490)], (79, 97, 110))
    line([(157, 455), (181, 458), (181, 482)], width=1)
    for points in ([(189, 309), (180, 387)], [(230, 300), (239, 408)], [(273, 326), (283, 398)],
                   [(208, 457), (197, 575), (208, 600)], [(271, 458), (283, 575)],
                   [(145, 515), (145, 587)], [(233, 502), (242, 571)]):
        line(points, (85, 103, 104), width=max(1, round(2 * painter.sx)))
    return _readonly(painter.p), _readonly(painter.a), _readonly(thin)


@dataclass(frozen=True)
class HDDrawingCase:
    noise_sigma: float
    screen_shape: tuple[int, int]
    local_shape: tuple[int, int]
    source_fps: float = 24.
    duration: float = 2.
    drawing_ids: tuple[str, str] = ('a', 'b')
    context_provenance: str = CONTEXT_PROVENANCE
    exposure_rule: str = EXPOSURE_RULE
    query_rounding: str = QUERY_ROUNDING
    grain_model: str = GRAIN_MODEL

    def __post_init__(self):
        if not math.isfinite(self.noise_sigma) or self.noise_sigma < 0:
            raise ValueError('noise sigma must be finite and nonnegative')
        if self.source_fps != 24 or self.duration != 2 or self.drawing_ids != ('a', 'b'):
            raise ValueError('this fixture has fixed 24fps, two seconds, and drawing IDs a/b')
        object.__setattr__(self, 'screen_shape', _shape(self.screen_shape))
        object.__setattr__(self, 'local_shape', _shape(self.local_shape))

    @property
    def name(self):
        return 'native_hd_integer_noise' if self.noise_sigma else 'native_hd_integer_clean'

    @property
    def source_ids(self):
        return tuple(range(49))

    @property
    def training_source_ids(self):
        return tuple(index for index in self.source_ids if index % 4 != 1)

    @property
    def heldout_source_ids(self):
        return tuple(range(1, 49, 4))

    @property
    def times(self):
        return _readonly(np.arange(49, dtype=np.float64) / self.source_fps)

    def _source_id(self, source_id):
        if (not isinstance(source_id, (int, np.integer)) or isinstance(source_id, (bool, np.bool_))
                or not 0 <= source_id < 49):
            raise ValueError('source ID must be in 0..48')
        return int(source_id)

    def source_local_to_screen(self, source_id):
        source_id = self._source_id(source_id)
        height, width = self.screen_shape
        matrix = np.eye(3, dtype=np.float64)
        matrix[:2, 2] = [round(width * 200 / 1920) + source_id * max(1, round(width * 22 / 1920)),
                          (height - self.local_shape[0]) // 2]
        return matrix

    def drawing_id_at_source(self, source_id):
        return self.drawing_ids[(self._source_id(source_id) // 6) % 2]

    @cached_property
    def truth(self):
        return HDDrawingTruth(self)

    def source_observation(self, source_id):
        source_id = self._source_id(source_id)
        time = source_id / self.source_fps
        context = self.truth.layers_at(time)
        image = self.truth.render_context(context)
        if self.noise_sigma:
            image = np.clip(image + self.noise_sigma * self.truth.grain_at_source(source_id)[..., None], 0, 255)
        return InverseObservation(source_id, self.drawing_id_at_source(source_id), time,
                                  image, context.background, self.source_local_to_screen(source_id),
                                  context.occluder_alpha == 0)

    def _partition(self, drawing_id, source_ids):
        if drawing_id not in self.drawing_ids:
            raise ValueError('unknown drawing ID')
        for source_id in source_ids:
            if self.drawing_id_at_source(source_id) == drawing_id:
                yield self.source_observation(source_id)

    def input_observations(self, drawing_id):
        return self._partition(drawing_id, self.training_source_ids)

    def heldout_observations(self, drawing_id):
        return self._partition(drawing_id, self.heldout_source_ids)


class HDDrawingTruth:
    """Evaluation-only clean art and scene; lazy, with no source-frame cache."""

    def __init__(self, case):
        self._case = case
        self.local_shape, self.screen_shape = case.local_shape, case.screen_shape
        self.source_fps, self.end_time = case.source_fps, case.duration
        artwork = {identity: _artwork(identity, self.local_shape) for identity in case.drawing_ids}
        self.premultiplied = {identity: values[0] for identity, values in artwork.items()}
        self.alpha = {identity: values[1] for identity, values in artwork.items()}
        self.thin_appendage = {identity: values[2] for identity, values in artwork.items()}
        self.never_observed_foreground = {}
        h, w = self.local_shape
        for identity in case.drawing_ids:
            mask = np.zeros(self.local_shape, bool)
            cy, cx = round(.65 * h), round(.46 * w)
            ry, rx = max(1, round(4 * h / 680)), max(1, round(8 * w / 520))
            mask[cy - ry:cy + ry + 1, cx - rx:cx + rx + 1] = True
            if not np.all(self.alpha[identity][mask] == 1):
                raise ValueError('declared never-visible patch must be inside opaque artwork')
            self.never_observed_foreground[identity] = _readonly(mask)

    def _sample(self, time):
        time = float(time)
        if not math.isfinite(time) or not 0 <= time <= self.end_time:
            raise ValueError('query time must be within the observed 0..2 seconds')
        return time * self.source_fps

    def local_to_screen(self, time):
        sample = self._sample(time)
        first, second = int(math.floor(sample)), min(48, int(math.floor(sample)) + 1)
        fraction = sample - first
        start, stop = self._case.source_local_to_screen(first), self._case.source_local_to_screen(second)
        matrix = np.eye(3)
        matrix[:2, 2] = np.rint((1 - fraction) * start[:2, 2] + fraction * stop[:2, 2])
        return matrix

    def drawing_id_at(self, time):
        return self._case.drawing_id_at_source(min(48, int(math.floor(self._sample(time) + 1e-9))))

    @cached_property
    def _painting(self):
        h, w = self.screen_shape
        pan_step = max(1, round(w * 7 / 1920))
        width = w + 48 * pan_step + 8
        image = np.empty((h, width, 3), np.uint8)
        for y in range(h):
            t = y / h
            image[y] = np.rint(np.array([214, 210, 182]) * (1 - t) + np.array([122, 145, 138]) * t)
        rng = np.random.default_rng(720)
        def polygon(points, color):
            cv2.fillPoly(image, [np.array(points, np.int32)], color, lineType=cv2.LINE_AA)
        polygon([(0, int(.47*h)), (int(.2*width), int(.23*h)), (int(.42*width), int(.44*h)),
                 (int(.65*width), int(.27*h)), (width, int(.44*h)), (width,h), (0,h)], (132, 154, 140))
        for index in range(15):
            x = round(index * width / 14)
            top = int(rng.uniform(.16,.31) * h)
            bottom = int(.70*h)
            radius = int(rng.uniform(.035,.065) * width)
            trunk = max(3, round(w * .005))
            cv2.rectangle(image, (x-trunk,top), (x+trunk,bottom), (70,91,94), -1)
            for level in range(5):
                yy = top + int((bottom-top)*level/6)
                span = int(radius*(.45+.12*level))
                polygon([(x,yy-int(.04*h)),(x-span,yy+int(.12*h)),(x-int(.4*span),yy+int(.09*h)),
                         (x+span,yy+int(.13*h)),(x+int(.5*span),yy+int(.07*h))],
                        (65+index%3*9,109+index%4*7,77+level*5))
        wall_top, wall_bottom = int(.53*h), int(.76*h)
        cv2.rectangle(image,(0,wall_top),(width,wall_bottom),(150,161,156),-1)
        row_height, block_width = max(12,round(h*.065)), max(30,round(w*.11))
        for row, yy in enumerate(range(wall_top,wall_bottom,row_height)):
            cv2.line(image,(0,yy),(width,yy),(107,124,119),max(1,round(h/540)))
            for xx in range(-block_width,width+block_width,block_width):
                x=xx+(row%2)*block_width//2
                cv2.line(image,(x,yy),(x,min(yy+row_height,wall_bottom)),(111,128,123),max(1,round(h/540)))
        polygon([(0,wall_bottom),(width,wall_bottom),(width,h),(0,h)],(130,145,143))
        for index in range(10):
            x=round(index*width/9)
            cv2.line(image,(width//2,wall_bottom),(x,h),(103,120,120),max(1,round(h/540)))
        for fraction in (.80,.86,.93):
            cv2.line(image,(0,round(fraction*h)),(width,round(fraction*h)),(103,120,120),max(1,round(h/540)))
        return _readonly(image)

    @cached_property
    def _occluder(self):
        h,w = self.screen_shape
        image, alpha = np.zeros((h,w,3),np.uint8), np.zeros((h,w),np.uint8)
        thickness=max(1,round(3*h/1080))
        def rectangle(x0,y0,x1,y1,color,outline=True):
            cv2.rectangle(image,(x0,y0),(x1,y1),color,-1,cv2.LINE_8)
            cv2.rectangle(alpha,(x0,y0),(x1,y1),255,-1,cv2.LINE_8)
            if outline:
                cv2.rectangle(image,(x0,y0),(x1,y1),(65,77,77),thickness,cv2.LINE_8)
                cv2.rectangle(alpha,(x0,y0),(x1,y1),255,thickness,cv2.LINE_8)
        anchor_y=int(self._case.source_local_to_screen(0)[1,2])
        rail_y=anchor_y+round(.65*self.local_shape[0])
        rail_half=max(4,round(.027*self.local_shape[0]))
        rectangle(0,rail_y-rail_half,w-1,rail_y+rail_half,(157,167,163))
        rectangle(0,rail_y-rail_half,w-1,rail_y-rail_half+max(2,thickness*2),(193,198,188),False)
        for center in (655,1475):
            x=round(center*w/1920); half=max(8,round(45*w/1920))
            top=round(.10*h)
            rectangle(x-half,top,x+half,h-1,(159,169,165))
            rectangle(x+half//2,top,x+half,h-1,(123,140,136),False)
            rectangle(x-half-thickness*4,top-thickness*9,x+half+thickness*4,top+thickness*3,(180,188,180))
            rectangle(x-half-thickness*5,h-thickness*18,x+half+thickness*5,h-1,(142,157,151))
            for offset in (-.5,0,.5):
                xx=x+round(offset*half)
                cv2.line(image,(xx,top+thickness*8),(xx,h-thickness*20),(133,151,146),max(1,thickness//2))
        a=alpha.astype(np.float32)/255
        return _readonly(image.astype(np.float32)*a[...,None]), _readonly(a)

    def background_at(self, time):
        sample=self._sample(time)
        shift=round(sample*max(1,round(self.screen_shape[1]*7/1920)))
        width=self.screen_shape[1]
        result=self._painting[:,shift:shift+width].astype(np.float32)
        result += round(6*math.sin(2*math.pi*(sample/24)/8))
        return np.clip(result,0,255)

    def layers_at(self, time):
        matrix=self.local_to_screen(time)
        identity=self.drawing_id_at(time)
        p=_paste(self.premultiplied[identity],matrix,self.screen_shape)
        a=_paste(self.alpha[identity],matrix,self.screen_shape)
        occluder_p,occluder_a=self._occluder
        return OracleLayers(self.background_at(time),p,a,occluder_p,occluder_a,matrix,identity)

    @staticmethod
    def render_context(context):
        image=context.target_premultiplied+(1-context.target_alpha[...,None])*context.background
        return context.occluder_premultiplied+(1-context.occluder_alpha[...,None])*image

    def render(self,time):
        return self.render_context(self.layers_at(time))

    def _grain_field(self,seed):
        field=np.random.default_rng(seed).standard_normal(self.screen_shape,dtype=np.float32)
        field=cv2.GaussianBlur(field,(0,0),.65)
        field/=max(float(field.std()),1e-6)
        return field

    @cached_property
    def _grain_basis(self):
        return _readonly(self._grain_field(731)), _readonly(self._grain_field(732))

    def grain_at_source(self,source_id):
        source_id=self._case._source_id(source_id)
        first,second=self._grain_basis
        correlated=math.cos(.08*source_id)*first+math.sin(.08*source_id)*second
        return math.sqrt(.75)*correlated+math.sqrt(.25)*self._grain_field(9000+source_id)


def make_hd_drawing_case(*, noise_sigma=0., screen_shape=(1080,1920), local_shape=None):
    """Create a lazy case; metadata does not allocate any image or drawing raster."""
    screen_shape=_shape(screen_shape)
    if local_shape is None:
        scale=screen_shape[0]/1080
        local_shape=(max(32,round(680*scale)),max(32,round(520*scale)))
    return HDDrawingCase(float(noise_sigma),screen_shape,_shape(local_shape))
