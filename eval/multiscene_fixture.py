"""Independent lazy native scenes; supplied context, not automatic anime recovery.

Only source_observation()/input_observations() belong in fitting. Artwork,
fractional coverage and clean query renderers remain evaluation-only truth.
Native artwork is rasterized at its native canonical size, never upscaled.
"""
from dataclasses import dataclass
from functools import cached_property
import math

import cv2
import numpy as np

from eval.decomposition_fixture import OracleLayers
from eval.hd_drawing_fixture import HDDrawingCase, _paste, _readonly, _shape
from eval.inverse_drawing_fixture import InverseObservation


SCENE_IDS = ('platform', 'desk', 'coast')
DEVELOPMENT_SCENES = ('platform',)
HOLDOUT_SCENES = ('desk', 'coast')
GRAIN_VARIANTS = ('neutral_correlated', 'independent_bgr', 'colored_correlated')
CONTEXT = ('supplied clean background, finite target canvas, drawing IDs, integer placement '
           'and binary foreground visibility; independent procedural scene, not automatic inference')


@dataclass(frozen=True)
class SceneDeclaration:
    scene_id: str
    role: str
    title: str
    native_local_shape: tuple[int, int]
    exposure_frames: int
    grain_variant: str
    seed: int
    background_step: tuple[int, int]


SCENES = (
    SceneDeclaration('platform', 'development', 'Commuter and umbrella on a tram platform',
        (650, 560), 6, 'neutral_correlated', 150701, (3, 0)),
    SceneDeclaration('desk', 'holdout', 'Rotating desk fan beside a window and books',
        (520, 610), 3, 'independent_bgr', 150809, (1, 2)),
    SceneDeclaration('coast', 'holdout', 'Distant flag carrier crossing a seaside pier post',
        (260, 250), 8, 'colored_correlated', 150913, (2, 0)),
)
SCENE_SPECS = tuple(dict(scene_id=scene.scene_id, role=scene.role, seed=scene.seed,
    default_grain=scene.grain_variant, description=scene.title,
    native_local_shape=list(scene.native_local_shape), exposure_frames=scene.exposure_frames)
    for scene in SCENES)


def _declaration(scene_id):
    for declaration in SCENES:
        if declaration.scene_id == scene_id:
            return declaration
    raise ValueError('scene_id must be platform, desk or coast')


class _Paint:
    def __init__(self, shape):
        self.shape = shape
        self.p = np.zeros((*shape, 3), np.float32)
        self.a = np.zeros(shape, np.float32)
        self.thin = np.zeros(shape, bool)
        self.ink = (35, 39, 43)
        self.width = max(1, round(min(shape)/190))

    def xy(self, point):
        return round(point[0]*(self.shape[1]-1)), round(point[1]*(self.shape[0]-1))

    def apply(self, mask, color, opacity=1.):
        a = mask.astype(np.float32)*(float(opacity)/255.)
        self.p = a[..., None]*np.asarray(color, np.float32)+(1-a[..., None])*self.p
        self.a = a+(1-a)*self.a

    def polygon(self, points, color, *, opacity=1., outline=True):
        points = np.array([self.xy(p) for p in points], np.int32)
        mask = np.zeros(self.shape, np.uint8)
        cv2.fillPoly(mask, [points], 255, cv2.LINE_AA)
        self.apply(mask, color, opacity)
        if outline:
            mask[:] = 0
            cv2.polylines(mask, [points], True, 255, self.width, cv2.LINE_AA)
            self.apply(mask, self.ink)

    def line(self, points, color=None, *, width=None, thin=False):
        mask = np.zeros(self.shape, np.uint8)
        points = np.array([self.xy(p) for p in points], np.int32)
        cv2.polylines(mask, [points], False, 255, 1 if thin else self.width if width is None else width,
            cv2.LINE_8 if thin else cv2.LINE_AA)
        self.apply(mask, self.ink if color is None else color)
        if thin:
            self.thin |= mask > 0

    def ellipse(self, center, axes, color, *, opacity=1., outline=True, angle=0.):
        mask = np.zeros(self.shape, np.uint8)
        axes = tuple(max(1, round(v*(n-1))) for v, n in zip(axes, self.shape[::-1]))
        cv2.ellipse(mask, self.xy(center), axes, angle, 0, 360, 255, -1, cv2.LINE_AA)
        self.apply(mask, color, opacity)
        if outline:
            mask[:] = 0
            cv2.ellipse(mask, self.xy(center), axes, angle, 0, 360, 255, self.width, cv2.LINE_AA)
            self.apply(mask, self.ink)

    def finish(self):
        return _readonly(self.p), _readonly(self.a), _readonly(self.thin)


def _platform_art(identity, shape):
    p = _Paint(shape)
    coat, shade, skin = (60, 176, 222), (53, 132, 168), (163, 198, 229)
    # Translucent umbrella precedes opaque ribs and the commuter.
    p.polygon([(.08,.26),(.14,.17),(.28,.09),(.49,.065),(.70,.12),(.86,.25),
        (.73,.22),(.61,.28),(.46,.24),(.32,.28),(.19,.23)], (201, 179, 66), opacity=.72)
    for point in ((.08,.26),(.32,.28),(.61,.28),(.86,.25)):
        p.line([(.49,.065), point], (86, 111, 56), width=1)
    p.line([(.49,.035),(.49,.57),(.52,.59),(.55,.57)], width=max(1, p.width))
    p.line([(.86,.25),(.98,.25)], thin=True)
    p.polygon([(.38,.48),(.60,.48),(.65,.75),(.58,.81),(.37,.80),(.33,.72)], coat)
    p.polygon([(.36,.54),(.40,.57),(.41,.76),(.38,.80),(.33,.72)], shade, outline=False)
    if identity == 'a':
        legs = [[(.39,.78),(.47,.80),(.44,.94),(.35,.96),(.35,.93)],
                [(.51,.80),(.58,.78),(.65,.92),(.61,.95),(.54,.91)]]
        hand = [(.59,.54),(.66,.58),(.58,.62),(.51,.59)]
    else:
        legs = [[(.38,.78),(.46,.79),(.51,.93),(.47,.96),(.42,.92)],
                [(.51,.80),(.58,.78),(.56,.93),(.48,.95),(.49,.92)]]
        hand = [(.60,.52),(.68,.55),(.57,.58),(.51,.56)]
    for leg in legs:
        p.polygon(leg, (83, 75, 65))
        p.line([leg[-2], leg[-3]], (35, 38, 41), width=max(2, 3*p.width))
    p.polygon([(.58,.50),(.62,.49),*hand[:2],hand[-2],(.56,.57)], coat)
    p.polygon(hand, skin)
    p.polygon([(.37,.53),(.32,.55),(.27,.66),(.32,.68),(.39,.59)], coat)
    p.ellipse((.30,.685),(.025,.028),skin)
    p.polygon([(.24,.69),(.34,.69),(.37,.81),(.22,.81)], (82, 76, 178))
    p.line([(.26,.70),(.265,.65),(.31,.65),(.33,.70)], (67, 62, 128), width=1)
    p.polygon([(.43,.43),(.54,.43),(.55,.51),(.49,.55),(.42,.49)],skin)
    p.ellipse((.48,.385),(.098,.088),skin)
    p.polygon([(.38,.38),(.38,.32),(.42,.29),(.50,.28),(.57,.31),(.59,.36),
        (.57,.40),(.53,.34),(.48,.36),(.44,.33),(.40,.39)], (52, 61, 73))
    p.line([(.51,.38),(.54,.38)], width=1)
    p.line([(.55,.39),(.56,.415),(.54,.418)], width=1)
    p.line([(.50,.45),(.54,.445 if identity=='a' else .454)], width=1)
    p.line([(.43,.52),(.49,.58),(.56,.52)], (213, 210, 190), width=max(2, 2*p.width))
    p.line([(.47,.60),(.46,.76)], shade, width=1)
    for yy in (.62,.67,.72):
        p.ellipse((.50,yy),(.006,.005),(54,83,97),outline=False)
    return p.finish()


def _desk_art(identity, shape):
    p = _Paint(shape)
    p.polygon([(.32,.82),(.68,.82),(.77,.91),(.72,.96),(.27,.96),(.22,.91)], (149, 177, 185))
    p.ellipse((.50,.90),(.24,.045),(187,206,210),outline=False)
    p.polygon([(.46,.54),(.55,.54),(.59,.85),(.41,.85)], (136,168,184))
    p.polygon([(.50,.57),(.55,.55),(.59,.85),(.52,.85)], (93,127,145),outline=False)
    center = (.49,.37) if identity=='a' else (.51,.34)
    p.ellipse(center,(.30,.30),(221,224,202),opacity=.16)
    offset = 0 if identity=='a' else math.pi/5
    for k in range(3):
        theta = offset+2*math.pi*k/3
        points = []
        for radius, turn in ((.035,-.15),(.19,-.50),(.265,-.18),(.24,.26),(.11,.43)):
            points.append((center[0]+radius*math.cos(theta+turn),center[1]+radius*math.sin(theta+turn)))
        p.polygon(points,(166,137,79))
    for radius in (.11,.20,.285):
        mask = np.zeros(shape,np.uint8)
        axes=(max(1,round(radius*(shape[1]-1))),max(1,round(radius*(shape[0]-1))))
        cv2.ellipse(mask,p.xy(center),axes,0,0,360,255,1,cv2.LINE_AA)
        p.apply(mask,(100,123,132))
    for angle in np.linspace(0,math.pi,8,endpoint=False):
        dx,dy=.285*math.cos(angle),.285*math.sin(angle)
        p.line([(center[0]-dx,center[1]-dy),(center[0]+dx,center[1]+dy)],(100,123,132),width=1)
    p.ellipse(center,(.052,.054),(183,208,215))
    p.ellipse(center,(.027,.029),(103,137,153),outline=False)
    p.polygon([(.42,.90),(.59,.90),(.60,.93),(.41,.93)],(79,99,108))
    for x in (.445,.48,.515,.55):
        p.ellipse((x,.913),(.01,.012),(215,226,225),outline=False)
    p.line([(.71,.91),(.81,.90),(.88,.96),(.97,.96)],(55,65,69),thin=True)
    return p.finish()


def _coast_art(identity, shape):
    p = _Paint(shape)
    p.width = max(1, round(min(shape)/180))
    pole = .68 if identity=='a' else .72
    p.line([(pole,.06),(pole,.82)], (75,80,81), width=2)
    tip = .95 if identity=='a' else .90
    p.polygon([(pole,.08),(tip,.13),(tip-.06,.29),(pole,.24)],(82,105,218),opacity=.62)
    p.polygon([(pole+.025,.13),(tip-.07,.16),(pole+.025,.20)],(224,220,195),opacity=.65,outline=False)
    p.line([(tip,.13),(.985,.13)],thin=True)
    p.polygon([(.35,.45),(.52,.44),(.57,.70),(.50,.76),(.33,.74),(.30,.60)],(155,161,160))
    p.polygon([(.48,.47),(.54,.48),(pole,.55),(pole,.61),(.51,.58)],(137,145,146))
    p.ellipse((pole,.57),(.035,.027),(151,184,213))
    p.polygon([(.35,.71),(.43,.72),(.40,.93),(.30,.96),(.30,.93)],(78,83,86))
    if identity=='a':
        p.polygon([(.46,.72),(.52,.71),(.60,.91),(.54,.94),(.48,.88)],(78,83,86))
    else:
        p.polygon([(.46,.72),(.52,.71),(.48,.92),(.41,.94),(.42,.88)],(78,83,86))
    p.polygon([(.34,.49),(.27,.54),(.25,.69),(.31,.72),(.37,.57)],(154,163,162))
    p.ellipse((.44,.36),(.105,.095),(159,193,215))
    p.polygon([(.33,.36),(.34,.29),(.40,.255),(.50,.27),(.55,.33),(.51,.37),
        (.48,.32),(.43,.35),(.39,.32),(.35,.39)],(54,66,74))
    p.line([(.47,.37),(.50,.37)],width=1)
    p.line([(.47,.42),(.50,.42)],width=1)
    return p.finish()


def _background(scene_id, shape, seed):
    h,w=shape
    image=np.zeros((h,w,3),np.uint8)
    def xy(point): return round(point[0]*(w-1)),round(point[1]*(h-1))
    def rect(a,b,c): cv2.rectangle(image,xy(a),xy(b),c,-1,cv2.LINE_AA)
    def line(a,b,c,width=1): cv2.line(image,xy(a),xy(b),c,width,cv2.LINE_AA)
    def poly(points,c): cv2.fillPoly(image,[np.array([xy(p) for p in points],np.int32)],c,cv2.LINE_AA)
    if scene_id=='platform':
        image[:]=(214,221,215)
        rect((0,.03),(1,.38),(185,195,196))
        for k in range(15):
            x=k/14
            rect((x,.04),(x+.044,.38),(133+k%3*9,145,158))
            for yy in (.09,.18,.27): rect((x+.007,yy),(x+.033,yy+.055),(184,204,218))
        rect((0,.32),(1,.63),(68,75,193))
        rect((0,.35),(1,.39),(218,222,224))
        for k in range(10):
            x=k*.115-.03
            rect((x,.41),(x+.082,.55),(129,164,175))
            line((x+.045,.41),(x+.045,.55),(72,93,104),max(1,round(h/400)))
        rect((0,.58),(1,.62),(188,194,200))
        poly([(0,.64),(1,.64),(1,1),(0,1)],(164,164,162))
        for yy in (.68,.72,.87): line((0,yy),(1,yy),(97,110,113),max(1,round(h/420)))
        for k in range(15): line((k/14,.72),(.5+(k/14-.5)*1.5,1),(129,132,133))
        rect((0,.76),(1,.79),(85,193,223))
        for k in range(90): line((k/89,.765),(k/89,.785),(115,159,161))
        line((0,.12),(1,.19),(70,76,78),1)
        line((0,.145),(1,.205),(99,110,114),1)
    elif scene_id=='desk':
        image[:]=(196,215,204)
        rect((.035,.035),(.47,.61),(221,217,189))
        rect((.06,.065),(.445,.57),(218,199,146))
        poly([(.06,.43),(.13,.31),(.21,.37),(.32,.20),(.445,.34),(.445,.57),(.06,.57)],(146,165,122))
        for x in (.07,.255,.44): line((x,.06),(x,.59),(240,238,224),max(2,round(w*.008)))
        line((.05,.31),(.45,.31),(237,236,222),max(2,round(h*.01)))
        rect((.54,.11),(.94,.15),(150,158,147))
        rect((.54,.48),(.96,.51),(125,141,139))
        for k in range(11):
            x=.56+k*.034
            color=((91,132,183),(161,139,106),(113,169,130),(171,168,142))[k%4]
            rect((x,.19+(k%3)*.018),(x+.027,.475),color)
            line((x+.005,.40),(x+.022,.40),(215,217,204))
        poly([(0,.70),(1,.60),(1,1),(0,1)],(173,184,198))
        for k in range(13): line((0,.75+k*.02),(1,.66+k*.028),(146,161,181))
        poly([(.66,.57),(.89,.56),(.91,.73),(.69,.76)],(59,66,71))
        poly([(.685,.60),(.867,.59),(.883,.706),(.707,.73)],(186,176,150))
        poly([(.69,.76),(.91,.73),(.98,.80),(.75,.85)],(114,125,131))
        rect((.07,.80),(.24,.82),(226,230,222))
        poly([(.10,.82),(.24,.82),(.28,.86),(.12,.88)],(235,237,230))
        for yy in (.825,.84,.855): line((.13,yy),(.23,yy),(156,171,181))
    else:
        for y in range(h):
            c=np.array([225,211,178]) if y<h*.37 else np.array([168,164,97])
            image[y]=np.clip(c+6*math.sin(y/h*5),0,255)
        poly([(0,.33),(.14,.22),(.29,.31),(.40,.27),(.58,.37),(0,.39)],(132,164,160))
        for k in range(9):
            x=.04+k*.039
            rect((x,.29-(k%3)*.015),(x+.028,.355),(212,220,208))
            poly([(x-.004,.29-(k%3)*.015),(x+.014,.27-(k%3)*.015),(x+.032,.29-(k%3)*.015)],(119,136,170))
        rng=np.random.default_rng(seed)
        for _ in range(380):
            x=float(rng.uniform(0,1)); y=float(rng.uniform(.40,.77))
            line((x,y),(min(1,x+float(rng.uniform(.004,.04))),y),(191,188,134))
        poly([(0,.78),(1,.72),(1,1),(0,1)],(189,195,183))
        for k in range(20): line((k/19,.765),(.5+(k/19-.5)*1.4,1),(136,153,153))
        for yy in (.82,.90,.98): line((0,yy),(1,yy-.055),(140,153,149))
        poly([(.70,.39),(.84,.39),(.81,.405),(.74,.405)],(77,103,125))
        line((.78,.31),(.78,.40),(87,113,125),1)
        poly([(.778,.315),(.735,.382),(.778,.382)],(234,236,214))
    return _readonly(image)


@dataclass(frozen=True)
class MultiSceneCase(HDDrawingCase):
    scene_id: str = 'platform'
    grain_variant: str = 'neutral_correlated'

    def __post_init__(self):
        super().__post_init__()
        declaration=_declaration(self.scene_id)
        if self.grain_variant not in GRAIN_VARIANTS:
            raise ValueError('unknown declared grain variant')
        object.__setattr__(self,'context_provenance',CONTEXT)
        object.__setattr__(self,'exposure_rule',f'a/b alternate every {declaration.exposure_frames} source frames; right-continuous source exposure')
        object.__setattr__(self,'grain_model',self.grain_variant+'; additive BGR after compositing, then clipping; fixed source seeds')

    @property
    def name(self):
        return self.scene_id+('-grain' if self.noise_sigma else '-clean')

    @property
    def scene_role(self):
        return _declaration(self.scene_id).role

    def spec(self):
        declaration=_declaration(self.scene_id)
        return dict(scene_id=self.scene_id,role=declaration.role,title=declaration.title,
            fixture_kwargs=dict(scene_id=self.scene_id,noise_sigma=float(self.noise_sigma),
                screen_shape=list(self.screen_shape),local_shape=list(self.local_shape),grain_variant=self.grain_variant),
            source_fps=24.,duration=2.,source_count=49,source_holdout_rule='source_id % 4 == 1; independent of scene holdout',
            exposure_frames=declaration.exposure_frames,seed=declaration.seed,
            grain_variant=self.grain_variant,grain_spatial_sigma=.55,
            grain_temporal_shared_fraction=0. if self.grain_variant=='independent_bgr' else .70,
            grain_phase_step=None if self.grain_variant=='independent_bgr' else .11,
            colored_mixing=([[1.,.30,.10],[.15,.85,.35],[.30,.10,.95]] if self.grain_variant=='colored_correlated' else None),
            grain_units='base fields standardized per channel; mixtures nominally unit-scale before noise_sigma and clipping',
            native_artwork='independently rasterized at requested canonical resolution; no source image scaling',
            supplied_context=CONTEXT,development_scenes=list(DEVELOPMENT_SCENES),holdout_scenes=list(HOLDOUT_SCENES))

    def drawing_id_at_source(self,source_id):
        return self.drawing_ids[(self._source_id(source_id)//_declaration(self.scene_id).exposure_frames)%2]

    def source_local_to_screen(self,source_id):
        source_id=self._source_id(source_id)
        h,w=self.screen_shape
        if self.scene_id=='platform':
            x,y=round(-.36*self.local_shape[1])+source_id*max(1,round(w*25/1920)),round(h*.30)
        elif self.scene_id=='desk':
            x,y=round(w*.19)+source_id*max(1,round(w*8/1920)),round(h*.36)-source_id*max(1,round(h*5/1080))
        else:
            x,y=round(w*.14)+source_id*max(1,round(w*24/1920)),round(h*.63)-round(source_id*max(1,round(h*2/1080))/4)
        matrix=np.eye(3)
        matrix[:2,2]=[x,y]
        return matrix

    @cached_property
    def truth(self):
        return MultiSceneTruth(self)

    def source_observation(self,source_id):
        source_id=self._source_id(source_id)
        time=source_id/self.source_fps
        context=self.truth.layers_at(time)
        image=self.truth.render_context(context)
        if self.noise_sigma:
            image=np.clip(image+self.noise_sigma*self.truth.grain_at_source(source_id),0,255)
        return InverseObservation(source_id,self.drawing_id_at_source(source_id),time,image,
            context.background,self.source_local_to_screen(source_id),context.occluder_alpha==0)


class MultiSceneTruth:
    """Lazy controlled clean artwork and original grain; never a fitter input."""
    def __init__(self,case):
        self._case=case
        self.local_shape,self.screen_shape=case.local_shape,case.screen_shape
        self.source_fps,self.end_time=case.source_fps,case.duration
        painter={'platform':_platform_art,'desk':_desk_art,'coast':_coast_art}[case.scene_id]
        art={identity:painter(identity,self.local_shape) for identity in case.drawing_ids}
        self.premultiplied={identity:v[0] for identity,v in art.items()}
        self.alpha={identity:v[1] for identity,v in art.items()}
        self.thin_appendage={identity:v[2] for identity,v in art.items()}

    def _sample(self,time):
        time=float(time)
        if not math.isfinite(time) or not 0<=time<=self.end_time:
            raise ValueError('query time must be in the observed 0..2 seconds')
        return time*self.source_fps

    def drawing_id_at(self,time):
        return self._case.drawing_id_at_source(min(48,int(math.floor(self._sample(time)+1e-9))))

    def local_to_screen(self,time):
        sample=self._sample(time)
        low=int(math.floor(sample)); high=min(48,low+1); fraction=sample-low
        a,b=self._case.source_local_to_screen(low),self._case.source_local_to_screen(high)
        matrix=np.eye(3)
        matrix[:2,2]=np.rint((1-fraction)*a[:2,2]+fraction*b[:2,2])
        return matrix

    @cached_property
    def _painting(self):
        h,w=self.screen_shape
        sx,sy=_declaration(self._case.scene_id).background_step
        return _background(self._case.scene_id,(h+48*sy+2,w+48*sx+2),_declaration(self._case.scene_id).seed+7)

    def background_at(self,time):
        sample=self._sample(time)
        sx,sy=_declaration(self._case.scene_id).background_step
        x,y=round(sample*sx),round(sample*sy)
        h,w=self.screen_shape
        return self._painting[y:y+h,x:x+w].astype(np.float32)

    @cached_property
    def _occluder(self):
        h,w=self.screen_shape
        color=np.zeros((h,w,3),np.uint8); alpha=np.zeros((h,w),np.uint8)
        def rectangle(x0,y0,x1,y1,bgr):
            a=(round(x0*(w-1)),round(y0*(h-1))); b=(round(x1*(w-1)),round(y1*(h-1)))
            cv2.rectangle(color,a,b,bgr,-1,cv2.LINE_8); cv2.rectangle(alpha,a,b,255,-1,cv2.LINE_8)
        if self._case.scene_id=='platform':
            rectangle(.60,.16,.635,1,(116,125,132))
            rectangle(.605,.16,.612,1,(188,194,190))
            rectangle(.575,.15,.66,.23,(63,94,77))
            rectangle(.587,.17,.649,.179,(210,218,200))
        elif self._case.scene_id=='desk':
            rectangle(.47,.43,.492,1,(118,132,138))
            rectangle(.465,.405,.498,.435,(184,197,191))
            rectangle(0,.94,1,1,(101,126,146))
        else:
            rectangle(.52,.52,.55,1,(101,128,139))
            rectangle(.524,.52,.530,1,(157,174,172))
            rectangle(.508,.51,.562,.55,(133,156,161))
        a=alpha.astype(np.float32)/255
        return _readonly(color.astype(np.float32)*a[...,None]),_readonly(a)

    @cached_property
    def never_observed_foreground(self):
        result={}
        h,w=self.local_shape; sh,sw=self.screen_shape
        visible=self._occluder[1]==0
        for identity in self._case.drawing_ids:
            seen=np.zeros((h,w),bool)
            for source_id in self._case.source_ids:
                if self._case.drawing_id_at_source(source_id)!=identity: continue
                x,y=self._case.source_local_to_screen(source_id)[:2,2].astype(int)
                x0,y0,x1,y1=max(0,x),max(0,y),min(sw,x+w),min(sh,y+h)
                if x1>x0 and y1>y0:
                    seen[y0-y:y1-y,x0-x:x1-x]|=visible[y0:y1,x0:x1]
            result[identity]=_readonly((self.alpha[identity]>0)&~seen)
        return result

    def layers_at(self,time):
        matrix=self.local_to_screen(time); identity=self.drawing_id_at(time)
        p,a=self._occluder
        return OracleLayers(self.background_at(time),_paste(self.premultiplied[identity],matrix,self.screen_shape),
            _paste(self.alpha[identity],matrix,self.screen_shape),p,a,matrix,identity)

    @staticmethod
    def render_context(context):
        image=context.target_premultiplied+(1-context.target_alpha[...,None])*context.background
        return context.occluder_premultiplied+(1-context.occluder_alpha[...,None])*image

    def render(self,time):
        return self.render_context(self.layers_at(time))

    def _field(self,seed,channels):
        field=np.random.default_rng(seed).standard_normal((*self.screen_shape,channels),dtype=np.float32)
        if channels==1: field=field[...,0]
        field=cv2.GaussianBlur(field,(0,0),.55)
        if channels==1: field=field[...,None]
        field/=np.maximum(field.std(axis=(0,1),keepdims=True),1e-6)
        return field

    @cached_property
    def _grain_basis(self):
        declaration=_declaration(self._case.scene_id)
        channels=1 if self._case.grain_variant=='neutral_correlated' else 3
        return (_readonly(self._field(declaration.seed+101,channels)),
                _readonly(self._field(declaration.seed+202,channels)))

    def grain_at_source(self,source_id):
        source_id=self._case._source_id(source_id)
        declaration=_declaration(self._case.scene_id)
        variant=self._case.grain_variant
        channels=1 if variant=='neutral_correlated' else 3
        independent=self._field(declaration.seed+10000+source_id,channels)
        if variant=='independent_bgr': return independent
        first,second=self._grain_basis
        correlated=math.cos(.11*source_id)*first+math.sin(.11*source_id)*second
        values=math.sqrt(.70)*correlated+math.sqrt(.30)*independent
        if variant=='neutral_correlated': return np.repeat(values,3,axis=-1)
        mixing=np.array([[1.,.30,.10],[.15,.85,.35],[.30,.10,.95]])
        mixing/=np.linalg.norm(mixing,axis=1)[:,None]
        return (values@mixing.T).astype(np.float32)


def make_multiscene_case(scene_id, *, noise_sigma=1.7, screen_shape=(1080,1920), local_shape=None, grain_variant=None):
    """Construct metadata without rendering or fitting; scene roles are fixed."""
    declaration=_declaration(scene_id)
    screen_shape=_shape(screen_shape)
    if local_shape is None:
        local_shape=tuple(max(32,round(value*screen_shape[0]/1080)) for value in declaration.native_local_shape)
    return MultiSceneCase(noise_sigma=float(noise_sigma),screen_shape=screen_shape,local_shape=_shape(local_shape),
        scene_id=scene_id,grain_variant=declaration.grain_variant if grain_variant is None else grain_variant)
