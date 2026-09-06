"""Six distinct controlled scenes for standing clean/noisy regressions.

Only source observations belong in fitting. Supplied placement, background and
visibility are deliberate controls; this pack is not automatic anime recovery.
The four established scene factories are delegated without changing any bytes.
"""
from dataclasses import dataclass
from functools import cached_property
import math

import cv2
import numpy as np

from eval.hd_drawing_fixture import HDDrawingCase, _readonly, _shape
from eval.hd_entry_fixture import make_hd_entry_case
from eval.multiscene_fixture import (
    MultiSceneCase, MultiSceneTruth, SCENE_SPECS as V15_SCENE_SPECS,
    _Paint, make_multiscene_case,
)


SCENE_IDS = ('entry', 'platform', 'desk', 'coast', 'forest-scout', 'courtyard-lift')
CONTEXT = ('supplied clean background, finite target canvas, drawing IDs, integer placement '
           'and binary front occlusion; independently authored controlled scene')
NEW_SCENE_SPECS = (
    dict(scene_id='forest-scout', role='holdout', seed=160917,
         description='Cloaked scout and translucent lantern moving left through dense foliage',
         native_local_shape=[620, 480], exposure_frames=7,
         default_grain='neutral_correlated', background_step=[-2, 0]),
    dict(scene_id='courtyard-lift', role='holdout', seed=161029,
         description='Hanging sign, translucent cloth and tassels rising across masonry courses',
         native_local_shape=[430, 360], exposure_frames=5,
         default_grain='colored_correlated', background_step=[0, 2]),
)
SCENE_SPECS = (
    dict(scene_id='entry', role='regression', historical_role='development', seed=None,
         default_grain='original_hd_shared_bgr', description='Original HD offscreen-entry drawing',
         native_local_shape=[680, 520], exposure_frames=6,
         producer='eval/hd_entry_fixture.py', historical_scene=True),
    *(dict(row, role='regression', historical_role=row['role'],
           producer='eval/multiscene_fixture.py', historical_scene=True)
      for row in V15_SCENE_SPECS),
    *(dict(row, role='regression', historical_role=row['role'],
           producer='eval/regression_fixture.py', historical_scene=False)
      for row in NEW_SCENE_SPECS),
)


def _new_declaration(scene_id):
    for row in NEW_SCENE_SPECS:
        if row['scene_id'] == scene_id:
            return row
    raise ValueError('new scene must be forest-scout or courtyard-lift')


def _forest_art(identity, shape):
    p = _Paint(shape)
    cloak, shade, skin = (151, 92, 75), (98, 62, 60), (163, 191, 214)
    hem = .81 if identity == 'a' else .85
    p.polygon([(.21,.40),(.46,.34),(.61,.43),(.65,.72),(.73,hem),
               (.52,.86),(.33,.83),(.15,.87),(.20,.61)], cloak)
    p.polygon([(.23,.44),(.32,.55),(.28,.79),(.15,.87),(.20,.61)], shade, outline=False)
    p.polygon([(.52,.42),(.60,.46),(.65,.72),(.73,hem),(.58,.81)], (121,72,65), outline=False)
    if identity == 'a':
        boots = [[(.25,.82),(.36,.82),(.34,.94),(.18,.95),(.17,.92)],
                 [(.48,.82),(.58,.82),(.64,.94),(.54,.96),(.49,.91)]]
        hand = (.71,.45)
    else:
        boots = [[(.27,.83),(.37,.83),(.46,.93),(.36,.96),(.29,.91)],
                 [(.48,.83),(.58,.83),(.53,.95),(.40,.95),(.42,.92)]]
        hand = (.74,.43)
    for points in boots:
        p.polygon(points, (48, 53, 62))
    p.polygon([(.54,.43),(.61,.41),(hand[0],hand[1]-.03),
               (hand[0]+.02,hand[1]+.045),(.59,.51)], cloak)
    p.ellipse(hand, (.035,.027), skin)
    p.polygon([(.22,.45),(.17,.50),(.14,.65),(.20,.67),(.28,.52)], cloak)
    p.ellipse((.17,.67),(.028,.03),skin)
    p.polygon([(.27,.30),(.43,.28),(.49,.41),(.42,.47),(.29,.42)], (77,65,69))
    p.ellipse((.36,.255),(.12,.115),skin)
    p.polygon([(.23,.30),(.22,.20),(.29,.105),(.40,.09),(.51,.22),(.49,.35),
               (.44,.29),(.40,.18),(.32,.17),(.27,.26)],cloak)
    p.polygon([(.23,.30),(.22,.20),(.29,.105),(.30,.22),(.27,.26)],shade,outline=False)
    p.line([(.275,.265),(.315,.26)],width=1)
    p.line([(.28,.28),(.25,.305),(.28,.315)],width=1)
    p.line([(.285,.35),(.325,.355 if identity=='a' else .347)],width=1)
    p.line([(.30,.44),(.42,.47),(.51,.41)],(184,159,116),width=max(1,2*p.width))
    p.line([(.33,.49),(.30,.74)],(78,63,65),width=1)
    p.line([(.47,.50),(.56,.76)],(86,62,62),width=1)
    p.polygon([(.22,.61),(.55,.58),(.56,.625),(.21,.66)],(55,69,78))
    p.polygon([(.33,.60),(.40,.59),(.405,.635),(.335,.645)],(102,166,191))
    p.polygon([(.23,.65),(.33,.65),(.35,.75),(.25,.79),(.20,.73)],(90,113,122))
    lx, ly = hand[0], hand[1]+.045
    p.line([(lx-.01,ly+.02),(lx+.025,ly-.005),(lx+.10,ly+.01),(lx+.12,ly+.065)],width=1)
    p.polygon([(lx-.015,ly+.07),(lx+.16,ly+.07),(lx+.145,ly+.23),(lx,ly+.23)],
              (149,205,229),opacity=.38)
    p.polygon([(lx-.04,ly+.075),(lx+.185,ly+.075),(lx+.14,ly+.045),(lx+.005,ly+.045)],(70,92,108))
    p.polygon([(lx-.02,ly+.225),(lx+.16,ly+.225),(lx+.18,ly+.25),(lx-.035,ly+.25)],(66,81,93))
    p.line([(lx+.072,ly+.195),(lx+.072,ly+.12)],(73,113,169),thin=True)
    p.ellipse((lx+.072,ly+.15),(.016,.035),(92,177,239),outline=False)
    # A one-pixel exterior wire cannot be conflated with the glass coverage.
    p.line([(lx+.16,ly+.08),(.985,ly+.08)],(46,58,69),thin=True)
    return p.finish()


def _courtyard_art(identity, shape):
    p = _Paint(shape)
    p.ink = (39, 48, 55)
    p.line([(.20,.29),(.27,.08),(.72,.08),(.79,.29)],(86,109,129),width=1)
    p.line([(.495,.075),(.495,.015)],(63,78,96),thin=True)
    if identity == 'a':
        cloth=[(.22,.43),(.77,.43),(.83,.62),(.76,.85),(.61,.81),(.48,.89),(.35,.81),(.20,.84),(.16,.62)]
        tails=[(.20,.84),(.35,.81),(.48,.89),(.61,.81),(.76,.85)]
    else:
        cloth=[(.22,.43),(.77,.43),(.78,.60),(.88,.82),(.69,.87),(.53,.83),(.37,.89),(.23,.80),(.20,.62)]
        tails=[(.23,.80),(.37,.89),(.53,.83),(.69,.87),(.88,.82)]
    p.polygon(cloth,(199,136,82),opacity=.56)
    p.polygon([(.37,.46),(.61,.46),(.64,.75),(.49,.78),(.35,.73)],
              (184,193,224),opacity=.26,outline=False)
    p.line([cloth[0],(.25,.62),tails[0]],(131,97,69),width=1)
    p.line([(.75,.45),(.73,.61),tails[-1]],(143,104,71),width=1)
    for index,(x,y) in enumerate(tails):
        end=min(.98,y+.09)
        p.line([(x,y),(x-.018 if identity=='a' else x+.018,end)],
               (71+index*8,87+index*6,133+index*8),thin=True)
    p.polygon([(.12,.24),(.87,.24),(.91,.28),(.88,.47),(.10,.47),(.085,.28)],(89,146,133))
    p.polygon([(.14,.275),(.84,.275),(.835,.43),(.14,.43)],(196,212,202))
    p.line([(.16,.45),(.85,.45)],(49,98,96),width=1)
    # Painted emblem and segmented lettering are source artwork, not UI labels.
    p.polygon([(.19,.365),(.265,.295),(.34,.365)],(72,105,132))
    p.polygon([(.205,.36),(.32,.36),(.32,.405),(.205,.405)],(102,145,176))
    p.polygon([(.247,.372),(.275,.372),(.275,.405),(.247,.405)],(55,91,105),outline=False)
    for x in (.40,.51,.62,.73):
        p.line([(x,.31),(x,.395),(x+.057,.395)],(61,88,101),width=max(1,p.width))
        p.line([(x,.35),(x+.05,.35)],(61,88,101),width=1)
    for point in ((.16,.255),(.82,.255),(.14,.45),(.84,.45)):
        p.ellipse(point,(.008,.009),(60,80,90),outline=False)
    return p.finish()


def _new_background(scene_id, shape, seed):
    h,w=shape
    image=np.zeros((h,w,3),np.uint8)
    def xy(point): return round(point[0]*(w-1)),round(point[1]*(h-1))
    def line(a,b,color,width=1): cv2.line(image,xy(a),xy(b),color,width,cv2.LINE_AA)
    def poly(points,color): cv2.fillPoly(image,[np.array([xy(p) for p in points],np.int32)],color,cv2.LINE_AA)
    rng=np.random.default_rng(seed)
    if scene_id=='forest-scout':
        image[:]=(112,143,129)
        poly([(0,.72),(.2,.63),(.37,.69),(.57,.60),(.76,.67),(1,.58),(1,1),(0,1)],(64,104,101))
        poly([(.36,.65),(.53,.63),(.84,1),(.25,1)],(133,152,165))
        for _ in range(25):
            x=float(rng.uniform(-.04,1.04)); width=float(rng.uniform(.007,.028))
            color=(int(rng.integers(43,75)),int(rng.integers(62,89)),int(rng.integers(65,94)))
            poly([(x,0),(x+width,0),(x+width*.65,.76),(x-width*.6,.83)],color)
            line((x+.5*width,.03),(x+.2*width,.78),(104,123,118),max(1,round(w/1300)))
            for y,side in ((.18,-1),(.36,1),(.52,-1)):
                line((x,y+.08),(x+side*.075,y-.035),color,max(1,round(w/450)))
        for _ in range(520):
            x=float(rng.uniform(0,1)); y=float(rng.uniform(0,.77))
            color=((61,107,79),(78,129,91),(105,148,106),(66,93,80),(126,163,119))[int(rng.integers(5))]
            axes=(max(1,round(float(rng.uniform(.004,.022))*w)),max(1,round(float(rng.uniform(.003,.013))*h)))
            cv2.ellipse(image,xy((x,y)),axes,float(rng.uniform(-65,65)),0,360,color,-1,cv2.LINE_AA)
        for _ in range(100):
            x=float(rng.uniform(0,1)); y=float(rng.uniform(.76,1))
            line((x,y),(x-.007,y-.045),(56,90,78),1)
            line((x,y),(x+.012,y-.035),(90,132,90),1)
    else:
        image[:]=(190,198,205)
        # Offset joints and narrow mortar courses create strong horizontal structure.
        for row in range(14):
            y0,y1=row/14,(row+1)/14
            for col in range(-1,11):
                x=(col+.5*(row%2))/10
                c=np.array((171,184,196))+int(rng.integers(-14,15))
                cv2.rectangle(image,xy((x+.002,y0+.003)),xy((x+.098,y1-.003)),tuple(map(int,c)),-1)
                line((x+.005,y0+.008),(x+.094,y0+.008),(212,217,218),1)
                if (row+col)%4==0:
                    line((x+.018,y0+.03),(x+.063,y0+.024),(155,174,186),1)
        poly([(.065,.09),(.26,.09),(.28,.14),(.28,.45),(.055,.45),(.055,.14)],(128,145,157))
        poly([(.085,.12),(.24,.12),(.253,.16),(.253,.425),(.08,.425),(.08,.16)],(77,101,116))
        for x in (.10,.15,.20,.24): line((x,.14),(x,.42),(160,175,176),max(1,round(w/750)))
        for y in (.20,.29,.37): line((.085,y),(.25,y),(133,154,159),max(1,round(h/500)))
        poly([(.79,.53),(.95,.53),(.96,.86),(.78,.86)],(123,145,150))
        poly([(.81,.56),(.93,.56),(.94,.82),(.80,.82)],(73,111,108))
        for y in (.60,.64,.68,.72,.76): line((.81,y),(.935,y),(107,144,136),2)
        for y in (.08,.48,.89):
            line((0,y),(1,y),(125,145,158),max(1,round(h/160)))
            line((0,y-.008),(1,y-.008),(223,226,223),max(1,round(h/420)))
    return _readonly(image)


@dataclass(frozen=True)
class RegressionSceneCase(HDDrawingCase):
    scene_id: str = 'forest-scout'

    def __post_init__(self):
        super().__post_init__()
        declaration=_new_declaration(self.scene_id)
        object.__setattr__(self,'context_provenance',CONTEXT)
        object.__setattr__(self,'exposure_rule',f"a/b alternate every {declaration['exposure_frames']} source frames; right-continuous")
        object.__setattr__(self,'grain_model',declaration['default_grain']+'; additive BGR after alpha-over, clipped once')

    @property
    def name(self): return self.scene_id+('-grain' if self.noise_sigma else '-clean')

    @property
    def scene_role(self): return 'holdout'

    def spec(self):
        return regression_case_spec(self.scene_id,noise_sigma=self.noise_sigma,
            screen_shape=self.screen_shape,local_shape=self.local_shape)

    def drawing_id_at_source(self,source_id):
        source_id=self._source_id(source_id)
        return self.drawing_ids[(source_id//_new_declaration(self.scene_id)['exposure_frames'])%2]

    def source_local_to_screen(self,source_id):
        source_id=self._source_id(source_id); h,w=self.screen_shape
        if self.scene_id=='forest-scout':
            x=round(w*.84)-source_id*max(1,round(w*31/1920))
            y=round(h*.34)+round(source_id/6)*max(1,round(h/1080))
        else:
            x=round(w*.56)+round(source_id/8)*max(1,round(w/1920))
            y=round(h*.86)-source_id*max(1,round(h*20/1080))
        matrix=np.eye(3); matrix[:2,2]=[x,y]
        return matrix

    @cached_property
    def truth(self): return RegressionSceneTruth(self)

    source_observation = MultiSceneCase.source_observation


class RegressionSceneTruth(MultiSceneTruth):
    """Reuse lazy alpha-over/coverage mechanics, never prior scene art arrays."""
    def __init__(self,case):
        self._case=case
        self.local_shape,self.screen_shape=case.local_shape,case.screen_shape
        self.source_fps,self.end_time=case.source_fps,case.duration
        painter=_forest_art if case.scene_id=='forest-scout' else _courtyard_art
        art={identity:painter(identity,self.local_shape) for identity in case.drawing_ids}
        self.premultiplied={identity:row[0] for identity,row in art.items()}
        self.alpha={identity:row[1] for identity,row in art.items()}
        self.thin_appendage={identity:row[2] for identity,row in art.items()}

    @cached_property
    def _painting(self):
        h,w=self.screen_shape; declaration=_new_declaration(self._case.scene_id)
        sx,sy=declaration['background_step']
        return _new_background(self._case.scene_id,(h+48*abs(sy)+2,w+48*abs(sx)+2),declaration['seed']+7)

    def background_at(self,time):
        sample=self._sample(time); declaration=_new_declaration(self._case.scene_id)
        sx,sy=declaration['background_step']
        x=round(sample*sx)+max(0,-48*sx); y=round(sample*sy)+max(0,-48*sy)
        h,w=self.screen_shape
        return self._painting[y:y+h,x:x+w].astype(np.float32)

    @cached_property
    def _occluder(self):
        h,w=self.screen_shape
        color=np.zeros((h,w,3),np.uint8); alpha=np.zeros((h,w),np.uint8)
        def polygon(points,bgr):
            pts=np.array([(round(x*(w-1)),round(y*(h-1))) for x,y in points],np.int32)
            cv2.fillPoly(color,[pts],bgr,cv2.LINE_8)
            cv2.fillPoly(alpha,[pts],255,cv2.LINE_8)
        if self._case.scene_id=='forest-scout':
            polygon([(.478,0),(.518,0),(.513,.70),(.545,1),(.472,1),(.485,.69)],(58,77,81))
            polygon([(.493,.04),(.502,.02),(.501,.83),(.512,1),(.496,1)],(108,126,119))
            polygon([(.497,.31),(.565,.18),(.58,.17),(.515,.36)],(58,77,81))
        else:
            polygon([(0,.505),(1,.505),(1,.523),(0,.523)],(73,92,104))
            polygon([(0,.505),(1,.505),(1,.509),(0,.509)],(149,165,167))
            polygon([(.744,0),(.759,0),(.759,1),(.744,1)],(119,139,151))
        a=alpha.astype(np.float32)/255
        return _readonly(color.astype(np.float32)*a[...,None]),_readonly(a)

    @cached_property
    def _grain_basis(self):
        declaration=_new_declaration(self._case.scene_id)
        channels=1 if declaration['default_grain']=='neutral_correlated' else 3
        return (_readonly(self._field(declaration['seed']+101,channels)),
                _readonly(self._field(declaration['seed']+202,channels)))

    def grain_at_source(self,source_id):
        source_id=self._case._source_id(source_id)
        declaration=_new_declaration(self._case.scene_id)
        neutral=declaration['default_grain']=='neutral_correlated'
        independent=self._field(declaration['seed']+10000+source_id,1 if neutral else 3)
        first,second=self._grain_basis
        correlated=math.cos(.13*source_id)*first+math.sin(.13*source_id)*second
        value=math.sqrt(.65)*correlated+math.sqrt(.35)*independent
        if neutral: return np.repeat(value,3,axis=-1)
        mixing=np.array([[1.,.15,.35],[.30,1.,.10],[.10,.45,1.]])
        mixing/=np.linalg.norm(mixing,axis=1)[:,None]
        return (value@mixing.T).astype(np.float32)


def make_regression_case(scene_id, *, noise_sigma=1.7, screen_shape=(1080,1920), local_shape=None):
    """Return a lazy case; the four established factories are untouched."""
    if scene_id=='entry':
        return make_hd_entry_case(noise_sigma=noise_sigma,screen_shape=screen_shape,local_shape=local_shape)
    if scene_id in ('platform','desk','coast'):
        return make_multiscene_case(scene_id,noise_sigma=noise_sigma,screen_shape=screen_shape,local_shape=local_shape)
    declaration=_new_declaration(scene_id)
    screen_shape=_shape(screen_shape)
    if local_shape is None:
        local_shape=tuple(max(32,round(v*screen_shape[0]/1080)) for v in declaration['native_local_shape'])
    return RegressionSceneCase(noise_sigma=float(noise_sigma),screen_shape=screen_shape,
        local_shape=_shape(local_shape),scene_id=scene_id)


def regression_case_spec(scene_id, *, noise_sigma=1.7, screen_shape=(1080,1920), local_shape=None):
    """Uniform JSON-safe metadata without rendering source or oracle pixels."""
    case=make_regression_case(scene_id,noise_sigma=noise_sigma,screen_shape=screen_shape,local_shape=local_shape)
    declaration=next(row for row in SCENE_SPECS if row['scene_id']==scene_id)
    result=dict(declaration,fixture_kwargs=dict(scene_id=scene_id,noise_sigma=float(case.noise_sigma),
        screen_shape=list(case.screen_shape),local_shape=list(case.local_shape)),
        source_count=49,source_fps=24.,duration=2.,output_count=121,output_fps=60.,
        drawing_ids=['a','b'],query_rounding=case.query_rounding,
        exposure_rule=case.exposure_rule,grain_model=case.grain_model,
        supplied_context=case.context_provenance,
        role_scope='all six scenes are regression cases; historical_role does not claim unseen evaluation',
        training_partition='caller must declare source split; standing full-input runs use all49',
        estimator_input='source observations only; truth API is evaluation-only')
    if scene_id in ('forest-scout','courtyard-lift'):
        result.update(grain_spatial_sigma=.55,grain_temporal_shared_fraction=.65,
            grain_phase_step=.13,grain_after_compositing=True,
            colored_mixing=([[1.,.15,.35],[.30,1.,.10],[.10,.45,1.]] if scene_id=='courtyard-lift' else None),
            colored_mixing_normalization='each row has unit L2 norm',
            native_artwork='independently drawn at requested canonical resolution, never resized')
    return result
