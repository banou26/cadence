# New Scene Source Review

Three independently drawn controlled scenes, not recolored versions of the old
wizard/forest fixture. These files show original source observations only. No
recovery fitter or model-quality evaluator was called for this inspection.

| Scene | Declared role | Material/detail controls | Default grain |
| --- | --- | --- | --- |
| Platform | Development | Commuter, translucent umbrella, AA ribs, one-pixel tether, offscreen entrance and post occlusion | Temporally correlated equal-channel BGR |
| Desk | Holdout | Fan with two drawn blade/head poses, translucent guard, one-pixel wire, AA grille, diagonal/upward motion | Independent temporal and BGR noise |
| Coast | Holdout | Small distant flag carrier, partial-opacity flag, one-pixel tether, pier-post crossing | Temporally correlated nonneutral colored BGR |

Native screen size is 1920x1080. Canonical artwork is independently rasterized
at 650x560, 520x610 and 260x250 respectively; no low-resolution artwork is enlarged.
Each scene has 49 source observations at 24 fps over the closed interval 0..2s.
The video contains all 49 samples, so its last sample is held for the usual final
frame duration. A/b exposures are held for 6, 3 and 8 source frames respectively.
Source and query placements use exact whole-pixel translation; drawing pixels
are never position-interpolated internally or morphed between the two poses.

The fixture module declares platform as development and desk/coast as holdout
before any fitting. Scene holdout is distinct from the inherited 37/12 source
partition. The new suite may explicitly use all49 sources for fitting without
turning a heldout scene into a heldout-source claim.

## Videos

- [Platform original source](platform-source-preview.mp4)
- [Desk original source](desk-source-preview.mp4)
- [Coast original source](coast-source-preview.mp4)

The `*-source-preview.mp4` files are lossy YUV420 playback copies. The adjacent
`*-source-rgb8.mp4` masters decode exactly to the supplied rounded original RGB8
frames. Native PNGs at sources 0, 24 and 48 are provided for every scene; all
three midpoint images were visually inspected. The export replay also verified
every PNG's pixels against its original source observation.

## API and Assumptions

`eval/multiscene_fixture.py` exports JSON-safe `SCENE_SPECS` and
`make_multiscene_case(scene_id, noise_sigma=1.7, screen_shape=(1080,1920),
local_shape=None, grain_variant=None)`. The resulting case provides the existing
HDDrawingCase source/truth interface and a JSON-safe `spec()` with factory kwargs.
Construction is lazy and does not allocate image or artwork rasters.

`truth.grain_at_source()` returns HWC BGR, including the equal-channel variant.
This differs from the old fixture's scalar grain API. The source observation
method adds it after all compositing and clips once to the code range. No noise
truth or alpha mask belongs in a fitter input. Colors, backgrounds, exact finite
canvas, identity, integer geometry and front visibility are supplied controls,
not automatically inferred scene properties.

All base grain fields are standardized per channel after spatial Gaussian
filtering with sigma .55. Correlated variants use .70 shared temporal energy
and a .11-radian/source basis rotation, plus .30 independent innovation. Colored
mixing uses the declared matrix with each row L2-normalized before application.
Independent BGR uses no shared temporal component. Distinct scene seeds are
150701, 150809 and 150913. Actual marginal values may differ slightly from the
nominal scale because of finite-image correlations and output clipping.

The never-observed foreground masks are derived from actual source visibility
and artwork; no old fixture-specific patch is reused.

## Verification

Eight fixture tests pass, including physical P/alpha bounds, nonzero partial
coverage, marked one-pixel detail, native source-anchor equality, redraw timing,
lazy/JSON contracts, deterministic source bytes and distinct nuisance modes.
All six video files were decoded, rate/count checked, and hashed. The three
RGB8 masters are exact; lossy previews retain their original timing. Nine PNGs,
nine producer files/copies and the source-inspection design marker were verified.

Fixture SHA256: `0bd7108be1122eb1c81822ae52a98513bf8564d332c1aeb25034c11304ec071c`

Fixture-test SHA256: `49ba03732f63f3be442b3f702002d4939a554789294e5cf1fca08b09d36537b6`

Completed source-inspection report SHA256: `b349b14c1cfb937ea38d804e2c868aaab52aba9a59d27ddbd1d7066dc55de08c`

```bash
OPENBLAS_NUM_THREADS=1 ./py -m unittest eval.test_multiscene_fixture
```

`export_sources.py` is a separate source-only export reproducer. The producer
and design snapshots precede video generation. The nine PNGs were made during
source-only visual inspection before the video snapshot and were subsequently
reproduced exactly; they are not claimed as pre-snapshot model evaluations.
This README is post-run documentation. No process remains running.
