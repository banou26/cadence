# Prospective Clean Null Component Prior

This proposal is frozen conceptually before any native candidate rendering or
target scoring. It is an opt-in spatial shape prior, not a transparency
certificate or a no-artifacts claim. Existing V21/V22 producers and accepted
results remain untouched. The helper does not integrate into a driver or render.

## Inputs And Fixed Rule

- Process each supplied artwork identity independently, using every original
  observation of that identity in strictly increasing source/time order.
- Require an independent clean declaration and provenance. A noisy or
  unconfirmed input never proposes anything, even if its samples look constant.
- Use supplied canonical geometry, exact integer source translations, clean
  below-layer background, and unoccluded visibility. Ignore covered image values.
  Reject supplied opacity labels; no artwork mask or target data enters fitting.
- Bind and preserve the existing canonical P, alpha and supported arrays.
  Existing supported texels are never proposed or modified. Supported nonzero
  alpha or nonzero P are graph barriers. Supported exact P=alpha=0 may connect.
- At a canonical texel, count distinct visible originals and float32 bit-exact
  I==B observations. A graph node needs at least two visible originals, equality
  in every visible original, and no protected nontransparent state.
- Connect only four-neighbor nodes. An edge needs at least two original frames
  in which both nodes are jointly visible and exactly null. Separate per-node
  view counts do not establish an edge. There is no color tolerance or learned
  scene-dependent threshold.
- Seed nodes whose exact-null observations contain numerically distinct
  backgrounds. Signed-zero representation differences do not count. Under the
  ideal unchanged-art real-arithmetic alpha-over model this is alpha=P=0.
  Native float32 equality can also hide tiny nonzero coefficients, so this is
  not an exact native-alpha proof.
- An independently declared transparent canonical exterior provides seeds only
  at actual canonical boundary nodes with at least two jointly observed,
  unoccluded, exact-null outward neighbors. A screen edge, offscreen missing
  sample, covered neighbor or nonnull exterior pixel does not provide contact.
  A corner counts at most once per source, not once per exterior neighbor.
- Propose zero-alpha/zero-P only for currently unsupported eligible nodes in a
  component containing at least one seed. Preserve unobserved nodes, unseeded
  components, every supported coefficient, and every grain case. Four-neighbor
  connected components use SciPy's existing sparse graph implementation.
- Fixed initial limits: two repeated views, at most 128 originals and 4,194,304
  canonical pixels per artwork. Overflow fails; no source or coordinate
  subsampling, scene switches, error selection or fallback is allowed.

## Evidence And Interpretation

Archive original IDs, times and fingerprints; existing array hashes; counts;
first observed background and source; background variation; repeated exterior
and joint neighbor contacts; eligibility; both seed types; used edges; component
IDs; and the unsupported-only proposal mask. Report direct seeds separately
from spatial propagation. No new canonical support or coefficients are returned
by this helper. A future driver needs its own prospective output policy and
global fit-before-scoring freeze.

The helper checks chronology and records every supplied source, but cannot know
whether the caller omitted an original. Before any native trial, the driver must
bind and verify the complete expected per-art source roster and fingerprints.

Propagation asserts spatial continuity of transparency across a null-equal
component. That assertion is additional information, not a logical consequence
of source equality. With B=I=128 in all originals, an opaque P=128,alpha=1 region
can be observationally identical to transparency. On query B=64 the outcomes
differ by 64 codes. If that region joins a seeded null component, this prior
really does propose the wrong transparency. The automated negative control
asserts this false promotion and the explicit report warning; it is not removed
by a confidence threshold or hidden as an out-of-scope noise case.

## Required Controls Before Integration

Positive controls: background-excited seed extending an otherwise ambiguous
null region; declared exterior contact; a one-pixel transparent bridge; an
enclosed transparent hole with its own excited seed; and offscreen entry that
later supplies real exterior contacts.

Negative controls: constant unseeded component; opaque outline enclosing an
unseeded hole; nonnull one-pixel bridge; protected opaque camouflage; truly
opaque but source-equivalent unsupported camouflage; separately observed but
never jointly visible neighbors; covered data changes; one original only;
one-ULP nonnull mismatch; signed-zero fake excitation; redraw identity mixing;
unconfirmed/noisy inputs; crop boundary mistaken for exterior; unsupported input
formats, labels, geometry, source ordering and resource-limit violations.

Tests must verify coefficient/input bytes remain unchanged and returned evidence
is immutable. No native candidate, scored coordinate sample, acceptance claim
or automatic promotion is authorized by this protocol alone.
