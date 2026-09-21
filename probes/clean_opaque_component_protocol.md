# Exploratory Clean Opaque Components

This is a source-only constant-opaque-material continuity prior. It is not a
measurement of alpha, a material-identity certificate, or a native treatment.
The helper, tests and this protocol are separate from all frozen producers.

## Inputs And Fixed Rules

- One explicitly supplied artwork identity, complete expected original-ID/hash
  roster, canonical shape, and accepted float32 P/alpha plus boolean support.
- Independent clean confirmation with nonempty provenance. Never infer clean
  input from equality, sample variance, a scene name, or current fitted alpha.
- Consume every bound original once, in increasing ID/time order. Normalize
  legacy source wrappers before strict hashing. Wrong art, omitted/extra/changed
  sources, source opacity labels, changed screen shape and noninteger transforms
  are errors. The caller must bind the expected roster to the entire scene and
  accepted arrays to their actual archive; the helper cannot establish that
  external provenance from arrays alone.
- A node needs at least two visible originals and bit-identical image RGB in
  EVERY visible original. This tests constant I, not I==B. Occluded or offscreen
  samples are absent evidence, never black paint or inferred observations.
- A seed additionally needs accepted support, exactly alpha1, and original RGB
  matching accepted P bits. No fitted-color tolerance, source-cost threshold,
  nearest-color search, supplied semantic labels or inferred exterior is used.
- Every other supported node blocks propagation. Four-neighbor edges require
  equal source RGB and at least two distinct jointly visible originals. Different
  paints remain separate components; unseen nodes and unseeded components do not
  produce proposals. Edgewise repeated visibility does not claim the entire
  connected path was observed simultaneously.
- Propose only unsupported nodes in seeded components. Copy their own first
  visible original RGB exactly, retaining that source ID. Do not copy a fitted
  seed color, alter accepted arrays, change source support, or render anything.
- Nonclean calls still verify the complete original roster, but collect no
  image evidence and emit no proposals. A future all-twelve-case collector must
  preserve clean/grain identity and geometry bindings without copying labels or
  evidence from the clean counterpart into the grain case.

The immutable result contains the proposal mask, proposed source RGB (valid
only where proposed), first-observation RGB/source IDs, complete view and edge
counts, constancy, seed/barrier masks and component labels. Reports retain the
source fingerprints, accepted-array hashes, settings and explicit limitations.

## Required Positive And Negative Controls

- Repeated constant paint, accepted opaque seed, arbitrary changing background,
  exact original RGB copying and no mutation of supported arrays.
- Distinct paint components, absent/mismatched/nonopaque seeds, missing nodes,
  diagonal-only contact and insufficient joint visibility all abstain.
- A single visible color change or one-bit float difference breaks constancy;
  signed zero uses actual bits. Offscreen-entry and occlusion respect coverage.
- Full roster/hash/art/time validation remains active when grain is disabled.
- Transparent camouflage: accepted opaque64 adjacent to truly transparent
  source background64 passes the prior; on query background128 the copied64
  is wrong by64. This control must retain the false proposal explicitly.
- Fractional camouflage: alpha.5, foreground64, source background64 also passes;
  on query background128 the true composite is96, so copied64 is wrong by32.

These negatives are not reasons to tune equality, view counts, colors or scene
selection until a native example passes. They establish the assumption's scope.
Any future query overlay needs a separately frozen trial, clean/unoccluded
output-only support expansion, protected accepted RGB/support and original
anchors, complete source replay and independent full-pack scoring. No collector,
native mask population, query pixel selection or output scoring is authorized by
this helper protocol.
