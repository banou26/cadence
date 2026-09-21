# Uniform Bounded-Paint Rescore

This separate diagnostic rescores every already-frozen clean-display request
with `PaintedCleanDisplayFamily` and the same paint-depth bound N=128 in all
six scenes and both artworks. No request is selected by its previous score,
and no per-scene or per-pixel depth is inferred. No actual source/query/native
render, mask decode, error-array read, or pixel admission occurs here.

## Prerequisites And Freeze

The unchanged V1 metadata/analytic-array loader binds the complete all-twelve
source-family, demand, and independent source/context replay closure. The new
loader additionally binds the complete V1 score run and its independent exact
source/witness/dual/endpoint proof review, plus the independent bounded-paint
helper/applicability receipt. Every old request and its exact family/background
key, weights, outcome, and arrays must agree with those complete artifacts.
The independent applicability receipt must cover all six target constructors,
the current painter code and helper dependencies, synthetic actual painter
operation checks, the global depth bound, and the separate old-P<=255 proof.

The code-bound palette cap establishes only that older model's applicability.
It is never an input color constraint to the new inference. The new family
retains its general widened box P<=255+128*767/2^24, not a palette-derived box.
All provenance strings identify the pinned independent applicability receipt.
Source/context and LP proof reviews are inherited, not claimed as new replays.
Inherited native files are hashed for closure but not decoded.

All twelve case contracts and the complete producer registry are frozen before
the first new family construction or LP. A missing or changed receipt, case,
producer, original dependency, or prior result refuses the run. Grain and
zero-demand artworks still produce explicit empty records and never construct
the new family. Existing or partial output directories are refused unchanged.

## Results And Comparisons

Cases and artworks are processed serially, with source-family construction
cached only within an artwork. Every exact request is scored once by the new,
unchanged helper. Empty families, solver failures and nonfinite results are
retained; infrastructure exceptions leave partial evidence and no complete
receipt. No palette, material, opacity, reliability, or threshold rule is added.

Each artwork persists a full new helper report for every request and NPZ arrays
containing its exact identity, source family, background bits, source/intermediate
weights, new status/bounds/RGB8 flags, and bit-for-bit copies of the previous
status/bounds/RGB8 fields. The complete older certificates remain in bound
previous artifacts. Zero-filled bounds/colors outside their validity masks
are placeholders, not black pixels or admitted support.

Old/new singleton comparisons distinguish preserved, gained, lost, conflicting,
and neither-singleton outcomes. Interval comparisons distinguish equal,
new-inside-old, old-inside-new, overlapping, disjoint, and unavailable boxes.
The new general family is not claimed to be an unconditional subset of the old
P<=255 family, so widened or lost cases are retained too. Each comparison and
outcome is counted by unique requests, all occurrences, coincident original
occurrences, and intermediate occurrences. These are the fixed request-eligible
masses, not all unknown output pixels.

Output verification checks request completeness, source associations, exact
previous result bits, new conditional model declarations, ordered finite bounds,
RGB8 endpoint mapping, comparison labels, and all weighted summaries. It does
not independently re-solve LPs or re-prove the saved rational/dual certificates.
A complete receipt is written only after all twelve results and every bound
input, producer, and output artifact pass their final checks.

Continuous-outer nonemptiness remains distinct from a feasible stored-native
paint history. Singleton scope is conditional clipped pre-encode RGB8, not
unclipped float32 truth or native admission. No artifact-free or automatic-anime
decomposition claim follows. A separate independent new-score proof review and
separately designed full-pack native trial remain future obligations.

Parent-owned command, only after independent driver readiness:

```sh
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./py -m probes.rescore_painted_display_demands --out work/regression/source-diagnostics/painted-display-demand-scores-v1
```
