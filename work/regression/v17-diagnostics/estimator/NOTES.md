# V17 Estimator Review

Read-only review of the frozen V16 source diagnosis and current fitting code.
No candidate arrays, native thresholds, fixtures, or frozen producers changed.
The courtyard location was selected by the earlier error audit; it is not an
independent success sample and must not determine candidate settings.

## The Narrow First Change

`conditioned_drawing._costs` measures endpoint excess above the independent
continuous physical GLS fit. `solve_occupancy_costs` then creates a binary
node as soon as either endpoint is admissible. Continuous is no longer a choice
at that node. This is intentional in the defined binary objective, not a
failure of the min-cut solver.

The complexity stage defines, in full code-SSE units:

- J0 = C0.
- J1 = C1 + h.
- Jc = Cc + 2h, with h = 2 * summed marginal noise energy / view count.

Yet Jc is used for endpoint admission, not as a selectable state once admission
succeeds. Consequently Jc < J1 does not prevent opaque output. None of these
charges estimates independent observations or supplies a confidence interval.

The courtyard source-only example has 18 views but only one different
background. That view supplies 94.44% of centered background excitation.
Its opaque excess 6.23404 is below the original cap 10.50718. The complexity
charge is approximately 4.66986, so J1 exceeds Jc by approximately 1.56418
before pair costs. Conditioning does not remove this ambiguity; the original
and conditioned independent alpha estimates are about .7354 and .7399.

For interior physical color faces, the source profile is

    C(alpha) = Cmin + V_B * (alpha - alpha_hat)^2.

The source count alone says nothing about V_B or how many distinct observations
supply it. Robustly discarding the sole unusual background would remove the
only alpha-identifying contrast rather than fix the estimator.

## Exact Opaque-To-Continuous Move

A bounded next candidate may choose only between each incoming opaque
parameter pair and its existing conditioned-independent pair. It performs no
new image filtering, parameter averaging, color recovery, or registration.
The selected pair stays canonical and fixed across rendering queries.

If the pair energy is explicitly extended to

    w_ij * abs(alpha_i - alpha_j),

it agrees with the old binary Potts cost at alpha 0/1. For mutable nodes whose
old alpha is 1 and alternative alpha is c_i in [0,1], the four move costs are

    E00 = 0
    E01 = w * (1 - c_j)
    E10 = w * (1 - c_i)
    E11 = w * abs(c_i - c_j).

E00 + E11 <= E01 + E10, so the move is submodular and permits an exact binary
cut. A supported fixed neighbor contributes two exact unary boundary costs.
Do not extend this reasoning to mixed-direction moves without checking their
actual four-cost submodularity. Do not replace continuous-alpha differences
by equality of state labels: two state-2 texels need not have equal alpha.

The extension is an explicit new regularized objective. It is not a globally
optimal unconstrained three-state model, and lowering it does not guarantee a
better unseen-background reconstruction. A continuous candidate can itself be
wrong under correlated grain. Protecting old null, state-3, unknown, and clean
pixels limits this particular experiment's changes; it does not prove opacity.

Independent regression controls should cover:

1. Admitted opacity with cheaper Jc, and the converse with useful cheaper J1.
2. Exhaustive small-grid move energies, including random c_i, weights, and
   fixed alpha 0, 1, and fractional boundaries.
3. Unequal neighboring continuous alpha values, zero bonds, missing support,
   and fixed state-3 pixels.
4. Exact ties and no-candidate cases preserving all incoming bytes.
5. Unaries in full code-SSE units, common-offset cancellation, and direct
   source-cost checks on the emitted float32 parameters.
6. A strongly observed one-pixel opaque feature and a fractional edge.
7. A source-identical true-opaque-plus-correlated-noise explanation of a
   fractional fit, demonstrating that the energy rule is not an absence or
   transparency certificate.

## Spatial Shared-Material Option, Not Implemented

The next spatial option should share full (P, alpha), not average stored alpha
or require separately well-identified foreground colors. The current palette
stage has no qualified donors in the courtyard neighborhood. A same-material
pool can obtain background diversity from different neighboring source paths,
which a donor-by-donor foreground-color gate can miss.

A conservative prototype would enumerate leave-center-out donor cohorts inside
one fixed finite neighborhood. Pair compatibility must be based on original
registered source equations and the existing explicit source-cost budgets.
Complete-link cohorts and a final joint per-donor cost check avoid chaining
incompatible ends. Fit one common physical four-parameter model to a cohort,
then test the untouched recipient against its own original source cost. Require
multiple donors, retain all compatible alternatives, and abstain when distinct
alternatives disagree. No semantic identity or opaque donor is supplied.

For a candidate cohort G, pooled sufficient statistics are exact:

    n = sum_j n_j
    Bbar = sum_j n_j * Bbar_j / n
    Dbar = sum_j n_j * Dbar_j / n
    V_B = sum_j [V_Bj + n_j * ||Bbar_j - Bbar||_W^2],

with analogous V_D and cross-covariance terms. The existing 27-face physical
solver can fit this proposed shared material. This adds the assumption of
shared material parameters, not independent noise samples. In particular, a
pooled pixel count must not shrink an uncertainty budget as if neighboring
correlated grain were independent.

Per-recipient source guards protect sufficiently strong thin ink and AA changes
without a size filter. Weak, camouflaged, or source-identical thin artwork can
still pass the shared-material test incorrectly. A full ambiguous cohort must
therefore remain an explicit negative control, not be resolved by smoothness
or nearest-neighbor preference. Blanket RGB similarity is insufficient because
similar source composites can conceal different alpha/P pairs.

An alternative future estimator is a small joint spatial-temporal GLS fit with
independent P/alpha at every texel and covariance learned only on matched null
paths. It can exploit correlated noise without a shared-art prior, but it adds
large covariance transport and validation obligations. Existing V13 full-time
covariance controls did not justify a native replacement, so this is not the
practical first V17 trial.

## Inputs Read

- work/regression/source-diagnostics/courtyard-lift-grain.md
- RESEARCH_V16.md, RESEARCH_V13.md
- cadence/conditioned_drawing.py
- cadence/endpoint_complexity_prior.py
- cadence/occupancy_graph.py
- cadence/shared_coverage_drawing.py
- cadence/pair_predictive_boundary.py
- cadence/trajectory_drawing.py
- cadence/local_color_segment.py
- eval/test_endpoint_complexity_prior.py
- eval/test_shared_coverage_drawing.py
- eval/test_pair_predictive_boundary.py
