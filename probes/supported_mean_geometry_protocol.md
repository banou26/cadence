# Supported Mean Measurement Geometry

This pure geometry stage connects a fresh supported-V26 census to the existing
grain-contrast measurement code. It is not a renderer, confidence model, score,
replacement mask or admission rule. No old calibration score is reused.

The caller must first authenticate the complete all12 fresh census and its
source/current-support associations. Group keys omit actual screen coordinates
and background triplets, so matching a group key alone is not that proof. The
new independent frame reader recounts saved pixel memberships and groups;
complete source context extraction remains the census producer's responsibility.

## One Immutable Geometry Per Case

`SupportedMeanGeometry` retains complete49 absolute source translations and
artwork IDs plus the certified-null source bitset. These arrays are checked
and copied once per case. Source certification comes from original exterior,
visibility and endpoint censorship, never from the accepted support mask.
The caller binds source fingerprints and the exact archive bytes.

Each `freeze_group` call checks the recorded24-to60 clock, held/query positions,
complete same-art source IDs, current-support/context provenance and both
candidate sides. An empty bitset requires separately certified exterior;
observed held contexts must contain their actual held original. Clean and
coincident-original frames cannot produce candidate groups. Keep every valid
candidate including both-exterior cases and its full occurrence multiplicity.

The shared stencil function is unchanged. Query and held paths use their own
`T_source-Q` and `T_source-H` offsets and exact rational cancellation of repeated
source-time/offset terms. Fixed-screen and wrong-held-offset controls are built
alongside the primary stencil, not substituted for it. Sparse same-art rows
never replace the full49 source translation clock.

## Fixed Search And Matched Controls

Use the existing overflow-checked anchor search with8192 search positions,
256 training anchors,128 validation anchors and an8-pixel guard gap. The search
axis depends on all49 translations, including sources absent from the group.
These are search budgets, not a new reliability threshold.

Select anchors for the primary paired stencil only. At the same anchors,
retain each control's separate complete-footprint certification and whole-band
membership mask. Do not find favorable replacement anchors for a failed
control. A bounded search finding no anchors is an insufficient measurement,
not proof that no valid anchors exist.

An algebraically empty primary stencil retains the group and its occurrence
count with zero anchors. An empty control with nonempty primary anchors remains
a control of the primary contrast at those anchors. Neither cancellation nor
matching means implies native RGB equality: supplied exterior backgrounds may
differ, and native composition has distinct source-copy, clipping and float32
association rules.

The result includes an immutable existing `FrozenContrastGroup` and detached
search/identity records. A future driver must freeze every group's geometry
across all12 cases before reading original-null residual values, then feed
bounded batches of at most500 groups to the unchanged scorer. Its empirical
exterior moments do not bound artwork-interior errors or prove improvement
over accepted fitting. Supported-pixel calibration and a separate all12 native
replacement experiment with independent review are still required.

## Focused Controls

Tiny controls compare all three stencils, exact anchor order and control masks
against the shared reference implementation. They exercise sparse absolute
IDs, held-self membership, missing versus exterior, cancelled controls with
nonzero primary contrast, absent anchors, whole-footprint guarded bands,
source/metadata mutations and overflow refusal. They do not execute the full
native census or establish artifact-free interpolation.
