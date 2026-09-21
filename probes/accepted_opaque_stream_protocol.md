# Accepted V25 Replay Wrapper

Status: new, unadmitted infrastructure; no candidate, native run or acceptance
claim. Frozen V25 producers and its independent reviewer are unchanged.

## Boundary

The caller authenticates the complete independently accepted twelve-case V25
native/source/producer/output closure before original access. It calls unchanged
`prepare_trial_case(row, opaque_item)`, obtaining the native case, immutable
`PreparedAcceptedContext`, the two original-only opaque proposals and replay
bindings. Preparation contains all ten original-only source passes. This wrapper
does not reinterpret a source-only marker as native acceptance.

`iter_accepted_opaque(prepared, case.truth, references,
reference_bindings=bindings, proposals=proposals, opaque_bindings=replay_bindings,
v25_reference=(path, report))` consumes the unchanged V16/V21/V23/V24 stream and
applies unchanged V25 `opaque_candidate`. References and bindings include every
ordered full-frame V25 map as well as inherited V24 references. Both clean and
grain cases are required by the outer runner; there is no scene selection here.

Each frame verifies its inherited packet, source clock/art/geometry, preserved
V24 pixels, V25 incoming and outgoing full float32 RGB/support hashes, baseline
hashes and the complete archived float32 error/support arrays. These are referee
checks, not candidate inputs. No error threshold or coordinate selects output.
The wrapper changes only the packet's candidate RGB/support and accepted error
to the guarded V25 values. Original, oracle and baseline fields stay unchanged.
Coincident-original RGB remains byte-identical. Grain V25 is still an exact RGB
and support no-op. The future identity stage has a separate policy.

## Restricted View

The yielded pair is `(AcceptedContextFrame, IdentityCandidateView)`. Only the
second object may cross an identity-candidate boundary. Its fields are exactly:

- `accepted`: immutable `CandidateContextView` with guarded V25 output data.
- `source`: an ordinary, normalized immutable `CompositeObservation` for the
  current held original. It includes supplied original background, visibility,
  art identity, timestamp and local-to-screen matrix, but no target renderer.
- `source_fingerprint`: that original's expected complete-roster fingerprint.

The held original is fetched once per each of the 49 source intervals in
addition to the unchanged inherited stream's fetch. Its full fingerprint,
original RGB, geometry, artwork and 24-Hz timestamp must agree with the accepted
contract. Positive supplied opacity/transparent labels are rejected. No fitted
alpha, target art, oracle, error, referee or callable is attached to this view.

At rational coincident timestamps the original is directly observed; support
changes there would be coverage corrections, not interpolation improvement.
This wrapper itself makes no identity support change. Between-original identity
conditions belong to the separately tested identity primitive and evaluator.

## Completion

The caller must exhaust all 121 frames and all 49 held-original intervals.
Extra/truncated streams fail. Source, opaque-evidence and V25 reference bindings
are rechecked at completion; the unchanged V24 stream also performs its complete
end checks. A partial consumer has no completed receipt. No global completion,
video export or automatic promotion is produced by this module.
