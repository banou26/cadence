# Numerical Evidence And Execution Checkpoints

This is a versioned correction of input loader c2747746. The failed native
attempt is retained with its original pins, log and terminal session receipt.
All source, calibration, threshold, geometry and rendering code stays unchanged.

V3's independent numerical replay intentionally authenticates `bindings`,
`frozen_files` and `output_files`. The separate `execution_checkpoint_files`
registry describes temporary execution payloads, not additional final numerical
inputs. The frozen checkpoint protocol already states that numerical replay
does not traverse these chunks. Its independently pinned V3 root authenticates
the registry itself. The original loader wrongly required every checkpoint
payload to appear in the independent replay's numerical graph; actual input
validation failed before creating a native output directory.

V2 removes only that false subset requirement. Final source data, populations,
geometry and score outputs still require exact membership in the independently
verified graph. No checkpoint payload is read, silently added to calibration's
prospective graph, or claimed independently replayed. All twelve source cases,
both fixed thresholds, explicit seven-role pins and original archive proof are
unchanged. The full accepted loader still runs once. Existing array validation
in that inherited loader remains declared; V2 does not itself decode arrays.

The permanent tests rerun the original loader controls against V2 and include
separate checkpoint payloads absent from the numerical graph. Missing numerical
leaves and altered authenticated checkpoint registries must still fail. The
code fork allows the historical frozen implementation and its evidence to stay
byte-identical; review the semantic diff before using a new launch adapter.
