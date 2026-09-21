# Corrected Input Scope Launch

The original ea3fe405 launcher and c2747746 input loader remain frozen after
the failed pre-output run. This new wrapper calls the original launcher with
its existing `base_loader` injection point, supplying only the reviewed V2
input loader. All original helper proofs and actual calibration arithmetic
remain required. No numerical producer, threshold, source evidence, native
runner, membership ordering, rendering or quality gate changes.

The V2 readiness report path and SHA256 must be explicitly supplied. Require
its no-findings status, exact current V2 code/test/protocol hashes, complete
bound review/snapshot graph, and explicit numerical/checkpoint scope flag
before entering the inherited launcher. Merge this entire additional graph
and the wrapper's own producer files into the native input freeze. Recheck it
after the inherited loader returns, and retain it in the runner's subsequent
source, target and final checks. A new readiness file is never silently pinned
from its current bytes. The accepted loader still runs exactly once.

CLI: `./py -m probes.paired_mean_trial_launch_v2 --pins PATH --out NEW_DIR
--input-readiness REPORT --input-readiness-sha256 DIGEST`. Use a new isolated
Python bytecode cache. This wrapper does not authorize promotion or claim
native quality; complete actual independent native/video review still follows.
