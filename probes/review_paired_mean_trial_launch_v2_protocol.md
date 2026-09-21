# Corrected Loader Review Launch

New adapter; existing input loaders, numerical producers and the independently
reviewed native reviewer are unchanged. No real review is authorized by this
file or by the synthetic tests.

The default CLI in the frozen native reviewer points at the historical input
loader. Use this separate adapter with explicit `--input-readiness` and
`--input-readiness-sha256`, matching the completed native trial's corrected
`paired_mean_trial_launch_v2.load` invocation. Pass that exact loader via
`functools.partial` to `review_paired_mean_trial.run(input_loader=...)`.
Do not execute a duplicate input load. Do not modify or extend the loader's
return value: the core must reconstruct exactly the original native input graph.

Before invoking the core, bind the literal completed core orchestration review,
its complete live/snapshot producer graph, the permanent control receipt/log,
the frozen core and corrected native launcher, the supplied native report and
pins, explicit input readiness, raw oracle, and this adapter's producer files.
Save adapter-only evidence in `<out>/launch-inputs-frozen.json`; the core writes
to the fresh `<out>/core/` directory. These adapter dependencies are not inserted
into core source/case bindings.

After the core returns, require its complete actual two-policy review schema,
the exact disk report equal to its return value, all twelve case proofs for
each policy, frame/map/video totals, exact case paths/hashes/aggregate joins,
and its complete input/output graph. Rehash every bound core and adapter input,
output and producer snapshot. Only then publish `<out>/report.json`, binding
the core receipt. Ordinary quality failures are preserved and do not prevent
an otherwise complete consistency review. Integrity or incomplete-core failures
leave any partial evidence but no completed adapter receipt.

Tests use synthetic files and a stub core runner/loader to exercise argument
forwarding, identity of the returned native input object, absence of duplicate
loads, actual disk graph joins, parent/case mismatch, truncated last-case proof,
late core exceptions and final input mutation. They do not replay original
footage, render a native candidate or decode actual videos. The adapter is only
launch/provenance orchestration, not another numerical correctness or grain
quality proof.
