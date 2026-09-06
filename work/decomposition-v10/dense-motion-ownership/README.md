# Interrupted Pre-Oracle Run

This first native run stopped after the clean1->2 and3->4 source-only ownership
arrays were written. No target-oracle evaluation or complete ownership review
was produced. Existing files and producer snapshots are preserved unchanged.

The clean8->9 pair triggered the strict nonnegative-cost validation because
OpenCV float32 box filtering returned249 negative roundoff entries, with minimum
`-2.2737367e-15`, from nonnegative absolute-difference inputs. The mathematically
nonnegative cost was subsequently clamped at zero, with a regression test, and
the unchanged treatment settings were rerun in the separate
`dense-motion-ownership-v2` directory.
