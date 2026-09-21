# Original GLS Current Reels

This presentation-only adapter requires explicit SHA256 pins for one completed
`run_original_gls_ablation` native trial and its completed
`review_original_gls_ablation` independent review. The latter is the trust
boundary for source replay, original-stage provenance, selection, arithmetic,
error/support maps and numerical quality accounting. It is not rerun here.

The adapter joins the actual single-policy top/summary graph, all 12 current
case reports, all 12 independent case receipts, the independent input freeze,
and all six media roles per case. It checks the exact 1,560 native output
registry entries against the reviewed graph without loading canonical or map
arrays. It rehashes the pinned roots, current source/design/audit receipt JSON,
case reports/proofs, all 72 media files and its own producer snapshots. It does
not rehash the full historical source archive or call an accepted-input loader.

Only the current comparison previews are assembled. There is one clean and
one grain reel, each in this fixed order: entry, platform, desk, coast,
forest-scout, courtyard-lift. Each scene has 121 frames at exactly 60 fps;
each reel has 726 frames. The unchanged Fable media helper checks every input
and output presentation timestamp as a rational value, complete decoded EOF,
codec/geometry and decoded BGR pixel hashes. FFmpeg stream copy is required;
there is no re-encoding, new scene rendering, fallback to older runs, or policy
mixing. The previews themselves remain lossy; stream-copy pixel identity is
only relative to those already-reviewed previews.

All scoped inputs, producer snapshots, input freeze, concatenation listings
and both reel file hashes are rechecked after both assemblies. A failure leaves
an explicit incomplete receipt with completed and physically present output
accounting. Existing output directories are refused, not overwritten. Ordinary
quality failures are retained and exported. A completed reel pair does not
assert artifact-free output or promote the ablation to an accepted estimator.

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ./py -m probes.original_gls_reels \
  --trial <completed-native-dir> --trial-sha256 <native-report-sha256> \
  --review <completed-independent-dir> --review-sha256 <review-report-sha256> \
  --out <fresh-output-dir>
```

Tests use synthetic report/proof graphs as the explicit numerical-review trust
substitute, plus small real H264 clips. They do not certify native reconstruction
quality or replay accepted source archives. Actual full reels must wait for the
complete native and independent-review roots.
