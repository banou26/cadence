# Interrupted Pre-Oracle Export

All six clean source-only dense ownership maps were computed. The run stopped
while annotating the first review image because installed OpenCV5 `putText`
requires an8-bit raster and the presentation overlay was still float32.

No target-oracle scoring occurred. All masks, original inputs and producer
snapshots remain untouched. A presentation-only conversion to uint8 before text,
with a focused exporter regression, is rerun in `dense-motion-ownership-v3`.
