# Cadence in the browser

To watch anime, [compare the clips](https://cadence.banou.dev/) or [try your own video](../docs/playback.md).
To add Cadence to a player, see the [integration guide](library/GUIDE.md).

## Build the live npm library

`@banou/cadence` checks the fragments arriving from `@banou/media-player` during ordinary playback. It
starts fresh on every remuxer run and loads no saved measurements. The host owns the video, sound,
subtitles and controls. The worker draws checked pictures on a separate canvas.
The build bundles the WebGPU waits from `@banou/ponyfill/webgpu` and their license in
`worker.js`. The player can still serve that file alone.

From `web/`, build the private archive with

```sh
npm ci --ignore-scripts
npm run pack:lib
```

The [Vite example](../examples/media-player/README.md) accepts local files.
The [optional decoder](./decoder/README.md) supplies native planes for HEVC and for browsers that otherwise
give the analyser only RGB. Cadence also prefers it for H.264 pictures above 2,073,600 pixels
to keep large reads off the browser's playback path. It is distributed separately.

## Choose a worker

From alpha.36, `@banou/cadence/worker.js` uses **Fast**. It tracks corners
between adjacent drawings and checks short overlapping sections. Import
`@banou/cadence/reference-worker.js` for the previous worker, which checks
individual output pictures. They can smooth different parts of the same pan.
See [worker selection](library/GUIDE.md#choose-a-worker) for the differences.

`npm run build:lib` writes one host and both standalone workers to
`library/dist/`. The existing `@banou/cadence/fast-worker.js` import aliases
`worker.js`. If you copy assets directly, use `dist/worker.js` for Fast or
`dist/reference-worker.js` for the reference worker. `npm run build:fast`
still writes just the host and Fast to `library/fast-dist/`.

Fast can scan WebCodecs textures directly. For HEVC this is limited to
Apple adapters. For H.264 the native plane probe must pass first, and NVIDIA
adapters keep the verified plane reader. A worker's ready message identifies
the available plane reader.

## Publish an alpha

Keep the source package private. After the local checks, bump the alpha version in the library,
example and their installation instructions. Run **Publish Cadence** on `main` from GitHub
Actions with the exact version in `web/library/package.json`.

The check job uses `npm run stage:alpha` to pack the public client, workers, types and README,
then installs and tests that archive. Only the publish job has an OIDC identity. The trusted
publisher on npm must name `banou26/cadence` and `publish-lib.yml` with publish and dist-tag
permissions. The job checks the archive before and after publishing. If npm delays the download,
rerunning the same revision can finish the tags without publishing a second version. The
`latest` tag follows the alpha series only while it already points at that series.

## Verification

See [testing the browser engine](TESTING.md) for unit tests, GPU checks and player comparisons.

### Replay reported scenes

[Save and replay a short clip](TESTING.md#replay-reported-scenes) to check a playback issue.
