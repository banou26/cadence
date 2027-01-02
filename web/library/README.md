# @banou/cadence

Cadence smooths pans, tilts and zooms in 24 fps anime. It moves the original drawings at 60 fps while keeping the timing of the animation.

**[Watch the video comparisons](https://cadence.banou.dev/)** · [Open Player](https://player.fkn.app/)

To watch your own file, turn on **Settings → Cadence** in Player. Select the arrow beside **Cadence**, turn on **Anime** and choose **Interpolation → Auto**. Scenes that Cadence can’t smooth reliably keep their original motion.

## Install

If you already use `useCadence` from `@banou/media-player/cadence`, the player includes Cadence.
To add it to your own player, install the browser alpha.

```sh
npm install --save-exact @banou/cadence@alpha
```

Cadence needs WebGPU and the video fragments from the player. The [integration guide](https://github.com/banou26/cadence/blob/main/web/library/GUIDE.md) covers worker setup, supported formats and playback controls.
The [React example](https://github.com/banou26/cadence/tree/main/examples/media-player) runs with a local video file.

For a local build, install the matching archive with `npm install ./banou-cadence-0.1.0-alpha.36.tgz`.
