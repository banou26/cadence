# Cadence

Cadence smooths camera movement in 24 fps anime by repositioning the original drawings. A pan can glide at 60 fps while a character’s blink keeps its original timing.

**[Watch the side-by-side demo](https://cadence.banou.dev/)** · [Try your own video](https://player.fkn.app/)

## See the difference

In the demo, drag the divider and watch the horizontal lines behind the character as the camera tilts. Or select a preview below to play the clip with Cadence.

| Tilt · Code Geass R2 | Pan · Violet Evergarden | Zoom · Fullmetal Alchemist: Brotherhood |
| :---: | :---: | :---: |
| [![Watch the tilt with Cadence](https://cadence.banou.dev/media/cg05-36-small.jpg)](https://cadence.banou.dev/media/cg05-36-cadence.mp4) | [![Watch the pan with Cadence](https://cadence.banou.dev/media/ve11-84-small.jpg)](https://cadence.banou.dev/media/ve11-84-cadence.mp4) | [![Watch the zoom with Cadence](https://cadence.banou.dev/media/fm02-1089-small.jpg)](https://cadence.banou.dev/media/fm02-1089-cadence.mp4) |
| [Original](https://cadence.banou.dev/media/cg05-36-original.mp4) · [Cadence](https://cadence.banou.dev/media/cg05-36-cadence.mp4) | [Original](https://cadence.banou.dev/media/ve11-84-original.mp4) · [Cadence](https://cadence.banou.dev/media/ve11-84-cadence.mp4) | [Original](https://cadence.banou.dev/media/fm02-1089-original.mp4) · [Cadence](https://cadence.banou.dev/media/fm02-1089-cadence.mp4) |

## Watch your own anime

1. Open [Player](https://player.fkn.app/) in a browser with WebGPU and choose a video file.
2. Open **Settings** and turn on **Cadence**.
3. Select the arrow beside **Cadence**, turn on **Anime** and set **Interpolation** to **Auto**.

Cadence checks each scene on your device while you watch. Auto leaves a scene alone if it can’t follow the camera reliably or finish in time.

[Playback tips](docs/playback.md) · [Add Cadence to a player](web/library/README.md) · [Convert a file offline](docs/offline.md) · [How it works](DESIGN.md)
