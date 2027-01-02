# Watching anime with Cadence

Open your file in [Player](https://player.fkn.app/). Turn on **Settings → Cadence** and select the arrow beside it.
Turn on **Anime** and start with **Interpolation → Auto**. Switch to **Original** to compare the same scene.

[Ripple](https://torrent.fkn.app/) has the same controls, including when Stub opens a title there.
If Stub suggested a profile, **Use automatic** restores it. Turning **Anime** off selects FlyHigh for other video.

## Why did a scene stay at its original frame rate?

Look at the status above the scene timeline. Cadence looks ahead as the video loads.
If it falls behind, it lets the original video play while it checks later scenes.
Pausing briefly or jumping back a few seconds can give it another chance.

Auto works best when the whole picture moves together. If a background slides behind a still character,
moving the entire frame can make the character wobble. Auto usually leaves that scene alone.
**Keep interpolation** lets you try more scenes with a verified camera move, at the risk of visible errors.

## What if a smooth pan keeps cutting back to the original?

With **Anime** on, try **Advanced → Playback buffer**. Start at 500 ms, then try 700 ms.
This gives Cadence more pictures to draw from during short delays. It only helps after the scene has been checked.

The default is 300 ms. You can change it while watching, from 100 to 1000 ms.
At 1080p and 60 fps, 500 and 700 ms hold about 30 and 42 pictures, using up to 237 and 332 MiB of pixel data.

## Which videos work?

Start with a 24 or 23.976 fps SDR video and a browser with WebGPU. Cadence keeps the original aspect ratio,
including for older 4:3 and anamorphic video. It uses the original resolution through 4K UHD and scales
larger pictures down for display. See [supported formats and limits](../web/library/GUIDE.md#scope-of-this-alpha).
