# Original test scenes

Recovered on 2026-09-22 after `work/` was deleted. The original MTBB episode
files survived under `~/torrents`, so the scenes could be extracted again.

## Recovered footage

All six scenes are 1920 x 1080 at 24000/1001 fps. Full-precision, 16-bit RGB PNG
frames are in `work/shots/<scene>/f00000.png`, numbered from zero. Playable H.264
previews are in `work/peek/<scene>.mp4`; these are 8-bit viewing copies.

| Scene | Episode | First source frame (zero-based) | Frames | Old alias |
| --- | --- | ---: | ---: | --- |
| market-pan | S2 episode 1 | 5400 | 117 | pan-clean |
| street-busy | S2 episode 1 | 23893 | 100 | pan-busy |
| long-pan | S2 episode 1 | 4247 | 169 | pan-long |
| cart-parallax | S2 episode 1 | 5519 | 105 | pan-twos |
| s1-day-pan | S1 episode 1 | 27519 | 43 | |
| s1-day-busy | S1 episode 1 | 9163 | 56 | |

The four aliases are relative directory symlinks to the corresponding scenes,
so the old paths work without duplicating the images.

Every recovered frame matches the byte length recorded before deletion. All
117 market-pan files also match their historical SHA-256 hashes from the surviving
comparison report. Historical hashes were not available for the other scenes;
matching sizes are useful corroboration, not a cryptographic equality check.

## Reproduce the extraction

[scenes.json](scenes.json) records the original episode filenames, exact start
times, frame ranges, aliases and SHA-256 hashes of all 590 recovered PNGs. Keep
this small manifest with the source code; the footage itself remains ignored.

The original sources are:

- `~/torrents/[MTBB] Mushoku Tensei S2 (BD 1080p)/[MTBB] Mushoku Tensei S2 - 01 (BD 1080p) [3F5DD909].mkv`
- `~/torrents/[MTBB] Mushoku Tensei (BD 1080p)/[MTBB] Mushoku Tensei - 01v3 [0C3C916A].mkv`

For example, recreate the market scene in an empty directory:

```sh
mkdir -p work/shots/market-pan
ffmpeg -n -ss 225.225000 \
  -i "$HOME/torrents/[MTBB] Mushoku Tensei S2 (BD 1080p)/[MTBB] Mushoku Tensei S2 - 01 (BD 1080p) [3F5DD909].mkv" \
  -frames:v 117 -fps_mode passthrough -pix_fmt rgb48le \
  -start_number 0 work/shots/market-pan/f%05d.png
```

For another scene, use its `source`, `startSeconds` and `frameCount` from the
manifest. These starts already include the original boundary trimming. Do not
trim them again. PNG encoding or color conversion changes between FFmpeg
versions can change the file hashes; this recovery used FFmpeg on the local
machine and verified the results as described above.

This recovers the original six-scene test set. It does not restore the deleted
models, caches, old renders or other research assets formerly under `work/`.
