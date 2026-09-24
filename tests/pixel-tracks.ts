import { readFile } from 'node:fs/promises'
import { motionTracks } from '../src/pixel-layers.ts'

// Usage: node --import tsx tests/pixel-tracks.ts <camera.json>: motion tracks rebuilt from a measured camera's candidates.
const camera = JSON.parse(await readFile(process.argv[2], 'utf8'))
const tracks = motionTracks(camera.motions)
for (const [i, track] of tracks.entries()) {
  const members = track.members.map((m: { dx: number } | undefined) => m ? m.dx.toFixed(1) : '.')
  console.log(i, 'support', track.support, 'pairs', track.members.filter(Boolean).length, members.slice(0, 40).join(' '))
}
