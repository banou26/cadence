import { initOpenCV } from '@banou/opencv-wasm'
import { buildScenePlates, refineRigidScene } from '../src/pixel-refine.ts'
import { measureScenePlanes, orderPlanes, rigidPaths, type RigidLayer } from '../src/pixel-rigid.ts'
import { camera, flatTrunk, nothing, source, wideFrames, wideTrunk } from './pixel-planes.test.ts'
// The wide flat trunk shot darkened, as a night scene: every value times `scale`, the noise unchanged.
await initOpenCV()
const flatScore = (plane: RigidLayer) => {
  const { atlas, cover } = plane
  let flat = 0, hit = 0, gaps = 0, wrong = 0
  for (let y = 0; y < atlas.height; y++) for (let a = 0; a < atlas.width; a++) {
    const u = a + atlas.x + .5, i = y * atlas.width + a
    if (flatTrunk(u - 1) && flatTrunk(u + 1)) { flat++; hit += cover[i] } else if (!wideTrunk(u - 1) && !wideTrunk(u) && !wideTrunk(u + 1) && plane.decided[i]) { gaps++; wrong += cover[i] }
  }
  return { flat: +(hit / flat).toFixed(3), gaps: +(wrong / gaps).toFixed(4) }
}
for (const scale of [1, .25, .1]) {
  const frames = wideFrames.map(f => ({ ...f, data: f.data.map(v => v * scale) })), shot = { ...source, frame: async (t: number) => frames[t] }
  const first = await buildScenePlates(shot, camera, nothing, await measureScenePlanes(shot, camera, orderPlanes(camera, rigidPaths(camera))))
  const second = await refineRigidScene(shot, camera, nothing, first.layers)
  console.log('scale', scale, 'first', JSON.stringify(flatScore(first.layers[2])), 'second', JSON.stringify(flatScore(second.layers[2])), 'claimed', second.claimed.join(' '))
}
