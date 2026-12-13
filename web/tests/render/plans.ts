import type { Matrix } from '../../src/record/track.ts'
import type { Plan, Positions } from '../../src/render/host.ts'

import { H, W } from '../../src/host.ts'
import { innerOf, moveOf, rectOf, sidesOf } from '../../src/render/host.ts'

// Made-up plans for the engine's unit tests: each kind of output the engine encodes differently (a translation with a
// border, its candidates and readings with and without positions; a zoom; a lead that does not move).

const T = (dx: number, dy: number): Matrix => [1, 0, dx, 0, 1, dy, 0, 0, 1]
const Z = (s: number, dx: number, dy: number): Matrix => [s, 0, dx, 0, s, dy, 0, 0, 1]
const size: [number, number] = [H, W]

const positions = (d: number): Positions => ({
  xs: Float32Array.from({ length: W }, (_, i) => i + d), ys: Float32Array.from({ length: H }, (_, i) => i - d),
  inX: Uint8Array.from({ length: W }, (_, i) => (i + d >= 0 && i + d <= W - 1 ? 1 : 0)),
  inY: Uint8Array.from({ length: H }, (_, i) => (i - d >= 0 && i - d <= H - 1 ? 1 : 0)),
})

export const translation = (n: number, dx = 3.25, dy = -2.5): Plan => {
  const a = T(dx, dy)
  return {
    t: n + 0.4, n, other: n + 1, lead: moveOf(a), leadTrack: 0, own: 0, rect: rectOf(a, size), sides: sidesOf(a, size),
    candidates: [
      { m: n + 1, move: moveOf(T(1.5, 0)), rect: rectOf(T(1.5, 0), size), judge: moveOf(T(-1.75, 2.5)), positions: positions(-1.75) },
      { m: n - 1, move: moveOf(Z(1.01, -4, -2)), judge: moveOf(Z(0.99, 4, 2)) },
    ],
    readings: [
      { frame: n, track: 0, a, kind: 'own', stands: false, move: moveOf(a), positions: positions(dx) },
      { frame: n + 1, track: 0, a: T(0, 0), kind: 'stands', stands: true, move: moveOf(T(0, 0)), positions: positions(0) },
      { frame: n + 1, track: 1, a: Z(1.02, -3, -1), kind: 'carried', stands: false, move: moveOf(Z(1.02, -3, -1)) },
    ],
    samples: [a, Z(1.02, -3, -1)],
  }
}

export const zoom = (n: number): Plan => {
  const a = Z(1.03, -20, -12)
  return {
    t: n + 0.4, n, other: n + 1, lead: moveOf(a), leadTrack: 0, own: 0, inner: innerOf(a, size),
    candidates: [{ m: n + 1, move: moveOf(Z(1.02, -15, -9)), judge: moveOf(Z(0.99, 6, 3)) }],
    readings: [{ frame: n, track: 0, a, kind: 'own', stands: false, move: moveOf(a) }],
    samples: [a],
  }
}

export const still = (n: number): Plan => {
  const a = T(0, 0)
  return {
    t: n, n, other: undefined, lead: moveOf(a), leadTrack: 0, own: 0, rect: rectOf(a, size), sides: sidesOf(a, size),
    candidates: [], readings: [{ frame: n, track: 0, a, kind: 'own', stands: true, move: moveOf(a), positions: positions(0) }],
    samples: [a],
  }
}
