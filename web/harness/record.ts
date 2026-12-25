import type { Shot, Track } from '../src/record/index.ts'
import type { Fraction } from '../src/record/timeline.ts'

import { H, W } from '../src/host.ts'
import { inputsOf } from '../src/record/index.ts'
import { instantsOf, stepOf } from '../src/record/timeline.ts'

// The records and cases that the reference's tools/record.py writes, as the engine takes them: each track with its size,
// its frames and its matrices as doubles. The files are our own, so nothing is checked here.

/** What the reference decided about a range of a video: `first` is the range's first frame in the file. */
export type Film = {
  media: { name: string, first: number, frames: number, size: [number, number] }
  fpsIn: Fraction, fpsOut: Fraction, shots: Shot[]
}
type Saved = { tracks: { model: Track['model'], support: number, matrices?: number[] }[] }

/** A shot of a record, or of a golden case. */
export const parseShot = (saved: unknown, size: [number, number] = [H, W]): Shot => {
  const { moved, tried, ...shot } = saved as Shot & { moved?: Saved, tried?: Saved }
  const frames = shot.frames[1] - shot.frames[0] + 1
  const attempt = <T extends Saved>(a: T) => ({
    ...a, tracks: a.tracks.map(({ matrices, ...t }): Track => ({ ...t, size, frames, ...(matrices && { matrices: Float64Array.from(matrices) }) })),
  })
  return { ...shot, ...(moved && { moved: attempt(moved) }), ...(tried && { tried: attempt(tried) }) }
}
export const parse = (json: string): Film => {
  const film = JSON.parse(json) as Film
  return { ...film, shots: film.shots.map((s) => parseShot(s, film.media.size)) }
}
export const stringify = (film: Film) => JSON.stringify(film, (_, v) => v instanceof Float64Array ? Array.from(v) : v as unknown)

/** The film with only its attempts (of the shots that start at `starts`), for the gate of the harness. */
export const attemptsOf = (film: Film, starts?: number[]): Film => {
  const shots = film.shots.filter((s) => (s.tried || s.moved) && (!starts || starts.includes(s.frames[0])))
  if (!shots.length || (starts && shots.length !== starts.length)) throw new Error('give one start per shot with tracks')
  return { ...film, shots }
}

/** A shot's attempt as `decide` takes it. */
export const attemptOf = (film: Film, shot: Shot) => {
  const { readings, tracks, lead } = (shot.moved ?? shot.tried)!
  const count = shot.frames[1] - shot.frames[0] + 1
  return { count, tau: readings!.tau ?? 0, tracks, lead, inputs: inputsOf(readings!, instantsOf(shot.frames[0], shot.first, shot.outputs, stepOf(film.fpsIn, film.fpsOut)), count) }
}
