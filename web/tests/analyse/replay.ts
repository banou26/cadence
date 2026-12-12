import type { Record } from '../../src/record/index.ts'

/** Select complete attempts for the tab's gate. A record of tracks alone still has no readings to count. */
export const replayInput = (original: Record, starts?: number[]): Record => {
  const shots = original.shots.filter((s) => (s.tried || s.moved) && (!starts || starts.includes(s.frames[0])))
  if (!shots.length || (starts && shots.length !== starts.length)) throw new Error('give one start per shot with tracks')
  return { ...original, version: 2, shots, ...(original.attempts !== undefined && { attempts: shots.length }) }
}
