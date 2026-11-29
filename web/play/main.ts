import type { In, Out } from '../src/play/worker.ts'

import recordEp from '../tests/golden/record-ep.json?raw'
import recordYs from '../tests/golden/record-ys.json?raw'

// The owner's page (play1): the viewer's file chosen or dropped, its record found by the file's name, the canvas handed
// to the player's worker, and the controls. The main thread does nothing else: every picture is made and drawn by the
// worker at its own refreshes.

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T
const drop = $<HTMLDivElement>('drop'), input = $<HTMLInputElement>('file'), say = $<HTMLSpanElement>('say')
const toggle = $<HTMLButtonElement>('toggle'), bar = $<HTMLInputElement>('seek'), time = $<HTMLSpanElement>('time'), numbers = $<HTMLDivElement>('numbers')
const known = [recordEp, recordYs]
const power = new URLSearchParams(location.search).get('power') === 'low-power' ? 'low-power' : 'default'

let worker: Worker | undefined
let duration = 1, playing = false, dragging = false, restarts = 0

const clockText = (ms: number) => {
  const s = Math.floor(ms / 1000)
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
}

const send = (m: In, transfer: Transferable[] = []) => worker?.postMessage(m, transfer)

const start = async (files: File[]) => {
  const video = files.find((f) => !f.name.endsWith('.json'))
  if (!video) return void (say.textContent = 'No video file among those given.')
  const given = await Promise.all(files.filter((f) => f.name.endsWith('.json')).map((f) => f.text()))
  const record = [...given, ...known].find((r) => (JSON.parse(r) as { media?: { name?: string } }).media?.name === video.name)
  if (!record) return void (say.textContent = `No record for "${video.name}": drop its record .json together with it.`)
  drop.hidden = true
  $<HTMLDivElement>('player').hidden = false
  // a file given again: the player before is ended, and a canvas handed to a worker once is replaced by a new one
  worker?.terminate()
  playing = false
  toggle.textContent = 'Play'
  bar.value = '0'
  bar.disabled = true
  const old = $<HTMLCanvasElement>('canvas'), fresh = old.cloneNode() as HTMLCanvasElement
  old.replaceWith(fresh)
  const canvas = fresh.transferControlToOffscreen()
  worker = new Worker(new URL('../src/play/worker-entry.ts', import.meta.url), { type: 'module' })
  worker.onmessage = (event: MessageEvent<Out>) => {
    const m = event.data
    if (m.type === 'progress') numbers.textContent = `reading the file: ${Math.round(m.done * 100)}%`
    if (m.type === 'opened') {
      duration = m.duration
      bar.max = String(duration)
      bar.disabled = false
      numbers.textContent = 'ready'
    }
    if (m.type === 'error') numbers.textContent = `error: ${m.message}`
    if (m.type === 'lost') {
      restarts++
      // the canvas died with the GPU process: the worker draws on a new one
      const old = $<HTMLCanvasElement>('canvas'), again = old.cloneNode() as HTMLCanvasElement
      old.replaceWith(again)
      const offscreen = again.transferControlToOffscreen()
      send({ type: 'canvas', canvas: offscreen }, [offscreen])
    }
    if (m.type === 'stats') {
      const s = m.stats, tt = s.totals
      if (!dragging) bar.value = String(s.media)
      time.textContent = `${clockText(s.media)} / ${clockText(duration)}`
      numbers.textContent = `${s.buffering ? 'buffering - ' : ''}outputs shown ${tt.shown} of ${s.due}, late ${tt.late} (latest ${Math.round(tt.latest)} ms), ` +
        `shots converted ${s.converted.length}, fallen back ${s.fellBack.length}${s.fellBack.length ? ` (${s.fellBack.map((f) => `${f.shot}: ${f.why}`).join(', ')})` : ''}, ` +
        `unreadable ${tt.unreadable}, loop ${s.loop} ms of 41.7 (${Math.round(s.share * 100)}%)${restarts ? `, GPU lost and started again ${restarts}` : ''}`
    }
  }
  send({ type: 'open', file: video, record, canvas, power, every: 250 }, [canvas])
}

input.onchange = () => void start([...(input.files ?? [])])
// a file dropped anywhere on the page is taken (the browser would otherwise open it in place of the page)
document.ondragover = (e) => { e.preventDefault(); drop.classList.add('over') }
document.ondragleave = () => drop.classList.remove('over')
document.ondrop = (e) => {
  e.preventDefault()
  drop.classList.remove('over')
  void start([...(e.dataTransfer?.files ?? [])])
}
const flip = () => {
  playing = !playing
  send({ type: playing ? 'play' : 'pause' })
  toggle.textContent = playing ? 'Pause' : 'Play'
}
toggle.onclick = flip
document.onkeydown = (e) => { if (e.code === 'Space' && worker) { e.preventDefault(); flip() } }
bar.oninput = () => { dragging = true }
bar.onchange = () => {
  dragging = false
  send({ type: 'seek', ms: Number(bar.value) })
}
