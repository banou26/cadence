import type { In as AIn, Out as AOut } from '../src/analyse/worker.ts'
import type { Act, Check } from '../src/gate/policy.ts'
import type { Value, Values } from '../src/play/setting.ts'
import type { In, Out } from '../src/play/worker.ts'

import { chooseFiles, isRecordFile } from '../src/play/choose.ts'
import { CHECKS } from '../src/gate/policy.ts'
import { ACT_WORDS, CARRIED_SHOT, CHECK_WORDS, DEEP_WORDS, endedLine, exactLine, FALLBACK_WORDS, playLine, recordLine, sayOf, shadowAsked, webgpuMissing } from '../src/play/say.ts'
import { isValue, loaded, presetOf, stored, WORDS } from '../src/play/setting.ts'
import { soundFor } from '../src/play/speaker.ts'
import { parse } from '../src/record/index.ts'

import { library } from './library.ts'

// The owner's page (play1, sound1): the viewer's file chosen or dropped, its record found by the file's name, the canvas
// handed to the player's worker, the sound's output (src/play/speaker.ts: its context resumed by the click on Play, the
// browser's rule) and the controls. The main thread does nothing else: every picture is made and drawn by the worker at
// its own refreshes, and the worker feeds the sound's worklet itself. With no record given (ahead1), the tab makes its
// own: the analyst's worker (src/analyse) starts when the file is opened, reads ahead of the play head the page passes
// it twice a second, and each entry it posts goes to the player; slice 1 takes the verdicts of the stages not built yet
// from the reference's record of the file (the oracle, found by the file's name); it finds the shots' cuts itself, and
// the page draws them on the bar as it goes (wire1). A record .json dropped with the file is played as it is, and no
// analyst runs. A file with neither (no record, no oracle of its name) plays as the original, with its sound: the tab
// cannot judge a shot by itself yet.

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T
const drop = $<HTMLDivElement>('drop'), input = $<HTMLInputElement>('file'), say = $<HTMLSpanElement>('say')
const toggle = $<HTMLButtonElement>('toggle'), bar = $<HTMLInputElement>('seek'), time = $<HTMLSpanElement>('time'), numbers = $<HTMLDivElement>('numbers')
const mute = $<HTMLButtonElement>('mute'), volume = $<HTMLInputElement>('volume')
const params = new URLSearchParams(location.search)
const power = params.get('power') === 'low-power' ? 'low-power' : 'default'
// ?sink=none renders the sound to no device (the rig's runs of this page)
const sink = params.get('sink') === 'none' ? 'none' : undefined
// (wire2) ?shadow=1: the tab's own chains, tracks and order of the modes run beside the reference's record, which alone
// still decides what is converted; the line then counts the shots by the stage that ended them, the tab's and the
// reference's
const shadow = shadowAsked(location.search)
// (flags1 F3) the setting "Wrong frames": the page's own values, kept across loads (never a policy); ?setting=<value> sets
// the value for this load (the rig's runs) and is not kept
const KEY = 'cadence-setting'
const preference = () => { try { return localStorage.getItem(KEY) } catch { return null } }
let values: Values = loaded(preference())
const asked = params.get('setting')
if (isValue(asked)) values = { ...values, value: asked, ...presetOf(asked) }
const pick = $<HTMLSelectElement>('setting'), settingBox = $<HTMLLabelElement>('settingbox'), panel = $<HTMLDetailsElement>('each')
const deep = $<HTMLInputElement>('deep'), fallback = $<HTMLInputElement>('fallback')
$<HTMLSpanElement>('deepwords').textContent = DEEP_WORDS
$<HTMLSpanElement>('fallbackwords').textContent = FALLBACK_WORDS
const acts = Object.fromEntries(CHECKS.map((c) => {
  const label = document.createElement('label'), select = document.createElement('select')
  label.textContent = CHECK_WORDS[c]
  label.htmlFor = select.id = `act-${c}`
  for (const a of ['skip', 'keep', 'shot'] as const) select.append(new Option(c === 'carried' && a === 'shot' ? CARRIED_SHOT : ACT_WORDS[a], a))
  $<HTMLDivElement>('checks').append(label, select)
  return [c, select]
})) as Record<Check, HTMLSelectElement>

let worker: Worker | undefined
let analyst: Worker | undefined
let analysis: Extract<AOut, { type: 'stats' }>['stats'] | undefined
let analysisOff: string | undefined
let head = { ms: 0, playing: false, late: 0 }
setInterval(() => analyst?.postMessage({ type: 'head', ...head } satisfies AIn), 500)
let duration = 1, playing = false, dragging = false, atEnd = false, restarts = 0
let speaker: Awaited<ReturnType<typeof soundFor>>
let soundWhy: string | undefined
let muted = false
// a file played as the original, and why; the reference's cuts (the oracle's) and the frame's time, for the bar's ticks
let plainWhy: string | undefined
// the .json files given and not used, and why
let unused = ''
// whose decisions the film plays from, and the policy they were made under
let recordSays = ''
let refCuts: number[] = []
let frameMs = 1001 / 24

const clockText = (ms: number) => {
  const s = Math.floor(ms / 1000)
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
}

const send = (m: In, transfer: Transferable[] = []) => worker?.postMessage(m, transfer)

// the sound's lead on the picture: the sound's time less the due time of the output on the screen, at each refresh
const soundText = (s: Extract<Out, { type: 'stats' }>['stats']) => {
  const clock = s.sound?.clock as { sounding: boolean, underruns: number } | undefined
  if (!s.sound || s.sound.why || soundWhy) return `no sound: ${s.sound?.why ?? soundWhy ?? 'the file has none'}`
  if (!clock?.sounding) return `sound ${s.sound.codec}: waiting for Play`
  return `sound ${s.sound.codec} ${s.sound.rate / 1000} kHz leads the picture by ${s.lag.median} ms (99%: ${s.lag.p99}), underruns ${clock.underruns}`
}

let selection = 0
const start = async (files: File[]) => {
  const request = ++selection
  const given = await Promise.all(files.filter((f) => isRecordFile(f.name)).map(async (f) => ({ name: f.name, text: await f.text().catch(() => undefined) })))
  if (request !== selection) return
  // a record given wins and stops the analysis; else the analyst makes it, from the oracle of the file; else a known one;
  // neither: the original, every frame at its own time (the player makes a record that converts nothing)
  const choice = await chooseFiles(files, given, library)
  if (request !== selection) return
  if (choice.video === undefined) return void (say.textContent = choice.say)
  const video = files.find((f) => f.name === choice.video)!
  const { oracle, record, reference } = choice
  // no WebGPU here (Firefox on Linux by default), or no adapter: one plain sentence, and nothing started
  const missing = await webgpuMissing((navigator as { gpu?: GPU }).gpu, power)
  if (request !== selection) return
  if (missing) return void (say.textContent = missing)
  say.textContent = ''
  const filename = $<HTMLSpanElement>('filename')
  filename.textContent = filename.title = video.name
  unused = choice.unused.map((u) => `${u}; `).join('')
  plainWhy = choice.plain
  // (a record that cannot be read is said by the player's worker, in its sentence)
  try { recordSays = reference ? recordLine(reference, true) : record ? recordLine(parse(record), false) : '' } catch { recordSays = '' }
  refCuts = reference?.shots.map((x) => x.frames[0]) ?? []
  if (reference) frameMs = (1000 * reference.fpsIn[1]) / reference.fpsIn[0]
  drop.hidden = true
  $<HTMLDivElement>('player').hidden = false
  // a file given again: the player before is ended, and a canvas handed to a worker once is replaced by a new one
  worker?.terminate()
  analyst?.terminate()
  analyst = analysis = analysisOff = undefined
  settingBox.hidden = panel.hidden = true
  panel.open = false
  time.textContent = numbers.textContent = ''
  restarts = 0
  dragging = atEnd = false
  drawTicks([])
  head = { ms: 0, playing: false, late: 0 }
  void speaker?.close()
  speaker = undefined
  playing = false
  toggle.textContent = 'Play'
  bar.value = '0'
  bar.disabled = true
  const old = $<HTMLCanvasElement>('canvas'), fresh = old.cloneNode() as HTMLCanvasElement
  old.replaceWith(fresh)
  const canvas = fresh.transferControlToOffscreen()
  const current = new Worker(new URL('../src/play/worker-entry.ts', import.meta.url), { type: 'module' })
  worker = current
  current.onmessage = (event: MessageEvent<Out>) => {
    if (current !== worker) return
    const m = event.data
    // the file's index, read by the player: the analyst walks no index of its own
    if (m.type === 'index') {
      fresh.style.aspectRatio = String(m.index.aspect ?? m.index.width / m.index.height)
      analyst?.postMessage({ type: 'index', index: m.index } satisfies AIn)
    }
    if (m.type === 'progress') numbers.textContent = `reading the file: ${Math.round(m.done * 100)}%`
    if (m.type === 'opened') {
      duration = m.duration
      bar.max = String(duration)
      bar.disabled = false
      numbers.textContent = 'ready'
      soundWhy = m.sound ? m.sound.why : 'the file has no sound'
      // the setting's choices for this record (none for a file with no record: it plays as the original)
      settingBox.hidden = !m.choices.length
      pick.replaceChildren(...m.choices.map((v) => new Option(WORDS[v], v)))
      pick.value = m.value
      panel.hidden = !m.choices.includes('each')
      showPanel()
      // A worklet can finish loading after another file has replaced this worker.
      const post = (message: In, transfer?: Transferable[]) => { if (current === worker) send(message, transfer) }
      void soundFor(post, m.sound, { volume: Number(volume.value), sink }).then((s) => {
        if (current !== worker) return void s?.close()
        speaker = s
        speaker?.volume(Number(volume.value))
        speaker?.mute(muted)
        // with the person's activation from an earlier click the context runs from the start: held until Play (band1)
        if (playing) void speaker?.resume()
        else void speaker?.suspend()
      }, (error: unknown) => { if (current === worker) soundWhy = String(error) })
    }
    if (m.type === 'error') {
      // what went wrong, in one plain sentence; the workers are ended (nothing more comes from them)
      worker?.terminate()
      analyst?.terminate()
      worker = analyst = undefined
      void speaker?.close()
      speaker = undefined
      numbers.textContent = sayOf(m.message, video.name)
      // and the page usable again (follow1): the chooser shown with the sentence, for another file
      say.textContent = numbers.textContent
      $<HTMLDivElement>('player').hidden = true
      drop.hidden = false
    }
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
      // the film's end (band1): paused there, the button says Play again, and the time goes no further than its length
      // (the player's clock runs on after its last picture)
      const ended = s.ended && s.media >= duration
      if (ended && !atEnd && playing && s.playing) flip()
      atEnd = ended
      const media = Math.min(s.media, duration)
      head = { ms: media, playing: s.playing && playing, late: s.lateAll }
      if (!dragging) bar.value = String(media)
      time.textContent = `${clockText(media)} / ${clockText(duration)}`
      // ahead2: an output due between two refreshes is no picture lost: its picture was on the screen (a source frame
      // lasts two or three outputs), or the display, refreshing slower than the outputs come, passed it
      // the setting and its numbers for the whole record first, then the play's own numbers from the last switch
      numbers.textContent = `${s.setting ? `${s.setting}; ` : ''}${s.buffering ? 'buffering - ' : ''}outputs due ${s.due}: on the screen ${tt.shown + tt.between} (${tt.between} between refreshes), ` +
        `passed by the display ${tt.passed} (it refreshes ${Math.round(s.refresh.hz)} times a second), late ${tt.late} (latest ${Math.round(tt.latest)} ms), ` +
        `${playLine(s)}, ` +
        `unreadable ${tt.unreadable}, loop ${s.loop} ms of 41.7 (${Math.round(s.share * 100)}%)${restarts ? `, GPU lost and started again ${restarts}` : ''}; ` +
        `${unused}${recordSays}${plainWhy ? `${plainWhy}; ` : analysisText(oracle !== undefined)}${soundText(s)}`
    }
  }
  // the player tells the analyst itself when to hold, on a channel between the two workers (src/analyse/yield.ts)
  const channel = oracle ? new MessageChannel() : undefined
  if (channel) send({ type: 'yield', port: channel.port1 }, [channel.port1])
  send({ type: 'open', file: video, record, canvas, power, every: 250, hold: oracle !== undefined, values }, [canvas])
  if (oracle && channel) {
    analyst = new Worker(new URL('../src/analyse/worker-entry.ts', import.meta.url), { type: 'module' })
    analyst.postMessage({ type: 'yield', port: channel.port2 } satisfies AIn, [channel.port2])
    analyst.onmessage = (event: MessageEvent<AOut>) => {
      if (current !== worker) return
      const m = event.data
      if (m.type === 'entry') send({ type: 'entry', shot: m.shot })
      // the store has answered, its entries sent: the player may make its first pictures
      if (m.type === 'opened' || m.type === 'error') send({ type: 'known' })
      if (m.type === 'stats') {
        analysis = m.stats
        drawTicks(m.stats.cuts)
      }
      if (m.type === 'ended') analysisOff = endedLine(m.why)
      if (m.type === 'error') analysisOff = `analysis: off, it stopped (${m.message.split('\n')[0]}): the film plays on at its own timing`
    }
    analyst.postMessage({ type: 'open', file: video, oracle, power, head: { ms: 0, playing: false }, index: true, ...(shadow && { shadow: true }) } satisfies AIn)
  }
}

// the analysis: its lead on the play head and the share of the file analysed, or why it is off; the cuts it found, against
// the reference's over the frames it read
const analysisText = (on: boolean) => {
  if (analysisOff) return `${analysisOff}; `
  if (!analysis) return on ? 'analysis: starting; ' : ''
  const c = analysis.against
  return `analysis: ${analysis.lead.toFixed(1)} s ahead, ${(analysis.share * 100).toFixed(1)}% of the file${analysis.paused ? ' (paused: the player was late)' : ''}; ` +
    `cuts found ${c.found}: of the reference's ${c.reference} in the frames read, ${c.both} found, ${c.missed} missed, ${c.added} more; ` +
    // link3: a card that fails the arithmetic check, or cannot run it, keeps its analysis; only the tab's own linking
    // stays off
    exactLine(analysis.exact) + shadowLine(analysis.shadow)
}

/** The shadow's shots by the stage that ended them, the tab's against the reference's of the same shots. */
const shadowLine = (s: { why: string, shots: number, stages: Record<string, number>, reference: Record<string, number>, same: number }) => {
  if (s.why === 'off') return ''
  if (s.why !== 'on') return ` own analysis: off (${s.why});`
  const of = (r: Record<string, number>) => ['moved', 'layers', 'under', 'slow', 'none', 'long', 'behind', 'left', 'unreadable', 'failed'].filter((k) => r[k]).map((k) => `${k} ${r[k]}`).join(', ') || 'none yet'
  return ` own analysis (shadow, converts nothing): ${s.shots} shots: ${of(s.stages)}; the reference's of the same shots: ${of(s.reference)}, ${s.same} the same;`
}

// the cuts on the bar, as the analyst finds them (wire1): its own under the bar, the reference's above them, dimmer
const ticks = $<HTMLCanvasElement>('ticks')
const drawTicks = (cuts: number[]) => {
  const w = ticks.clientWidth, h = ticks.clientHeight
  if (ticks.width !== w || ticks.height !== h) { ticks.width = w; ticks.height = h }
  const c = ticks.getContext('2d')!
  c.clearRect(0, 0, w, h)
  const x = (f: number) => Math.round(((f * frameMs) / duration) * (w - 1)) + 0.5
  c.strokeStyle = '#666'
  c.beginPath()
  for (const f of refCuts) { c.moveTo(x(f), 0); c.lineTo(x(f), h / 2 - 1) }
  c.stroke()
  c.strokeStyle = '#ddd'
  c.beginPath()
  for (const f of cuts) { c.moveTo(x(f), h / 2 + 1); c.lineTo(x(f), h) }
  c.stroke()
}

// the rig's runs read the analyst's last numbers here (its seeks, its counts): nothing on the page uses it
;(globalThis as { cadencePage?: unknown }).cadencePage = { analysis: () => analysis, plan: () => planOf() }

$<HTMLButtonElement>('open').onclick = () => input.click()
const chosen = () => {
  const files = [...(input.files ?? [])]
  input.value = ''
  if (files.length) void start(files)
}
input.onchange = chosen
// a file chosen before this script ran (a cold dev server takes seconds to hand it over) fired its change with no one
// listening: it is taken now (wire1; the lead's click test met a page that said nothing for ever)
if (input.files?.length) chosen()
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
  toggle.textContent = playing ? 'Pause' : 'Play'
  if (!playing) {
    send({ type: 'pause' })
    return
  }
  // the context resumed in the click itself (the browser's rule)
  void speaker?.resume()
  if (atEnd) send({ type: 'seek', ms: 0 })
  send({ type: 'play' })
}
toggle.onclick = flip
document.onkeydown = (e) => {
  if (!worker || e.code !== 'Space' || e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return
  if (e.target instanceof Element && e.target.closest('input:not([type=range]), select, button, summary')) return
  e.preventDefault()
  if (!e.repeat) flip()
}
bar.oninput = () => { dragging = true }
volume.oninput = () => speaker?.volume(Number(volume.value))
mute.onclick = () => {
  muted = !muted
  speaker?.mute(muted)
  mute.textContent = muted ? 'Unmute' : 'Mute'
  mute.setAttribute('aria-pressed', String(muted))
}
bar.onchange = () => {
  dragging = atEnd = false
  send({ type: 'seek', ms: Number(bar.value) })
}

// the panel shows the values' acts, depth and fallback (a preset's once it is chosen)
const showPanel = () => {
  for (const c of CHECKS) acts[c].value = values.acts[c]
  deep.value = String(values.deep)
  fallback.checked = values.fallback
}
// a change kept across loads and posted to the player, which decides every shot again and seeks to the play head
const keep = () => {
  try { localStorage.setItem(KEY, stored(values)) } catch { /* The value holds for this load. */ }
  send({ type: 'setting', values })
}
pick.onchange = () => {
  const value = pick.value as Value
  values = { ...values, value, ...presetOf(value) }
  if (value === 'each') panel.open = true
  showPanel()
  keep()
}
// touching the panel makes the value its own
const touched = () => {
  const d = deep.valueAsNumber
  if (!Number.isInteger(d) || !deep.validity.valid) {
    deep.value = String(values.deep)
    return
  }
  values = {
    value: 'each', acts: Object.fromEntries(CHECKS.map((c) => [c, acts[c].value as Act])) as Record<Check, Act>,
    deep: d, fallback: fallback.checked,
  }
  deep.value = String(values.deep)
  pick.value = 'each'
  keep()
}
for (const c of CHECKS) acts[c].onchange = touched
deep.onchange = touched
fallback.onchange = touched
// the rig's runs read the shots as they play (each shot's first frame, wants, kind, held outputs)
let plans = 0
const planOf = () => new Promise<unknown>((resolve) => {
  const id = ++plans
  const w = worker
  if (!w) return resolve(undefined)
  const on = (event: MessageEvent<Out>) => {
    if (event.data.type === 'plan' && event.data.id === id) { w.removeEventListener('message', on); resolve(event.data.plan) }
  }
  w.addEventListener('message', on)
  send({ type: 'plan', id })
})
