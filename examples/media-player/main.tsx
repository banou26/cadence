import { useCallback, useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { MediaPlayer, inputToRemuxerInput, type RemuxerInput, type VideoLayer } from '@banou/media-player'
import { attachCadence, CADENCE_BUFFER_MS, type Cadence, type CadenceChecks, type CadenceDecision, type CadenceMode } from '@banou/cadence'
import workerUrl from '@banou/cadence/worker.js?no-inline&url'
import { decoderUrl, playerAssets } from './assets'
import { Checks } from './checks'
import './style.css'

type Trial = {
  video: HTMLVideoElement
  canvas: HTMLCanvasElement
  // The published alpha can predate the local package under test.
  cadence: Cadence & { setLongShots?: (enabled: boolean) => void }
  decoder?: string
  reason?: string
}

const modes = {
  auto: 'Keep the original drawing on flagged frames and interpolate the motion between them.',
  strict: 'Keep the whole shot original if any frame fails a check.',
  keep: 'Interpolate verified camera moves even when details move separately. This can show artifacts.',
  original: 'Watch the original video while analysis continues in the background.',
  custom: 'Choose which camera moves to check and how to handle failed frames.',
}

const bufferKey = 'cadence.playback-buffer-ms'
const bufferStep = 50
const savedBuffer = (): number => {
  try {
    const ms = Number(localStorage.getItem(bufferKey))
    if (ms >= CADENCE_BUFFER_MS.min && ms <= CADENCE_BUFFER_MS.max && ms % bufferStep === 0) return ms
  } catch { /* The player also works without website storage. */ }
  return CADENCE_BUFFER_MS.default
}

const Advanced = ({ ms, change, longShots, setLongShots }: {
  ms: number, change: (ms: number) => void, longShots: boolean, setLongShots?: (on: boolean) => void,
}) => {
  const frames = Math.ceil(ms * 60 / 1000)
  const mib = Math.round(frames * 1920 * 1080 * 4 / 1024 ** 2)
  return (
    <details className="advanced">
      <summary>Advanced</summary>
      <div className="buffer">
        <label htmlFor="buffer-ms">Playback buffer</label>
        <input id="buffer-ms" type="range" min={CADENCE_BUFFER_MS.min} max={CADENCE_BUFFER_MS.max}
          step={bufferStep} value={ms} aria-valuetext={`${ms} milliseconds`} aria-describedby="buffer-cost"
          onChange={(e) => change(e.currentTarget.valueAsNumber)} />
        <output htmlFor="buffer-ms">{ms} ms</output>
        <button type="button" disabled={ms === CADENCE_BUFFER_MS.default}
          onClick={() => change(CADENCE_BUFFER_MS.default)}>Reset</button>
      </div>
      <p id="buffer-cost">About {frames} frames ahead at 60 fps · {mib} MiB at 1080p (1×)</p>
      {setLongShots && <label className="long-shots">
        <input type="checkbox" checked={longShots} onChange={(e) => setLongShots(e.currentTarget.checked)} />
        Analyze shots longer than 15 seconds
      </label>}
    </details>
  )
}

const timestamp = (t: number) => Math.floor(t / 60) + ':' + String(Math.floor(t % 60)).padStart(2, '0')

const inBuffer = (v: HTMLVideoElement, start: number) => {
  for (let i = 0; i < v.buffered.length; i++) {
    if (v.buffered.start(i) <= start && start < v.buffered.end(i)) return true
  }
  return false
}

const originalReason = (shot: CadenceDecision) => {
  const why = shot.reason
  if (why === 'already playing') return 'Playback reached this shot before the checks finished.'
  if (why === 'not enough time') return 'Too little time to check this shot before playback.'
  if (why === 'skipped to keep up') return 'Left out to have the next scenes ready in time.'
  if (why === 'partial shot') return 'Cadence saw only a part of this shot.'
  if (why === 'long shot') return 'This shot exceeds the 360-frame limit.'
  if (why === 'short' || why === 'one frame') return 'This shot is too short to measure motion.'
  if (why.startsWith('layers')) {
    const share = why.match(/(\d+(?:\.\d+)?)% of the frame (holds still|moves on a track of its own)/)
    const motion = share ? `${share[1]}% of the picture ${share[2]}.` : 'Different parts of the picture move independently.'
    return `${motion} The independent motion check kept this shot original. Try a higher limit or Keep.`
  }
  if (why.startsWith('within ')) return 'Motion is too close to a decision threshold. ' + why
  if (why === 'bound' || why === 'stopped' || why === 'still') return 'No single camera move passed the motion checks.'
  if (why === 'repeated frame holds') return 'Every picture in this shot was flagged.'
  return why.replace(/^refused: /, '')
}

const shotDescription = (trial: Trial) => {
  const { video, cadence, reason } = trial
  const shots = cadence.decisions()
  const stats = cadence.stats()
  const time = video.currentTime
  const current = shots.find((s) => s.start <= time && time < s.end)
  const plan = current && cadence.plans().find((p) => p.start === current.start)
  const last = shots.at(-1)
  const describe = () => {
    if (reason) return 'The original player is handling playback.'
    if (video.ended) {
      if (stats.shown || stats.mode === 'original') return 'Playback finished.'
      if (shots.length === 1 && last && !last.converted) return originalReason(last)
      return 'Playback finished without a replacement frame. Short clips can finish before the checks.'
    }
    if (stats.mode === 'original') return 'Original mode is selected. Checks continue while this tab is visible.'
    if (video.seeking) return 'Waiting for the player to finish seeking.'
    if (plan) {
      const held = plan.heldOutputs.length
      const state = video.paused ? 'Paused. ' : stats.visible ? '' : 'Waiting for a checked frame. '
      return `Selected shot · ${state}${held} of ${plan.outputs} planned frames stay original under these checks.`
    }
    return current ? originalReason(current) : 'Cadence needs a complete shot to make a decision. Pausing lets the checks catch up.'
  }
  return { current, last, description: describe() }
}

const Details = ({ trial, current, last, description }: { trial: Trial } & ReturnType<typeof shotDescription>) => {
  const stats = trial.cadence.stats()
  const quality = trial.video.getVideoPlaybackQuality?.()
  return (
    <details className="details">
      <summary>Playback details</summary>
      <p>{current && !trial.reason ? 'Current checks · ' + current.reason : description}
        {current?.independentPercent !== undefined && ` · Independent motion ${current.independentPercent.toFixed(2)}%`}</p>
      <dl>
        <div><dt>Last shot checked to</dt><dd>{last ? timestamp(last.end) : 'Pending'}</dd></div>
        <div><dt>Frames received</dt><dd>{stats.received.toLocaleString()}</dd></div>
        <div><dt>Frames expired</dt><dd>{stats.expired.toLocaleString()}</dd></div>
        <div><dt>Source frames dropped</dt><dd>{quality
          ? quality.droppedVideoFrames.toLocaleString() + ' / ' + quality.totalVideoFrames.toLocaleString() : 'Unavailable'}</dd></div>
      </dl>
    </details>
  )
}

const Activity = ({ trial }: { trial: Trial }) => {
  const [, tick] = useState(0)
  useEffect(() => {
    const refresh = () => tick((i) => i + 1)
    const timer = setInterval(refresh, 200)
    const visibility = new MutationObserver(refresh)
    visibility.observe(trial.canvas, { attributeFilter: ['hidden'] })
    return () => { clearInterval(timer); visibility.disconnect() }
  }, [trial])
  const { video, cadence, decoder, reason } = trial
  const decision = shotDescription(trial)
  const { current, description } = decision
  const stats = cadence.stats()
  const left = video.currentTime - 15
  const visible = cadence.decisions().filter((s) => s.end > left && s.start < left + 45)
  const plans = cadence.plans()
  const jump = plans.map((p) => ({ start: p.start, at: Math.max(0, p.start - 3) }))
    .filter((p) => inBuffer(video, p.at) && inBuffer(video, p.start))
  const previous = jump.findLast((p) => p.start < video.currentTime - 0.15)
  const next = jump.find((p) => p.at > video.currentTime + 0.15)
  const go = (at: number) => { if (inBuffer(video, at)) video.currentTime = at }
  const note = reason ?? (decoder ? `WebGPU analysis · ${decoder} decoder` : 'Waiting for buffered video')
  return (
    <section className="activity" aria-label="Live analysis">
      <div className="summary">
        <span className={stats.visible ? 'showing' : ''}>{stats.visible ? 'Cadence on screen' : 'Original on screen'}</span>
        <span>{note}</span>
      </div>
      <p className="shot-reason">
        {current && !reason && !video.seeking && !video.ended && <span>{timestamp(current.start)} to {timestamp(current.end)} · </span>}
        {description}
      </p>
      <div className="timeline" aria-hidden="true">
        {visible.map((s) => <i key={s.start} className={s.converted ? 'approved' : ''}
          style={{ left: (s.start - left) / 45 * 100 + '%', width: (s.end - s.start) / 45 * 100 + '%' }} />)}
      </div>
      <div className="scale"><span>15s ago</span><span>Now</span><span>30s ahead</span></div>
      <dl>
        {[
          ['Shots checked', stats.shots], ['Selected in buffer', plans.length],
          ['Frames shown', stats.shown], ['Held in buffer', plans.reduce((n, p) => n + p.heldOutputs.length, 0)],
        ].map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value?.toLocaleString()}</dd></div>)}
      </dl>
      <div className="navigation">
        <p className="caption">Green marks shots selected by these checks. Grey marks the original video.</p>
        <div>
          <button type="button" disabled={!previous} onClick={() => previous && go(previous.at)}>
            Replay shot{previous && ' · ' + timestamp(previous.start)}
          </button>
          <button type="button" disabled={!next} onClick={() => next && go(next.at)}>
            Next shot{next && ' · ' + timestamp(next.start)}
          </button>
        </div>
      </div>
      <Details trial={trial} {...decision} />
    </section>
  )
}

const Playback = ({ source }: { source: RemuxerInput }) => {
  const [trial, setTrial] = useState<Trial>()
  const [error, setError] = useState('')
  const [mode, setMode] = useState<keyof typeof modes>('auto')
  const [options, setOptions] = useState<CadenceChecks>({})
  const [bufferMs, setBufferMs] = useState(savedBuffer)
  const [longShots, setLongShots] = useState(true)
  const long = useRef(longShots)
  const buffer = useRef(bufferMs)
  const current = useRef<CadenceMode>('auto')
  const layer = useCallback<VideoLayer>(({ video, canvas }) => {
    const settings = { mode: current.current, bufferMs: buffer.current, longShots: long.current }
    const state: Trial = {
      video, canvas,
      cadence: attachCadence({
        video, canvas, workerUrl, decoderUrl, ...settings,
        onEvent(event) {
          if (event.type === 'ready') {
            state.decoder = event.decoder === 'wasm' ? 'WebAssembly' : 'WebCodecs'
            state.reason = undefined
          }
          if (event.type === 'original') state.reason = event.reason
        },
      }),
    }
    setTrial(state)
    return {
      bufferedEnd: true,
      onOutput(output) {
        if (output.type === 'run') state.decoder = state.reason = undefined
        state.cadence.onOutput(output)
      },
      destroy: state.cadence.destroy,
    }
  }, [])
  const change = (next: keyof typeof modes, custom = options) => {
    current.current = next === 'custom' ? custom : next
    trial?.cadence.setMode(current.current)
    setOptions(custom)
    setMode(next)
  }
  const resize = (ms: number) => {
    buffer.current = ms
    trial?.cadence.setBufferMs(ms)
    setBufferMs(ms)
    try { localStorage.setItem(bufferKey, String(ms)) } catch { /* Session only. */ }
  }
  const setSections = trial?.cadence.setLongShots
  const changeSections = setSections && ((on: boolean) => {
    long.current = on
    setSections(on)
    setLongShots(on)
  })
  return (
    <>
      <div className="screen">
        <MediaPlayer {...playerAssets} read={source.read} size={source.length} videoLayer={layer}
          shortcuts="player" thumbnailsEnabled={false} normalizeVolume={false}
          onPlaybackError={(e) => setError(e instanceof Error ? e.message : String(e))} />
      </div>
      {error && <p role="alert">{error}</p>}
      <div className="settings">
        <div>
          <h2 title={source.name}>{source.name}</h2>
          <p>{modes[mode]}</p>
        </div>
        <div role="group" aria-label="Display mode">
          {(['auto', 'strict', 'keep', 'original', 'custom'] as const).map((m) => (
            <button key={m} type="button" aria-pressed={m === mode} onClick={() => change(m)}>
              {m[0]!.toUpperCase() + m.slice(1)}
            </button>
          ))}
        </div>
      </div>
      {mode === 'custom' && <Checks options={options} change={(value) => change('custom', value)} />}
      <Advanced ms={bufferMs} change={resize} longShots={longShots} setLongShots={changeSections} />
      {trial && <Activity trial={trial} />}
    </>
  )
}

const App = () => {
  const picker = useRef<HTMLInputElement>(null)
  const revision = useRef(0)
  const [file, setFile] = useState<{ id: number, source: RemuxerInput }>()
  const [error, setError] = useState('')
  const choose = () => picker.current?.click()
  const open = async (blob?: File) => {
    if (!blob) return
    const id = ++revision.current
    setError('')
    try {
      if (!blob.size) throw new Error('This file is empty.')
      const source = await inputToRemuxerInput({ blob })
      if (revision.current === id) setFile({ id, source })
    } catch (e) {
      if (revision.current === id) setError(e instanceof Error ? e.message : String(e))
    }
  }
  return (
    <main onDragOver={(e) => e.preventDefault()} onDrop={(e) => {
      e.preventDefault()
      void open(e.dataTransfer.files[0])
    }}>
      <input hidden ref={picker} type="file" accept="video/*,.mkv,.mp4" onChange={(e) => {
        void open(e.target.files?.[0])
        e.target.value = ''
      }} />
      <header>
        <h1><span className="mark" aria-hidden="true"><i /><i /><i /><i /><i /></span>Cadence</h1>
        {file ? <button className="open" onClick={choose}>Open another video</button> : <span>Live player</span>}
      </header>
      {error && <p role="alert">{error}</p>}
      {file ? <Playback source={file.source} key={file.id} /> : (
        <section className="screen empty">
          <div className="reel" aria-hidden="true"><i /><i /><i /><i /><i /></div>
          <h2>Drop a video here</h2>
          <p>Cadence checks motion locally as the video plays.</p>
          <button className="open" onClick={choose}>Choose a file</button>
          <small>SDR · 23.976 or 24 fps · H.264{decoderUrl && ' or HEVC'}</small>
        </section>
      )}
    </main>
  )
}

createRoot(document.getElementById('app')!).render(<App />)
