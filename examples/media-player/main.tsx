import { useCallback, useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { MediaPlayer, inputToRemuxerInput, type RemuxerInput, type VideoLayer } from '@banou/media-player'
import { attachCadence, type Cadence, type CadenceEvent, type CadenceMode } from '@banou/cadence'
import workerUrl from '@banou/cadence/worker.js?no-inline&url'
import { decoderUrl, playerAssets } from './assets'
import './style.css'

type Decision = Extract<CadenceEvent, { type: 'shot' }>
type Trial = {
  video: HTMLVideoElement
  canvas: HTMLCanvasElement
  cadence: Cadence
  shots: Decision[]
  decoder?: string
  reason?: string
}

const modes = {
  auto: 'Show the original picture whenever an individual frame fails a check.',
  strict: 'Keep the whole shot original if any frame fails a check.',
  original: 'Watch the original video while analysis continues in the background.',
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
  const { video, cadence, decoder, reason, shots } = trial
  const stats = cadence.stats()
  const left = video.currentTime - 15
  const visible = shots.filter((s) => s.end > left && s.start < left + 45)
  const note = reason ?? (decoder ? decoder + ' · Live analysis' : 'Waiting for buffered video')
  return (
    <section className="activity" aria-label="Live analysis">
      <div className="summary">
        <span className={stats.visible ? 'showing' : ''}>{stats.visible ? 'Cadence on screen' : 'Original on screen'}</span>
        <span>{note}</span>
      </div>
      <div className="timeline" aria-hidden="true">
        {visible.map((s) => <i key={s.start} className={s.converted ? 'approved' : ''}
          style={{ left: (s.start - left) / 45 * 100 + '%', width: (s.end - s.start) / 45 * 100 + '%' }} />)}
      </div>
      <div className="scale"><span>15s ago</span><span>Now</span><span>30s ahead</span></div>
      <dl>
        {[
          ['Shots checked', stats.shots], ['Shots approved', stats.approved],
          ['Frames shown', stats.shown], ['Frames held', stats.held],
        ].map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value?.toLocaleString()}</dd></div>)}
      </dl>
      <p className="caption">Green marks approved shots. Grey marks shots kept original. The player keeps the original picture until a checked frame is ready.</p>
    </section>
  )
}

const Playback = ({ source }: { source: RemuxerInput }) => {
  const [trial, setTrial] = useState<Trial>()
  const [error, setError] = useState('')
  const [mode, setMode] = useState<CadenceMode>('auto')
  const current = useRef(mode)
  const layer = useCallback<VideoLayer>(({ video, canvas }) => {
    const state: Trial = {
      video, canvas, shots: [],
      cadence: attachCadence({
        video, canvas, workerUrl, decoderUrl, mode: current.current,
        onEvent(event) {
          if (event.type === 'ready') state.decoder = event.decoder === 'wasm' ? 'WebAssembly' : 'WebCodecs'
          if (event.type === 'original') state.reason = event.reason
          if (event.type === 'shot') {
            state.shots.push(event)
            if (state.shots.length > 512) state.shots.shift()
          }
        },
      }),
    }
    setTrial(state)
    return {
      onOutput(output) {
        if (output.type === 'run') {
          state.shots.length = 0
          state.decoder = state.reason = undefined
        }
        state.cadence.onOutput(output)
      },
      destroy: state.cadence.destroy,
    }
  }, [])
  const change = (next: CadenceMode) => {
    current.current = next
    trial?.cadence.setMode(next)
    setMode(next)
  }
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
          {(['auto', 'strict', 'original'] as const).map((m) => (
            <button key={m} type="button" aria-pressed={m === mode} onClick={() => change(m)}>
              {m[0]!.toUpperCase() + m.slice(1)}
            </button>
          ))}
        </div>
      </div>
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
          <small>1080p SDR · 23.976 or 24 fps · H.264{decoderUrl && ' or HEVC'}</small>
        </section>
      )}
    </main>
  )
}

createRoot(document.getElementById('app')!).render(<App />)
