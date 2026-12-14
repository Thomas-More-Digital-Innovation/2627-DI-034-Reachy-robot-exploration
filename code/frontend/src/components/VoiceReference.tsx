import { useEffect, useRef, useState } from 'react'
import {
  deleteVoiceReference,
  getVoiceReference,
  uploadVoiceReference,
  type VoiceReferenceInfo,
} from '../api/client'

export const READ_ALOUD_TEXT =
  'Goeiemorgen allemaal. Vandaag werken we verder aan ons project. Eerst starten we de server met ' +
  'Docker, daarna openen we de code in Visual Studio Code. Als alles werkt, maak je een pull request ' +
  'op GitHub, zodat een collega je wijzigingen kan nakijken. Vergeet niet: een goede commit message ' +
  'legt uit wat je veranderd hebt, en waarom. Heb je vragen over React, Proxmox of de REST API? ' +
  'Steek dan gerust je hand op, dan bekijken we het samen.'

const MAX_SECONDS = 45
const MIN_SECONDS = 20

/** Record ~30 s of the teacher's voice in the browser; stored locally as the cloning reference. */
export function VoiceReference() {
  const [info, setInfo] = useState<VoiceReferenceInfo | null>(null)
  const [recording, setRecording] = useState(false)
  const [seconds, setSeconds] = useState(0)
  const [take, setTake] = useState<{ blob: Blob; url: string; seconds: number } | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [refVersion, setRefVersion] = useState(0)
  const recorderRef = useRef<MediaRecorder | null>(null)
  const timerRef = useRef<number | null>(null)

  useEffect(() => {
    getVoiceReference()
      .then(setInfo)
      .catch(() => setInfo(null))
    return () => {
      if (timerRef.current !== null) window.clearInterval(timerRef.current)
      recorderRef.current?.stream.getTracks().forEach((t) => t.stop())
    }
  }, [])

  const start = async () => {
    setError(null)
    try {
      // raw voice: no browser processing, so the clone hears the real voice
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      })
      const rec = new MediaRecorder(stream)
      const chunks: Blob[] = []
      const t0 = Date.now()
      rec.ondataavailable = (e) => chunks.push(e.data)
      rec.onstop = () => {
        stream.getTracks().forEach((t) => t.stop())
        if (timerRef.current !== null) window.clearInterval(timerRef.current)
        const blob = new Blob(chunks, { type: rec.mimeType || 'audio/webm' })
        setTake({ blob, url: URL.createObjectURL(blob), seconds: (Date.now() - t0) / 1000 })
        setRecording(false)
      }
      recorderRef.current = rec
      rec.start()
      setSeconds(0)
      setTake(null)
      setRecording(true)
      timerRef.current = window.setInterval(() => {
        const s = (Date.now() - t0) / 1000
        setSeconds(s)
        if (s >= MAX_SECONDS) rec.stop()
      }, 200)
    } catch (e) {
      setError(e instanceof Error ? `microphone: ${e.message}` : 'microphone not available')
    }
  }

  const stop = () => recorderRef.current?.stop()

  const save = async () => {
    if (!take) return
    setBusy(true)
    setError(null)
    try {
      setInfo(await uploadVoiceReference(take.blob))
      setTake(null)
      setRefVersion((v) => v + 1)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'upload failed')
    } finally {
      setBusy(false)
    }
  }

  const remove = async () => {
    setBusy(true)
    try {
      setInfo(await deleteVoiceReference())
    } catch (e) {
      setError(e instanceof Error ? e.message : 'delete failed')
    } finally {
      setBusy(false)
    }
  }

  return (
    <details className="voice-reference">
      <summary>
        My voice{' '}
        <span className="voice-reference-status">
          {info?.exists ? `recorded (${info.duration_s} s, ${info.updated ?? ''})` : 'not recorded'}
        </span>
      </summary>
      <p className="voice-reference-help">
        Read this text aloud in your normal teaching voice (about 30 s, at least {MIN_SECONDS} s). The
        recording is only stored on this computer and is used so Reachy can speak in your voice.
      </p>
      <blockquote className="voice-reference-text">{READ_ALOUD_TEXT}</blockquote>
      <div className="voice-reference-controls">
        {!recording ? (
          <button type="button" className="btn" onClick={() => void start()} disabled={busy}>
            ● Record
          </button>
        ) : (
          <button type="button" className="btn btn-danger" onClick={stop}>
            ■ Stop ({seconds.toFixed(0)} s)
          </button>
        )}
        {take && (
          <>
            <audio controls src={take.url} aria-label="New recording" />
            <button
              type="button"
              className="btn"
              onClick={() => void save()}
              disabled={busy || take.seconds < MIN_SECONDS}
              title={take.seconds < MIN_SECONDS ? `Record at least ${MIN_SECONDS} s` : undefined}
            >
              Use this recording
            </button>
          </>
        )}
        {info?.exists && !take && (
          <>
            <audio controls src={`/api/voice/reference.wav?v=${refVersion}`} aria-label="Saved recording" />
            <button type="button" className="btn btn-sm" onClick={() => void remove()} disabled={busy}>
              Delete
            </button>
          </>
        )}
      </div>
      {error && <p className="voice-error">{error}</p>}
    </details>
  )
}
