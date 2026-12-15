import {
  type FormEvent,
  type PointerEvent,
  useEffect,
  useId,
  useRef,
  useState,
} from 'react'
import { VolumeSlider } from './VolumeSlider'
import { VoiceReference } from './VoiceReference'
import type { TurnMetrics, VoiceState } from '../api/types'
import type { StateWsSubscribe } from '../api/useRobotState'
import { useVoice } from '../api/useVoice'

export interface VoicePanelProps {
  subscribe: StateWsSubscribe
}

const PTT_LABELS: Record<VoiceState, string> = {
  idle: 'Hold to talk (Space)',
  listening: 'Listening… release to send',
  thinking: 'Thinking…',
  speaking: 'Speaking… press to interrupt',
}

function isEditableTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) {
    return false
  }
  const tag = target.tagName
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') {
    return true
  }
  return target.isContentEditable
}

function formatDurationMs(ms: number): string {
  if (ms >= 1000) {
    return `${(ms / 1000).toFixed(1)} s`
  }
  return `${Math.round(ms)} ms`
}

function formatTurnMetrics(metrics: TurnMetrics): string | null {
  const parts: string[] = []
  if (metrics.stt_ms !== null) {
    parts.push(`STT ${formatDurationMs(metrics.stt_ms)}`)
  }
  if (metrics.llm_first_token_ms !== null) {
    parts.push(`LLM ${formatDurationMs(metrics.llm_first_token_ms)}`)
  }
  if (metrics.first_audio_ms !== null) {
    parts.push(`first audio ${formatDurationMs(metrics.first_audio_ms)}`)
  }
  if (metrics.total_ms !== null) {
    parts.push(`total ${formatDurationMs(metrics.total_ms)}`)
  }
  return parts.length > 0 ? parts.join(' · ') : null
}

function extractEndpointHost(endpoint: string | null): string | undefined {
  if (!endpoint) {
    return undefined
  }
  const trimmed = endpoint.trim()
  if (trimmed.length === 0) {
    return undefined
  }
  try {
    return new URL(trimmed).host || trimmed
  } catch {
    return trimmed
  }
}

export function VoicePanel({ subscribe }: VoicePanelProps) {
  const {
    available,
    voiceState,
    voiceReady,
    listening,
    userSpeaking,
    transcript,
    metricsByTurn,
    error,
    startPtt,
    stopPtt,
    cancel,
    say,
    reset,
    setListening,
  } = useVoice(subscribe)

  const handsFreeId = useId()

  const [sayText, setSayText] = useState('')
  const [sayPending, setSayPending] = useState(false)
  const holdSourceRef = useRef<'pointer' | 'keyboard' | null>(null)
  const transcriptRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    const el = transcriptRef.current
    if (el) {
      el.scrollTop = el.scrollHeight
    }
  }, [transcript, metricsByTurn])

  useEffect(() => {
    if (!available) {
      holdSourceRef.current = null
      return
    }

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.code !== 'Space' && event.key !== ' ') {
        return
      }
      if (event.ctrlKey || event.metaKey || event.altKey) {
        return
      }
      if (
        isEditableTarget(event.target) ||
        isEditableTarget(document.activeElement)
      ) {
        return
      }
      event.preventDefault()
      if (event.repeat || holdSourceRef.current !== null) {
        return
      }
      holdSourceRef.current = 'keyboard'
      void startPtt()
    }

    const handleKeyUp = (event: KeyboardEvent) => {
      if (event.code !== 'Space' && event.key !== ' ') {
        return
      }
      if (holdSourceRef.current !== 'keyboard') {
        return
      }
      event.preventDefault()
      holdSourceRef.current = null
      void stopPtt()
    }

    const handleBlur = () => {
      if (holdSourceRef.current !== null) {
        holdSourceRef.current = null
        void stopPtt()
      }
    }

    window.addEventListener('keydown', handleKeyDown)
    window.addEventListener('keyup', handleKeyUp)
    window.addEventListener('blur', handleBlur)

    return () => {
      window.removeEventListener('keydown', handleKeyDown)
      window.removeEventListener('keyup', handleKeyUp)
      window.removeEventListener('blur', handleBlur)
    }
  }, [available, startPtt, stopPtt])

  const handlePointerDown = (event: PointerEvent<HTMLButtonElement>) => {
    if (event.button !== 0 && event.button !== -1) {
      return
    }
    if (holdSourceRef.current !== null) {
      return
    }
    holdSourceRef.current = 'pointer'
    void startPtt()
  }

  const handlePointerRelease = () => {
    if (holdSourceRef.current !== 'pointer') {
      return
    }
    holdSourceRef.current = null
    void stopPtt()
  }

  const handleSaySubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    const trimmed = sayText.trim()
    if (trimmed.length === 0 || sayPending) {
      return
    }
    setSayPending(true)
    void say(trimmed)
      .then((ok) => {
        if (ok) {
          setSayText('')
        }
      })
      .finally(() => {
        setSayPending(false)
      })
  }

  const showCancel = voiceState === 'thinking' || voiceState === 'speaking'
  const pttLabel =
    listening && voiceState === 'idle'
      ? 'Listening… just talk'
      : PTT_LABELS[voiceState]
  const pttBtnClassName = [
    'voice-ptt-btn',
    `voice-ptt-btn--${voiceState}`,
    listening && voiceState === 'idle' ? 'voice-ptt-btn--handsfree' : '',
    userSpeaking ? 'voice-ptt-btn--user-speaking' : '',
  ]
    .filter(Boolean)
    .join(' ')

  return (
    <section className="voice-panel" aria-label="Voice controls">
      <div className="voice-panel-header">
        <div className="voice-title-group">
          <h2>Voice</h2>
          {available && (
            <>
              <span
                className={`voice-state-badge voice-state-badge--${voiceState}`}
              >
                {voiceState}
              </span>
              {!voiceReady && (
                <span className="voice-loading-hint">voice model loading…</span>
              )}
            </>
          )}
        </div>
        {available && (
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => void reset()}
          >
            Clear
          </button>
        )}
      </div>

      {!available ? (
        <p className="voice-unavailable" role="status">
          Voice not available
        </p>
      ) : (
        <>
          <div className="voice-controls-row">
            <button
              type="button"
              className={pttBtnClassName}
              onPointerDown={handlePointerDown}
              onPointerUp={handlePointerRelease}
              onPointerLeave={handlePointerRelease}
              onPointerCancel={handlePointerRelease}
            >
              {pttLabel}
            </button>
            <div className="voice-handsfree">
              <button
                id={handsFreeId}
                type="button"
                role="switch"
                aria-checked={listening}
                className={`voice-handsfree-switch${listening ? ' voice-handsfree-switch--on' : ''}`}
                onClick={() => void setListening(!listening)}
              >
                <span className="voice-handsfree-thumb" aria-hidden="true" />
              </button>
              <label htmlFor={handsFreeId} className="voice-handsfree-label">
                Hands-free
              </label>
            </div>
            {showCancel && (
              <button
                type="button"
                className="btn btn-danger voice-stop-btn"
                onClick={() => void cancel()}
              >
                Stop
              </button>
            )}
          </div>

          {error !== null && (
            <p className="voice-error" role="alert">
              {error}
            </p>
          )}

          <div
            ref={transcriptRef}
            className="voice-transcript"
            aria-label="Conversation transcript"
          >
            {transcript.length === 0 ? (
              <p className="voice-transcript-empty">No conversation yet</p>
            ) : (
              transcript.map((entry) => {
                const metrics =
                  entry.role === 'assistant' && entry.turn_id !== null
                    ? metricsByTurn[entry.turn_id]
                    : undefined
                const metricsText = metrics ? formatTurnMetrics(metrics) : null
                const endpointHost = metrics
                  ? extractEndpointHost(metrics.llm_endpoint)
                  : undefined
                const isPartial = entry.role === 'assistant' && !entry.final

                return (
                  <div
                    key={entry.id}
                    className={`voice-msg voice-msg--${entry.role}`}
                  >
                    <div
                      className={`voice-msg-bubble${isPartial ? ' voice-msg-bubble--partial' : ''}`}
                    >
                      {entry.text}
                    </div>
                    {metricsText !== null && (
                      <div className="voice-msg-metrics" title={endpointHost}>
                        {metricsText}
                      </div>
                    )}
                  </div>
                )
              })
            )}
          </div>

          <VolumeSlider />
          <VoiceReference />

          <form className="voice-say-form" onSubmit={handleSaySubmit}>
            <input
              type="text"
              className="voice-say-input"
              aria-label="Text to say"
              placeholder="Type text to say…"
              value={sayText}
              onChange={(e) => setSayText(e.target.value)}
            />
            <button
              type="submit"
              className="btn btn-sm"
              disabled={sayText.trim().length === 0 || sayPending}
            >
              Say
            </button>
          </form>
        </>
      )}
    </section>
  )
}
