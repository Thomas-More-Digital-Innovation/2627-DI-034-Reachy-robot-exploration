import { useCallback, useEffect, useRef, useState } from 'react'
import {
  ApiError,
  cancelVoice,
  getVoiceState,
  resetVoice,
  sayVoice,
  setVoiceListen,
  startVoicePtt,
  stopVoicePtt,
} from './client'
import type {
  StateWsMessage,
  TranscriptEntry,
  TranscriptWsMessage,
  TurnMetrics,
  VoiceState,
} from './types'
import { isVoiceState, type StateWsSubscribe } from './useRobotState'

const MAX_TRANSCRIPT_ENTRIES = 50
export const VOICE_ERROR_CLEAR_MS = 6000

function getErrorMessage(error: unknown): string {
  if (error instanceof Error) {
    return error.message
  }
  return String(error)
}

export function mergeTranscriptMessage(
  prev: TranscriptEntry[],
  msg: TranscriptWsMessage,
): TranscriptEntry[] {
  const index = prev.findIndex(
    (entry) => entry.turn_id === msg.turn_id && entry.role === msg.role,
  )
  const nextEntry: TranscriptEntry = {
    id: `${msg.turn_id}:${msg.role}`,
    turn_id: msg.turn_id,
    role: msg.role,
    text: msg.text,
    final: msg.final,
  }

  if (index !== -1) {
    const updated = prev.slice()
    updated[index] = nextEntry
    return updated
  }

  const appended = [...prev, nextEntry]
  return appended.length > MAX_TRANSCRIPT_ENTRIES
    ? appended.slice(-MAX_TRANSCRIPT_ENTRIES)
    : appended
}

export interface UseVoiceResult {
  available: boolean
  voiceState: VoiceState
  voiceReady: boolean
  listening: boolean
  userSpeaking: boolean
  transcript: TranscriptEntry[]
  metricsByTurn: Record<string, TurnMetrics>
  error: string | null
  startPtt: () => Promise<void>
  stopPtt: () => Promise<void>
  cancel: () => Promise<void>
  say: (text: string) => Promise<boolean>
  reset: () => Promise<void>
  setListening: (enabled: boolean) => Promise<void>
}

export function useVoice(subscribe: StateWsSubscribe): UseVoiceResult {
  const [available, setAvailable] = useState(true)
  const [voiceState, setVoiceState] = useState<VoiceState>('idle')
  const [voiceReady, setVoiceReady] = useState(false)
  const [listening, setListeningState] = useState(false)
  const [userSpeaking, setUserSpeaking] = useState(false)
  const [transcript, setTranscript] = useState<TranscriptEntry[]>([])
  const [metricsByTurn, setMetricsByTurn] = useState<
    Record<string, TurnMetrics>
  >({})
  const [error, setError] = useState<string | null>(null)

  const errorTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const receivedWsStateRef = useRef(false)
  const receivedListenUpdateRef = useRef(false)
  const didResetRef = useRef(false)

  const showError = useCallback((message: string) => {
    setError(message)
    if (errorTimerRef.current !== null) {
      clearTimeout(errorTimerRef.current)
    }
    errorTimerRef.current = setTimeout(() => {
      errorTimerRef.current = null
      setError(null)
    }, VOICE_ERROR_CLEAR_MS)
  }, [])

  const applyVoiceState = useCallback((next: VoiceState) => {
    setVoiceState(next)
    if (next !== 'idle') {
      setVoiceReady(true)
    }
  }, [])

  const applyListening = useCallback((next: boolean) => {
    setListeningState(next)
    if (!next) {
      setUserSpeaking(false)
    }
  }, [])

  useEffect(() => {
    return () => {
      if (errorTimerRef.current !== null) {
        clearTimeout(errorTimerRef.current)
        errorTimerRef.current = null
      }
    }
  }, [])

  useEffect(() => {
    let cancelled = false

    getVoiceState()
      .then((res) => {
        if (cancelled) {
          return
        }
        setAvailable(true)
        if (!receivedWsStateRef.current && isVoiceState(res.state)) {
          applyVoiceState(res.state)
        }
        if (!receivedListenUpdateRef.current) {
          applyListening(res.listening === true)
        }
        if (!didResetRef.current && Array.isArray(res.history)) {
          const loaded: TranscriptEntry[] = res.history
            .filter(
              (item) =>
                item &&
                (item.role === 'user' || item.role === 'assistant') &&
                typeof item.content === 'string',
            )
            .map((item, idx) => ({
              id: `history-${idx}`,
              turn_id: null,
              role: item.role,
              text: item.content,
              final: true,
            }))
          if (loaded.length > 0) {
            setTranscript((prev) => {
              const combined = prev.length === 0 ? loaded : [...loaded, ...prev]
              return combined.length > MAX_TRANSCRIPT_ENTRIES
                ? combined.slice(-MAX_TRANSCRIPT_ENTRIES)
                : combined
            })
          }
        }
      })
      .catch((err: unknown) => {
        if (cancelled) {
          return
        }
        if (err instanceof ApiError && err.status === 404) {
          setAvailable(false)
        }
      })

    return () => {
      cancelled = true
    }
  }, [applyVoiceState, applyListening])

  useEffect(() => {
    const handleMessage = (msg: StateWsMessage) => {
      switch (msg.type) {
        case 'voice_state':
          receivedWsStateRef.current = true
          applyVoiceState(msg.state)
          break
        case 'voice_ready':
          setVoiceReady(true)
          break
        case 'voice_listen':
          receivedListenUpdateRef.current = true
          applyListening(msg.enabled)
          break
        case 'vad':
          setUserSpeaking(msg.speech)
          break
        case 'transcript':
          setTranscript((prev) => mergeTranscriptMessage(prev, msg))
          break
        case 'turn_metrics':
          setMetricsByTurn((prev) => ({
            ...prev,
            [msg.turn_id]: {
              turn_id: msg.turn_id,
              stt_ms: msg.stt_ms,
              llm_first_token_ms: msg.llm_first_token_ms,
              first_audio_ms: msg.first_audio_ms,
              total_ms: msg.total_ms,
              llm_endpoint: msg.llm_endpoint,
            },
          }))
          break
        case 'voice_error':
          showError(msg.message)
          break
        default:
          break
      }
    }

    return subscribe(handleMessage)
  }, [subscribe, applyVoiceState, applyListening, showError])

  const startPtt = useCallback(async () => {
    try {
      const res = await startVoicePtt()
      if (isVoiceState(res.state)) {
        applyVoiceState(res.state)
      }
    } catch (err) {
      showError(getErrorMessage(err))
    }
  }, [applyVoiceState, showError])

  const stopPtt = useCallback(async () => {
    try {
      const res = await stopVoicePtt()
      if (isVoiceState(res.state)) {
        applyVoiceState(res.state)
      }
    } catch (err) {
      showError(getErrorMessage(err))
    }
  }, [applyVoiceState, showError])

  const cancel = useCallback(async () => {
    try {
      const res = await cancelVoice()
      if (isVoiceState(res.state)) {
        applyVoiceState(res.state)
      }
    } catch (err) {
      showError(getErrorMessage(err))
    }
  }, [applyVoiceState, showError])

  const say = useCallback(
    async (text: string): Promise<boolean> => {
      const trimmed = text.trim()
      if (trimmed.length === 0) {
        return false
      }
      try {
        const res = await sayVoice({ text: trimmed })
        if (isVoiceState(res.state)) {
          applyVoiceState(res.state)
        }
        return true
      } catch (err) {
        showError(getErrorMessage(err))
        return false
      }
    },
    [applyVoiceState, showError],
  )

  const reset = useCallback(async () => {
    try {
      await resetVoice()
      didResetRef.current = true
      setTranscript([])
      setMetricsByTurn({})
    } catch (err) {
      showError(getErrorMessage(err))
    }
  }, [showError])

  const setListening = useCallback(
    async (enabled: boolean) => {
      try {
        const res = await setVoiceListen(enabled)
        receivedListenUpdateRef.current = true
        if (isVoiceState(res.state)) {
          applyVoiceState(res.state)
        }
        if (typeof res.listening === 'boolean') {
          applyListening(res.listening)
        }
      } catch (err) {
        showError(getErrorMessage(err))
      }
    },
    [applyVoiceState, applyListening, showError],
  )

  return {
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
  }
}
