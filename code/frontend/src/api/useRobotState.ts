import { useCallback, useEffect, useRef, useState } from 'react'
import type {
  RobotState,
  StateWsMessage,
  TranscriptRole,
  VisionStatus,
  VoiceState,
} from './types'

const INITIAL_RECONNECT_MS = 1000
const MAX_RECONNECT_MS = 10000

export type StateWsListener = (message: StateWsMessage) => void
export type StateWsSubscribe = (listener: StateWsListener) => () => void

export function buildWsUrl(path = '/ws/state'): string {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${protocol}//${window.location.host}${path}`
}

export function isVoiceState(value: unknown): value is VoiceState {
  return (
    value === 'idle' ||
    value === 'listening' ||
    value === 'thinking' ||
    value === 'speaking'
  )
}

function isTranscriptRole(value: unknown): value is TranscriptRole {
  return value === 'user' || value === 'assistant'
}

function asNullableNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

function asNullableString(value: unknown): string | null {
  return typeof value === 'string' ? value : null
}

export function parseStateWsMessage(value: unknown): StateWsMessage | null {
  if (!value || typeof value !== 'object') {
    return null
  }
  const msg = value as Record<string, unknown>

  switch (msg.type) {
    case 'robot_state':
      if (typeof msg.state === 'object' && msg.state !== null) {
        return { type: 'robot_state', state: msg.state as RobotState }
      }
      return null

    case 'voice_state':
      if (isVoiceState(msg.state)) {
        return { type: 'voice_state', state: msg.state }
      }
      return null

    case 'transcript':
      if (
        typeof msg.turn_id === 'string' &&
        isTranscriptRole(msg.role) &&
        typeof msg.text === 'string' &&
        typeof msg.final === 'boolean'
      ) {
        return {
          type: 'transcript',
          turn_id: msg.turn_id,
          role: msg.role,
          text: msg.text,
          final: msg.final,
        }
      }
      return null

    case 'turn_metrics':
      if (typeof msg.turn_id === 'string') {
        return {
          type: 'turn_metrics',
          turn_id: msg.turn_id,
          stt_ms: asNullableNumber(msg.stt_ms),
          llm_first_token_ms: asNullableNumber(msg.llm_first_token_ms),
          first_audio_ms: asNullableNumber(msg.first_audio_ms),
          total_ms: asNullableNumber(msg.total_ms),
          llm_endpoint: asNullableString(msg.llm_endpoint),
        }
      }
      return null

    case 'voice_error':
      if (typeof msg.message === 'string') {
        return { type: 'voice_error', message: msg.message }
      }
      return null

    case 'voice_ready':
      return { type: 'voice_ready' }

    case 'voice_listen':
      if (typeof msg.enabled === 'boolean') {
        return { type: 'voice_listen', enabled: msg.enabled }
      }
      return null

    case 'vad':
      if (typeof msg.speech === 'boolean') {
        return { type: 'vad', speech: msg.speech }
      }
      return null

    case 'vision_status':
      if (typeof msg.status === 'object' && msg.status !== null) {
        return { type: 'vision_status', status: msg.status as VisionStatus }
      }
      return null

    case 'vision_enrolled':
      if (typeof msg.name === 'string' && typeof msg.samples === 'number') {
        return {
          type: 'vision_enrolled',
          name: msg.name,
          samples: msg.samples,
        }
      }
      return null

    case 'vision_error':
      if (typeof msg.message === 'string') {
        return { type: 'vision_error', message: msg.message }
      }
      return null

    default:
      return null
  }
}

export interface UseRobotStateResult {
  state: RobotState | null
  connected: boolean
  subscribe: StateWsSubscribe
}

export function useRobotState(): UseRobotStateResult {
  const [state, setState] = useState<RobotState | null>(null)
  const [connected, setConnected] = useState(false)
  const listenersRef = useRef<Set<StateWsListener>>(new Set())

  const subscribe = useCallback<StateWsSubscribe>((listener) => {
    listenersRef.current.add(listener)
    return () => {
      listenersRef.current.delete(listener)
    }
  }, [])

  useEffect(() => {
    let disposed = false
    let backoffMs = INITIAL_RECONNECT_MS
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null
    let socket: WebSocket | null = null

    const connect = () => {
      if (disposed) {
        return
      }

      const ws = new WebSocket(buildWsUrl('/ws/state'))
      socket = ws

      ws.addEventListener('open', () => {
        if (disposed) {
          ws.close()
          return
        }
        backoffMs = INITIAL_RECONNECT_MS
        setConnected(true)
      })

      ws.addEventListener('message', (event: MessageEvent) => {
        if (disposed || typeof event.data !== 'string') {
          return
        }
        try {
          const parsed: unknown = JSON.parse(event.data)
          const message = parseStateWsMessage(parsed)
          if (!message) {
            return
          }
          if (message.type === 'robot_state') {
            setState(message.state)
          }
          for (const listener of listenersRef.current) {
            listener(message)
          }
        } catch {
          // Ignore malformed JSON frames.
        }
      })

      ws.addEventListener('close', () => {
        if (disposed) {
          return
        }
        setConnected(false)
        const delay = backoffMs
        backoffMs = Math.min(backoffMs * 2, MAX_RECONNECT_MS)
        reconnectTimer = setTimeout(() => {
          reconnectTimer = null
          connect()
        }, delay)
      })
    }

    connect()

    return () => {
      disposed = true
      if (reconnectTimer !== null) {
        clearTimeout(reconnectTimer)
        reconnectTimer = null
      }
      if (socket !== null) {
        socket.close()
        socket = null
      }
    }
  }, [])

  return { state, connected, subscribe }
}
