import { useEffect, useState } from 'react'
import type { RobotState, RobotStateWsMessage } from './types'

const INITIAL_RECONNECT_MS = 1000
const MAX_RECONNECT_MS = 10000

export function buildWsUrl(path = '/ws/state'): string {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${protocol}//${window.location.host}${path}`
}

function isRobotStateMessage(value: unknown): value is RobotStateWsMessage {
  if (!value || typeof value !== 'object') {
    return false
  }
  const msg = value as Record<string, unknown>
  return (
    msg.type === 'robot_state' &&
    typeof msg.state === 'object' &&
    msg.state !== null
  )
}

export interface UseRobotStateResult {
  state: RobotState | null
  connected: boolean
}

export function useRobotState(): UseRobotStateResult {
  const [state, setState] = useState<RobotState | null>(null)
  const [connected, setConnected] = useState(false)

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
          if (isRobotStateMessage(parsed)) {
            setState(parsed.state)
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

  return { state, connected }
}
