import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { useRobotState } from '../useRobotState'
import type { RobotState, StateWsMessage } from '../types'

class MockWebSocket {
  static instances: MockWebSocket[] = []
  readonly url: string
  closed = false
  private listeners = new Map<string, Set<(event: Event) => void>>()

  constructor(url: string) {
    this.url = url
    MockWebSocket.instances.push(this)
  }

  addEventListener(type: string, listener: (event: Event) => void) {
    let set = this.listeners.get(type)
    if (!set) {
      set = new Set()
      this.listeners.set(type, set)
    }
    set.add(listener)
  }

  removeEventListener(type: string, listener: (event: Event) => void) {
    this.listeners.get(type)?.delete(listener)
  }

  close() {
    this.closed = true
  }

  emitOpen() {
    for (const listener of this.listeners.get('open') ?? []) {
      listener(new Event('open'))
    }
  }

  emitMessage(data: unknown) {
    const payload = typeof data === 'string' ? data : JSON.stringify(data)
    const event = new MessageEvent('message', { data: payload })
    for (const listener of this.listeners.get('message') ?? []) {
      listener(event)
    }
  }

  emitClose() {
    for (const listener of this.listeners.get('close') ?? []) {
      listener(new Event('close'))
    }
  }
}

const sampleState: RobotState = {
  connected: true,
  motors: 'enabled',
  awake: true,
  busy: false,
  conflict: null,
  present: { body_yaw_deg: 5.5, head_yaw_deg: -2.0, head_pitch_deg: 1.5 },
  target: { body_yaw_deg: 6.0, head_yaw_deg: -2.0, head_pitch_deg: 1.5 },
  doa: { angle_deg: 82.4, speech: true },
  message: 'tracking',
  ts: 1700000123.4,
}

describe('useRobotState', () => {
  beforeEach(() => {
    MockWebSocket.instances = []
    vi.useFakeTimers()
    vi.stubGlobal('WebSocket', MockWebSocket)
  })

  afterEach(() => {
    vi.useRealTimers()
    vi.unstubAllGlobals()
  })

  it('parses a robot_state message and exposes it', () => {
    const { result, unmount } = renderHook(() => useRobotState())

    expect(MockWebSocket.instances).toHaveLength(1)
    const ws = MockWebSocket.instances[0]
    expect(ws.url).toMatch(/^wss?:\/\/.*\/ws\/state$/)
    expect(result.current.connected).toBe(false)
    expect(result.current.state).toBeNull()

    act(() => {
      ws.emitOpen()
    })
    expect(result.current.connected).toBe(true)

    act(() => {
      ws.emitMessage({ type: 'robot_state', state: sampleState })
    })
    expect(result.current.state).toEqual(sampleState)

    unmount()
    expect(ws.closed).toBe(true)
  })

  it('reconnects with exponential backoff after close and cleans up on unmount', () => {
    const { result, unmount } = renderHook(() => useRobotState())

    expect(MockWebSocket.instances).toHaveLength(1)
    const first = MockWebSocket.instances[0]

    act(() => {
      first.emitClose()
    })
    expect(result.current.connected).toBe(false)

    act(() => {
      vi.advanceTimersByTime(999)
    })
    expect(MockWebSocket.instances).toHaveLength(1)

    act(() => {
      vi.advanceTimersByTime(1)
    })
    expect(MockWebSocket.instances).toHaveLength(2)

    // Second consecutive disconnect should wait 2000ms
    act(() => {
      MockWebSocket.instances[1].emitClose()
    })
    act(() => {
      vi.advanceTimersByTime(1999)
    })
    expect(MockWebSocket.instances).toHaveLength(2)
    act(() => {
      vi.advanceTimersByTime(1)
    })
    expect(MockWebSocket.instances).toHaveLength(3)

    unmount()
    expect(MockWebSocket.instances[2].closed).toBe(true)
  })

  it('dispatches voice messages to subscribers without disturbing robot state', () => {
    const { result, unmount } = renderHook(() => useRobotState())
    const received: StateWsMessage[] = []
    const unsubscribe = result.current.subscribe((msg) => received.push(msg))

    const ws = MockWebSocket.instances[0]
    act(() => {
      ws.emitOpen()
      ws.emitMessage({ type: 'voice_ready' })
      ws.emitMessage({ type: 'voice_state', state: 'listening' })
      ws.emitMessage({
        type: 'transcript',
        turn_id: 't1',
        role: 'user',
        text: 'Hello',
        final: true,
      })
      ws.emitMessage({
        type: 'turn_metrics',
        turn_id: 't1',
        stt_ms: 210,
        llm_first_token_ms: 500,
        first_audio_ms: null,
        total_ms: 1500,
        llm_endpoint: 'http://10.0.0.2:11434/v1',
      })
      ws.emitMessage({ type: 'voice_error', message: 'Mic busy' })
      ws.emitMessage({ type: 'voice_listen', enabled: true })
      ws.emitMessage({ type: 'vad', speech: true })
      ws.emitMessage({ type: 'voice_listen', enabled: 'yes' })
      ws.emitMessage({ type: 'vad', speech: 1 })
      ws.emitMessage({ type: 'unknown_type', foo: 'bar' })
      ws.emitMessage('not json')
    })

    expect(result.current.state).toBeNull()
    expect(received).toEqual([
      { type: 'voice_ready' },
      { type: 'voice_state', state: 'listening' },
      {
        type: 'transcript',
        turn_id: 't1',
        role: 'user',
        text: 'Hello',
        final: true,
      },
      {
        type: 'turn_metrics',
        turn_id: 't1',
        stt_ms: 210,
        llm_first_token_ms: 500,
        first_audio_ms: null,
        total_ms: 1500,
        llm_endpoint: 'http://10.0.0.2:11434/v1',
      },
      { type: 'voice_error', message: 'Mic busy' },
      { type: 'voice_listen', enabled: true },
      { type: 'vad', speech: true },
    ])

    unsubscribe()
    act(() => {
      ws.emitMessage({ type: 'voice_state', state: 'idle' })
    })
    expect(received).toHaveLength(7)

    unmount()
  })
})
