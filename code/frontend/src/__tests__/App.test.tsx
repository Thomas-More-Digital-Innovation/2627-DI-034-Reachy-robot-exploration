import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { App } from '../App'
import type { RobotState } from '../api/types'

class MockWebSocket {
  static instances: MockWebSocket[] = []
  readonly url: string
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
    // noop
  }

  emitOpen() {
    for (const listener of this.listeners.get('open') ?? []) {
      listener(new Event('open'))
    }
  }

  emitState(state: RobotState) {
    const event = new MessageEvent('message', {
      data: JSON.stringify({ type: 'robot_state', state }),
    })
    for (const listener of this.listeners.get('message') ?? []) {
      listener(event)
    }
  }
}

function makeState(overrides: Partial<RobotState> = {}): RobotState {
  return {
    connected: true,
    motors: 'enabled',
    awake: true,
    busy: false,
    conflict: null,
    present: { body_yaw_deg: 0, head_yaw_deg: 0, head_pitch_deg: 0 },
    target: { body_yaw_deg: 0, head_yaw_deg: 0, head_pitch_deg: 0 },
    doa: { angle_deg: 90, speech: false },
    message: null,
    ts: 1700000000,
    ...overrides,
  }
}

describe('App Live control page', () => {
  let fetchMock: ReturnType<typeof vi.fn>

  const defaultFetch = (url: string): Promise<Response> => {
    if (url === '/api/voice/state') {
      return Promise.resolve(
        new Response(JSON.stringify({ state: 'idle', history: [] }), {
          status: 200,
        }),
      )
    }
    return Promise.resolve(
      new Response(JSON.stringify(makeState()), { status: 200 }),
    )
  }

  beforeEach(() => {
    MockWebSocket.instances = []
    vi.stubGlobal('WebSocket', MockWebSocket)
    fetchMock = vi.fn().mockImplementation(defaultFetch)
    vi.stubGlobal('fetch', fetchMock)
  })

  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  it('slider sends exactly ONE look request on release and none while dragging', async () => {
    render(<App />)

    const ws = MockWebSocket.instances[0]
    act(() => {
      ws.emitOpen()
      ws.emitState(makeState({ awake: true, busy: false }))
    })

    // Only count robot command requests (the panel also loads /api/robot/limits once on mount)
    const lookCalls = () =>
      fetchMock.mock.calls.filter(([url]) => url === '/api/robot/look').length

    const bodyYawSlider = screen.getByLabelText('Body yaw') as HTMLInputElement
    expect(bodyYawSlider).toBeEnabled()

    // Simulate continuous dragging (multiple change events)
    fireEvent.change(bodyYawSlider, { target: { value: '15' } })
    fireEvent.change(bodyYawSlider, { target: { value: '30' } })
    fireEvent.change(bodyYawSlider, { target: { value: '45' } })

    // Pending value is shown while dragging, and NO look request has been sent yet
    expect(screen.getByTestId('slider-body-yaw-value')).toHaveTextContent(
      '45.0°',
    )
    expect(lookCalls()).toBe(0)

    // Release slider -> sends exactly ONE look request with final value
    fireEvent.pointerUp(bodyYawSlider)

    await waitFor(() => {
      expect(lookCalls()).toBe(1)
    })
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/robot/look',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({ body_yaw_deg: 45 }),
      }),
    )

    // Subsequent pointerUp without dragging again does not send another request
    fireEvent.pointerUp(bodyYawSlider)
    expect(lookCalls()).toBe(1)
  })

  it('disables Look/Nudge controls when state.awake is false and enables when awake && !busy', () => {
    render(<App />)

    const ws = MockWebSocket.instances[0]
    act(() => {
      ws.emitOpen()
      ws.emitState(makeState({ awake: false, busy: false }))
    })

    const bodyYawSlider = screen.getByLabelText('Body yaw')
    const headYawSlider = screen.getByLabelText('Head yaw')
    const headPitchSlider = screen.getByLabelText('Head pitch')
    const nudgeBodyLeft = screen.getByRole('button', {
      name: 'Nudge body yaw left',
    })
    const nudgePitchUp = screen.getByRole('button', {
      name: 'Nudge head pitch up',
    })
    const nudgeHeadLeft = screen.getByRole('button', {
      name: 'Nudge head yaw left',
    })
    const centerButton = screen.getByRole('button', { name: 'Center' })

    expect(bodyYawSlider).toBeDisabled()
    expect(headYawSlider).toBeDisabled()
    expect(headPitchSlider).toBeDisabled()
    expect(nudgeBodyLeft).toBeDisabled()
    expect(nudgePitchUp).toBeDisabled()
    expect(nudgeHeadLeft).toBeDisabled()
    expect(centerButton).toBeDisabled()

    // Now robot is awake and busy -> still disabled
    act(() => {
      ws.emitState(makeState({ awake: true, busy: true }))
    })
    expect(bodyYawSlider).toBeDisabled()
    expect(nudgeBodyLeft).toBeDisabled()
    expect(centerButton).toBeDisabled()

    // Now robot is awake and not busy -> enabled
    act(() => {
      ws.emitState(makeState({ awake: true, busy: false }))
    })
    expect(bodyYawSlider).toBeEnabled()
    expect(headYawSlider).toBeEnabled()
    expect(headPitchSlider).toBeEnabled()
    expect(nudgeBodyLeft).toBeEnabled()
    expect(nudgePitchUp).toBeEnabled()
    expect(nudgeHeadLeft).toBeEnabled()
    expect(centerButton).toBeEnabled()
  })

  it('sends nudge and center requests and displays dismissible errors', async () => {
    render(<App />)

    const ws = MockWebSocket.instances[0]
    act(() => {
      ws.emitOpen()
      ws.emitState(makeState({ awake: true, busy: false }))
    })

    fireEvent.click(screen.getByRole('button', { name: 'Nudge head pitch up' }))
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        '/api/robot/nudge',
        expect.objectContaining({
          method: 'POST',
          body: JSON.stringify({ d_head_pitch_deg: -3 }),
        }),
      )
    })

    fireEvent.click(screen.getByRole('button', { name: 'Center' }))
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        '/api/robot/look',
        expect.objectContaining({
          method: 'POST',
          body: JSON.stringify({
            body_yaw_deg: 0,
            head_yaw_deg: 0,
            head_pitch_deg: 0,
          }),
        }),
      )
    })

    // Simulate an error response and dismiss it
    fetchMock.mockImplementation((url: string) => {
      if (url === '/api/robot/stop') {
        return Promise.resolve(
          new Response(JSON.stringify({ detail: 'Motors faulted' }), {
            status: 500,
          }),
        )
      }
      return defaultFetch(url)
    })
    fireEvent.click(screen.getByRole('button', { name: 'Stop' }))

    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent('Motors faulted')

    fireEvent.click(screen.getByRole('button', { name: 'Dismiss error' }))
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('disables motion controls and shows working indicator while wake is in flight', async () => {
    let resolveWake!: (res: Response) => void
    fetchMock.mockImplementation((url: string) => {
      if (url === '/api/robot/wake') {
        return new Promise<Response>((resolve) => {
          resolveWake = resolve
        })
      }
      return defaultFetch(url)
    })

    render(<App />)
    const ws = MockWebSocket.instances[0]
    act(() => {
      ws.emitOpen()
      ws.emitState(makeState({ awake: true, busy: false }))
    })

    fireEvent.click(screen.getByRole('button', { name: 'Wake' }))

    expect(screen.getByText('working…')).toBeInTheDocument()
    expect(screen.getByLabelText('Body yaw')).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Wake' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Sleep' })).toBeDisabled()

    await act(async () => {
      resolveWake(new Response(JSON.stringify(makeState()), { status: 200 }))
    })

    await waitFor(() => {
      expect(screen.queryByText('working…')).not.toBeInTheDocument()
    })
    expect(screen.getByLabelText('Body yaw')).toBeEnabled()
  })

  it('shows connection dot states (red, orange, green) and highlights conflict', () => {
    render(<App />)
    const ws = MockWebSocket.instances[0]

    // Initially WS down -> red
    expect(screen.getByLabelText('WebSocket disconnected')).toHaveClass(
      'connection-dot--red',
    )

    // WS connected, robot not connected -> orange
    act(() => {
      ws.emitOpen()
      ws.emitState(makeState({ connected: false, conflict: 'Manual override' }))
    })
    expect(screen.getByLabelText('Robot disconnected')).toHaveClass(
      'connection-dot--orange',
    )
    expect(screen.getByText('Manual override').closest('.status-row')).toHaveClass(
      'status-row--conflict',
    )

    // WS connected and robot connected -> green
    act(() => {
      ws.emitState(makeState({ connected: true, conflict: null }))
    })
    expect(screen.getByLabelText('Robot connected')).toHaveClass(
      'connection-dot--green',
    )
  })

  it('shows No video fallback on error and retries after 5 seconds', () => {
    vi.useFakeTimers()
    try {
      render(<App />)

      const img = screen.getByAltText(
        'Live robot camera feed',
      ) as HTMLImageElement
      expect(img.getAttribute('src')).toBe('/api/video/mjpeg')

      fireEvent.error(img)
      expect(screen.getByText('No video')).toBeInTheDocument()

      act(() => {
        vi.advanceTimersByTime(5000)
      })

      const retriedImg = screen.getByAltText(
        'Live robot camera feed',
      ) as HTMLImageElement
      expect(retriedImg.getAttribute('src')).toBe('/api/video/mjpeg?retry=1')
    } finally {
      vi.useRealTimers()
    }
  })
})
