import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { StateWsMessage } from '../../api/types'
import type { StateWsListener, StateWsSubscribe } from '../../api/useRobotState'
import { VisionPanel } from '../VisionPanel'

function createWsBus() {
  const listeners = new Set<StateWsListener>()
  const subscribe: StateWsSubscribe = (listener) => {
    listeners.add(listener)
    return () => listeners.delete(listener)
  }
  const emit = (message: unknown) => {
    act(() => {
      for (const l of listeners) l(message as StateWsMessage)
    })
  }
  return { subscribe, emit }
}

const baseStatus = {
  mode: 'off',
  state: 'idle',
  target: null,
  target_name: null,
  similarity: null,
  faces: [],
  frame_size: [1280, 720],
  fps: 11.8,
  enrolling: null,
  message: null,
  ts: 1,
}

function json(body: unknown, status = 200) {
  return Promise.resolve(new Response(JSON.stringify(body), { status }))
}

describe('VisionPanel', () => {
  let teachers: { name: string; samples: number; updated: string }[]
  const fetchMock = vi.fn()
  const calls = (method: string, url: string) =>
    fetchMock.mock.calls.filter(
      ([u, init]) => u === url && ((init as RequestInit | undefined)?.method ?? 'GET') === method,
    )

  beforeEach(() => {
    teachers = []
    fetchMock.mockImplementation((url: string, init?: RequestInit) => {
      const method = init?.method ?? 'GET'
      if (url === '/api/vision/status') return json(baseStatus)
      if (url === '/api/vision/teachers') return json(teachers)
      if (url === '/api/vision/mode' && method === 'POST') {
        const { mode } = JSON.parse(String(init?.body)) as { mode: string }
        return json({ ...baseStatus, mode })
      }
      if (url === '/api/vision/enroll' && method === 'POST') return json({ enrolling: 'David' }, 202)
      if (url.startsWith('/api/vision/teachers/') && method === 'DELETE') return json({})
      return json({})
    })
    vi.stubGlobal('fetch', fetchMock)
  })
  afterEach(() => {
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  it('sends the chosen follow mode', async () => {
    teachers = [{ name: 'David', samples: 18, updated: 'now' }]
    const { subscribe } = createWsBus()
    render(<VisionPanel subscribe={subscribe} robotAwake />)
    await waitFor(() => expect(screen.getByText('David')).toBeInTheDocument())
    fireEvent.click(screen.getByRole('button', { name: 'Follow any face' }))
    await waitFor(() => expect(calls('POST', '/api/vision/mode')).toHaveLength(1))
    expect(JSON.parse(String((calls('POST', '/api/vision/mode')[0][1] as RequestInit).body))).toEqual({
      mode: 'any_face',
    })
  })

  it('disables "Follow teacher" without enrolled teachers and hints to wake the robot', async () => {
    const { subscribe } = createWsBus()
    render(<VisionPanel subscribe={subscribe} robotAwake={false} />)
    await waitFor(() => expect(screen.getByText(/No teachers enrolled yet/)).toBeInTheDocument())
    expect(screen.getByRole('button', { name: 'Follow teacher' })).toBeDisabled()
    expect(screen.getByText(/Wake the robot to start following/)).toBeInTheDocument()
  })

  it('enrolls a teacher and refreshes the list when done', async () => {
    const { subscribe, emit } = createWsBus()
    render(<VisionPanel subscribe={subscribe} robotAwake />)
    fireEvent.change(await screen.findByPlaceholderText(/name/i), { target: { value: 'David' } })
    fireEvent.click(screen.getByRole('button', { name: /Scan my face/ }))
    await waitFor(() => expect(calls('POST', '/api/vision/enroll')).toHaveLength(1))

    emit({ type: 'vision_status', status: { ...baseStatus, enrolling: 'David', message: 'kom dichterbij' } })
    expect(await screen.findByText('kom dichterbij')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Cancel/ })).toBeInTheDocument()

    teachers = [{ name: 'David', samples: 17, updated: 'now' }]
    const listCallsBefore = calls('GET', '/api/vision/teachers').length
    emit({ type: 'vision_enrolled', name: 'David', samples: 17 })
    emit({ type: 'vision_status', status: baseStatus })
    await waitFor(() => expect(calls('GET', '/api/vision/teachers').length).toBeGreaterThan(listCallsBefore))
    expect(await screen.findByText(/David toegevoegd/)).toBeInTheDocument()
  })

  it('deletes a teacher after confirmation', async () => {
    teachers = [{ name: 'David', samples: 18, updated: 'now' }]
    vi.spyOn(window, 'confirm').mockReturnValue(true)
    const { subscribe } = createWsBus()
    render(<VisionPanel subscribe={subscribe} robotAwake />)
    fireEvent.click(await screen.findByTitle('Delete David'))
    await waitFor(() => expect(calls('DELETE', '/api/vision/teachers/David')).toHaveLength(1))
  })

  it('shows "not available" when the backend has no vision', async () => {
    fetchMock.mockImplementation((url: string) =>
      url === '/api/vision/status' ? json({ detail: 'Not Found' }, 404) : json([]),
    )
    const { subscribe } = createWsBus()
    render(<VisionPanel subscribe={subscribe} robotAwake />)
    expect(await screen.findByText('Face recognition not available')).toBeInTheDocument()
  })
})
