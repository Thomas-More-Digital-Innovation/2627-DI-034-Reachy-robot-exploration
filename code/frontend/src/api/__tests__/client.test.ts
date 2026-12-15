import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  ApiError,
  cancelVoice,
  getHealth,
  getRobotState,
  getVoiceState,
  lookRobot,
  nudgeRobot,
  resetVoice,
  sayVoice,
  setVoiceListen,
  sleepRobot,
  startVoicePtt,
  stopRobot,
  stopVoicePtt,
  wakeRobot,
} from '../client'
import type { RobotState } from '../types'

const sampleState: RobotState = {
  connected: true,
  motors: 'enabled',
  awake: true,
  busy: false,
  conflict: null,
  present: { body_yaw_deg: 0, head_yaw_deg: 0, head_pitch_deg: 0 },
  target: { body_yaw_deg: 10, head_yaw_deg: 2, head_pitch_deg: -3 },
  doa: { angle_deg: 90, speech: true },
  message: 'ready',
  ts: 1700000000,
}

describe('api client', () => {
  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  it('throws an Error with server detail on 4xx responses', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ detail: 'Robot is asleep' }), {
        status: 409,
        statusText: 'Conflict',
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)

    await expect(lookRobot({ body_yaw_deg: 15 })).rejects.toThrow(
      'Robot is asleep',
    )
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/robot/look',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({ body_yaw_deg: 15 }),
      }),
    )
  })

  it('falls back to statusText when error response is not JSON', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response('Bad Gateway', {
        status: 502,
        statusText: 'Bad Gateway',
      }),
    )
    vi.stubGlobal('fetch', fetchMock)

    await expect(wakeRobot()).rejects.toThrow('Bad Gateway')
  })

  it('calls all endpoints with expected paths and methods', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            status: 'ok',
            robot: { connected: true },
            version: '0.1.0',
          }),
          { status: 200 },
        ),
      )
      .mockImplementation(() =>
        Promise.resolve(
          new Response(JSON.stringify(sampleState), { status: 200 }),
        ),
      )
    vi.stubGlobal('fetch', fetchMock)

    const health = await getHealth()
    expect(health.version).toBe('0.1.0')
    expect(await getRobotState()).toEqual(sampleState)
    expect(await wakeRobot()).toEqual(sampleState)
    expect(await sleepRobot()).toEqual(sampleState)
    expect(await lookRobot({ head_yaw_deg: 5 })).toEqual(sampleState)
    expect(await nudgeRobot({ d_body_yaw_deg: 5 })).toEqual(sampleState)
    expect(await stopRobot()).toEqual(sampleState)

    expect(fetchMock).toHaveBeenNthCalledWith(
      1,
      '/api/health',
      expect.objectContaining({ method: 'GET' }),
    )
    expect(fetchMock).toHaveBeenNthCalledWith(
      2,
      '/api/robot/state',
      expect.objectContaining({ method: 'GET' }),
    )
    expect(fetchMock).toHaveBeenNthCalledWith(
      3,
      '/api/robot/wake',
      expect.objectContaining({ method: 'POST' }),
    )
    expect(fetchMock).toHaveBeenNthCalledWith(
      4,
      '/api/robot/sleep',
      expect.objectContaining({ method: 'POST' }),
    )
    expect(fetchMock).toHaveBeenNthCalledWith(
      5,
      '/api/robot/look',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({ head_yaw_deg: 5 }),
      }),
    )
    expect(fetchMock).toHaveBeenNthCalledWith(
      6,
      '/api/robot/nudge',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({ d_body_yaw_deg: 5 }),
      }),
    )
    expect(fetchMock).toHaveBeenNthCalledWith(
      7,
      '/api/robot/stop',
      expect.objectContaining({ method: 'POST' }),
    )
  })

  it('calls voice endpoints with expected paths, methods, and bodies', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            state: 'idle',
            history: [{ role: 'user', content: 'Hi' }],
          }),
          { status: 200 },
        ),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ state: 'listening' }), { status: 200 }),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({ state: 'thinking', turn_id: 'turn-1' }),
          { status: 200 },
        ),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ state: 'idle' }), { status: 200 }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ state: 'speaking' }), { status: 200 }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({}), { status: 200 }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ state: 'idle', listening: true }), {
          status: 200,
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ state: 'idle', listening: false }), {
          status: 200,
        }),
      )
    vi.stubGlobal('fetch', fetchMock)

    expect(await getVoiceState()).toEqual({
      state: 'idle',
      history: [{ role: 'user', content: 'Hi' }],
    })
    expect(await startVoicePtt()).toEqual({ state: 'listening' })
    expect(await stopVoicePtt()).toEqual({
      state: 'thinking',
      turn_id: 'turn-1',
    })
    expect(await cancelVoice()).toEqual({ state: 'idle' })
    expect(await sayVoice({ text: 'Hello class' })).toEqual({
      state: 'speaking',
    })
    expect(await resetVoice()).toEqual({})
    expect(await setVoiceListen(true)).toEqual({
      state: 'idle',
      listening: true,
    })
    expect(await setVoiceListen(false)).toEqual({
      state: 'idle',
      listening: false,
    })

    expect(fetchMock).toHaveBeenNthCalledWith(
      1,
      '/api/voice/state',
      expect.objectContaining({ method: 'GET' }),
    )
    expect(fetchMock).toHaveBeenNthCalledWith(
      2,
      '/api/voice/ptt/start',
      expect.objectContaining({ method: 'POST' }),
    )
    expect(fetchMock).toHaveBeenNthCalledWith(
      3,
      '/api/voice/ptt/stop',
      expect.objectContaining({ method: 'POST' }),
    )
    expect(fetchMock).toHaveBeenNthCalledWith(
      4,
      '/api/voice/cancel',
      expect.objectContaining({ method: 'POST' }),
    )
    expect(fetchMock).toHaveBeenNthCalledWith(
      5,
      '/api/voice/say',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({ text: 'Hello class' }),
      }),
    )
    expect(fetchMock).toHaveBeenNthCalledWith(
      6,
      '/api/voice/reset',
      expect.objectContaining({ method: 'POST' }),
    )
    expect(fetchMock).toHaveBeenNthCalledWith(
      7,
      '/api/voice/listen',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({ enabled: true }),
      }),
    )
    expect(fetchMock).toHaveBeenNthCalledWith(
      8,
      '/api/voice/listen',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({ enabled: false }),
      }),
    )
  })

  it('throws ApiError with HTTP status on 404 voice state', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ detail: 'Not Found' }), {
        status: 404,
        statusText: 'Not Found',
      }),
    )
    vi.stubGlobal('fetch', fetchMock)

    await expect(getVoiceState()).rejects.toSatisfy(
      (err: unknown) =>
        err instanceof ApiError &&
        err.status === 404 &&
        err.message === 'Not Found',
    )
  })
})
