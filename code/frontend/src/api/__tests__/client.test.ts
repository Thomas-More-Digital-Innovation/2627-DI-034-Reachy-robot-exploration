import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  getHealth,
  getRobotState,
  lookRobot,
  nudgeRobot,
  sleepRobot,
  stopRobot,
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
})
