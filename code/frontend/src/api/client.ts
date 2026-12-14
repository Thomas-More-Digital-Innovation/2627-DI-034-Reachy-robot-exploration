import type {
  HealthResponse,
  LookRequest,
  NudgeRequest,
  RobotState,
} from './types'

export const MJPEG_STREAM_URL = '/api/video/mjpeg'

async function extractErrorDetail(res: Response): Promise<string> {
  try {
    const data: unknown = await res.json()
    if (data && typeof data === 'object' && 'detail' in data) {
      const detail = (data as { detail: unknown }).detail
      if (typeof detail === 'string' && detail.trim().length > 0) {
        return detail
      }
      if (detail !== null && detail !== undefined) {
        return JSON.stringify(detail)
      }
    }
  } catch {
    // Ignore non-JSON error bodies and fall back to HTTP status text.
  }

  return res.statusText || `HTTP ${res.status}`
}

async function apiRequest<T>(path: string, init?: RequestInit): Promise<T> {
  const headers: Record<string, string> = {
    Accept: 'application/json',
  }
  if (init?.body !== undefined) {
    headers['Content-Type'] = 'application/json'
  }

  const res = await fetch(path, {
    ...init,
    headers: {
      ...headers,
      ...(init?.headers as Record<string, string> | undefined),
    },
  })

  if (!res.ok) {
    const detail = await extractErrorDetail(res)
    throw new Error(detail)
  }

  return (await res.json()) as T
}

export function getHealth(): Promise<HealthResponse> {
  return apiRequest<HealthResponse>('/api/health', { method: 'GET' })
}

export function getRobotState(): Promise<RobotState> {
  return apiRequest<RobotState>('/api/robot/state', { method: 'GET' })
}

export function wakeRobot(): Promise<RobotState> {
  return apiRequest<RobotState>('/api/robot/wake', { method: 'POST' })
}

export function sleepRobot(): Promise<RobotState> {
  return apiRequest<RobotState>('/api/robot/sleep', { method: 'POST' })
}

export function lookRobot(request: LookRequest): Promise<RobotState> {
  return apiRequest<RobotState>('/api/robot/look', {
    method: 'POST',
    body: JSON.stringify(request),
  })
}

export function nudgeRobot(request: NudgeRequest): Promise<RobotState> {
  return apiRequest<RobotState>('/api/robot/nudge', {
    method: 'POST',
    body: JSON.stringify(request),
  })
}

export function stopRobot(): Promise<RobotState> {
  return apiRequest<RobotState>('/api/robot/stop', { method: 'POST' })
}
