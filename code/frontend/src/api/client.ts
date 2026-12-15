import type {
  FollowMode,
  HealthResponse,
  LookRequest,
  NudgeRequest,
  RobotState,
  TeacherInfo,
  VisionEnrollRequest,
  VisionEnrollResponse,
  VisionStatus,
  VoiceCancelResponse,
  VoiceListenResponse,
  VoicePttStartResponse,
  VoicePttStopResponse,
  VoiceResetResponse,
  VoiceSayRequest,
  VoiceSayResponse,
  VoiceStateResponse,
} from './types'

export const MJPEG_STREAM_URL = '/api/video/mjpeg'

export class ApiError extends Error {
  readonly status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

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
    throw new ApiError(detail, res.status)
  }

  if (res.status === 204) {
    return undefined as T
  }

  const text = await res.text()
  if (text.length === 0) {
    return undefined as T
  }

  return JSON.parse(text) as T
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

export function getVoiceState(): Promise<VoiceStateResponse> {
  return apiRequest<VoiceStateResponse>('/api/voice/state', { method: 'GET' })
}

export function startVoicePtt(): Promise<VoicePttStartResponse> {
  return apiRequest<VoicePttStartResponse>('/api/voice/ptt/start', {
    method: 'POST',
  })
}

export function stopVoicePtt(): Promise<VoicePttStopResponse> {
  return apiRequest<VoicePttStopResponse>('/api/voice/ptt/stop', {
    method: 'POST',
  })
}

export function cancelVoice(): Promise<VoiceCancelResponse> {
  return apiRequest<VoiceCancelResponse>('/api/voice/cancel', {
    method: 'POST',
  })
}

export function sayVoice(request: VoiceSayRequest): Promise<VoiceSayResponse> {
  return apiRequest<VoiceSayResponse>('/api/voice/say', {
    method: 'POST',
    body: JSON.stringify(request),
  })
}

export function resetVoice(): Promise<VoiceResetResponse> {
  return apiRequest<VoiceResetResponse>('/api/voice/reset', {
    method: 'POST',
  })
}

export function setVoiceListen(enabled: boolean): Promise<VoiceListenResponse> {
  return apiRequest<VoiceListenResponse>('/api/voice/listen', {
    method: 'POST',
    body: JSON.stringify({ enabled }),
  })
}

export interface VolumeResponse {
  volume: number | null
}

export function getVolume(): Promise<VolumeResponse> {
  return apiRequest<VolumeResponse>('/api/robot/volume')
}

export function setVolume(volume: number): Promise<VolumeResponse> {
  return apiRequest<VolumeResponse>('/api/robot/volume', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ volume }),
  })
}

export interface VoiceReferenceInfo {
  exists: boolean
  duration_s: number
  updated: string | null
}

export function getVoiceReference(): Promise<VoiceReferenceInfo> {
  return apiRequest<VoiceReferenceInfo>('/api/voice/reference')
}

export function uploadVoiceReference(audio: Blob): Promise<VoiceReferenceInfo> {
  return apiRequest<VoiceReferenceInfo>('/api/voice/reference', {
    method: 'POST',
    headers: { 'Content-Type': audio.type || 'application/octet-stream' },
    body: audio,
  })
}

export function deleteVoiceReference(): Promise<VoiceReferenceInfo> {
  return apiRequest<VoiceReferenceInfo>('/api/voice/reference', { method: 'DELETE' })
}

export function getVisionStatus(): Promise<VisionStatus> {
  return apiRequest<VisionStatus>('/api/vision/status', { method: 'GET' })
}

export function setVisionMode(mode: FollowMode): Promise<VisionStatus> {
  return apiRequest<VisionStatus>('/api/vision/mode', {
    method: 'POST',
    body: JSON.stringify({ mode }),
  })
}

export function enrollVisionTeacher(
  request: VisionEnrollRequest,
): Promise<VisionEnrollResponse> {
  return apiRequest<VisionEnrollResponse>('/api/vision/enroll', {
    method: 'POST',
    body: JSON.stringify(request),
  })
}

export function cancelVisionEnroll(): Promise<void> {
  return apiRequest<void>('/api/vision/enroll/cancel', { method: 'POST' })
}

export function getVisionTeachers(): Promise<TeacherInfo[]> {
  return apiRequest<TeacherInfo[]>('/api/vision/teachers', { method: 'GET' })
}

export function deleteVisionTeacher(name: string): Promise<void> {
  return apiRequest<void>(
    `/api/vision/teachers/${encodeURIComponent(name)}`,
    { method: 'DELETE' },
  )
}
