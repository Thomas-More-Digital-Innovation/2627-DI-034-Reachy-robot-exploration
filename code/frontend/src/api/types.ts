export interface Pose {
  body_yaw_deg: number
  head_yaw_deg: number
  head_pitch_deg: number
} // head_yaw relative to body, + = robot's left; pitch + = look down

export interface Doa {
  angle_deg: number
  speech: boolean
} // 0 left, 90 front, 180 right

export interface RobotState {
  connected: boolean
  motors: 'enabled' | 'disabled' | 'unknown'
  awake: boolean
  busy: boolean
  conflict: string | null
  present: Pose
  target: Pose
  doa: Doa | null
  message: string | null
  ts: number
}

export interface LookRequest {
  body_yaw_deg?: number | null
  head_yaw_deg?: number | null
  head_pitch_deg?: number | null
}

export interface NudgeRequest {
  d_body_yaw_deg?: number
  d_head_yaw_deg?: number
  d_head_pitch_deg?: number
}

export interface HealthResponse {
  status: string
  robot: {
    connected: boolean
  }
  version: string
}

export interface RobotStateWsMessage {
  type: 'robot_state'
  state: RobotState
}

export type VoiceState = 'idle' | 'listening' | 'thinking' | 'speaking'

export type TranscriptRole = 'user' | 'assistant'

export interface VoiceHistoryEntry {
  role: TranscriptRole
  content: string
}

export interface VoiceStateResponse {
  state: VoiceState
  history: VoiceHistoryEntry[]
  listening?: boolean
}

export interface VoiceListenResponse {
  state: VoiceState
  listening: boolean
}

export interface VoicePttStartResponse {
  state: VoiceState
}

export interface VoicePttStopResponse {
  state: VoiceState
  turn_id: string | null
}

export interface VoiceCancelResponse {
  state: VoiceState
}

export interface VoiceSayRequest {
  text: string
}

export interface VoiceSayResponse {
  state: VoiceState
}

export type VoiceResetResponse = Record<string, unknown>

export interface TurnMetrics {
  turn_id: string
  stt_ms: number | null
  llm_first_token_ms: number | null
  first_audio_ms: number | null
  total_ms: number | null
  llm_endpoint: string | null
}

export interface TranscriptEntry {
  id: string
  turn_id: string | null
  role: TranscriptRole
  text: string
  final: boolean
}

export interface VoiceStateWsMessage {
  type: 'voice_state'
  state: VoiceState
}

export interface TranscriptWsMessage {
  type: 'transcript'
  turn_id: string
  role: TranscriptRole
  text: string
  final: boolean
}

export interface TurnMetricsWsMessage extends TurnMetrics {
  type: 'turn_metrics'
}

export interface VoiceErrorWsMessage {
  type: 'voice_error'
  message: string
}

export interface VoiceReadyWsMessage {
  type: 'voice_ready'
}

export interface VoiceListenWsMessage {
  type: 'voice_listen'
  enabled: boolean
}

export interface VadWsMessage {
  type: 'vad'
  speech: boolean
}

export type FollowMode = 'off' | 'teacher' | 'any_face'
export type TrackState = 'idle' | 'searching' | 'locked' | 'lost'

export interface Target {
  u: number
  v: number
  frame_ts: number
  track_id: number
  name: string | null
}

export interface FaceView {
  track_id: number
  box: [number, number, number, number]
  label: string | null
  similarity: number | null
  is_target: boolean
}

export interface VisionStatus {
  mode: FollowMode
  state: TrackState
  target: Target | null
  target_name: string | null
  similarity: number | null
  faces: FaceView[]
  frame_size: [number, number] | null
  fps: number
  enrolling: string | null
  message: string | null
  ts: number
}

export interface TeacherInfo {
  name: string
  samples: number
  updated: string
}

export interface VisionModeRequest {
  mode: FollowMode
}

export interface VisionEnrollRequest {
  name: string
  seconds?: number
}

export interface VisionEnrollResponse {
  enrolling: string
}

export interface VisionStatusWsMessage {
  type: 'vision_status'
  status: VisionStatus
}

export interface VisionEnrolledWsMessage {
  type: 'vision_enrolled'
  name: string
  samples: number
}

export interface VisionErrorWsMessage {
  type: 'vision_error'
  message: string
}

export type StateWsMessage =
  | RobotStateWsMessage
  | VoiceStateWsMessage
  | TranscriptWsMessage
  | TurnMetricsWsMessage
  | VoiceErrorWsMessage
  | VoiceReadyWsMessage
  | VoiceListenWsMessage
  | VadWsMessage
  | VisionStatusWsMessage
  | VisionEnrolledWsMessage
  | VisionErrorWsMessage

export const POSE_LIMITS = {
  body_yaw_deg: { min: -90, max: 90 },
  head_yaw_deg: { min: -45, max: 45 },
  head_pitch_deg: { min: -30, max: 15 }, // + = look down; capped so the head can't hit the body
} as const
