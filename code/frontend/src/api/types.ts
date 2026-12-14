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

export const POSE_LIMITS = {
  body_yaw_deg: { min: -90, max: 90 },
  head_yaw_deg: { min: -45, max: 45 },
  head_pitch_deg: { min: -30, max: 15 }, // + = look down; capped so the head can't hit the body
} as const
