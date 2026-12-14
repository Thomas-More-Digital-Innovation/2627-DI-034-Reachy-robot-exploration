import { useLimits } from '../api/useLimits'
import type { LookRequest, NudgeRequest, RobotState } from '../api/types'
import { PoseSlider } from './PoseSlider'

export interface RobotPanelProps {
  state: RobotState | null
  lifecyclePending: 'wake' | 'sleep' | null
  onWake: () => void
  onSleep: () => void
  onStop: () => void
  onLook: (request: LookRequest) => Promise<void>
  onNudge: (request: NudgeRequest) => Promise<void>
}

function formatDeg(value: number | undefined): string {
  return value === undefined ? '–' : `${value.toFixed(1)}°`
}

function formatDoa(state: RobotState | null): string {
  if (!state?.doa) {
    return '–'
  }
  const speech = state.doa.speech ? 'yes' : 'no'
  return `${state.doa.angle_deg.toFixed(1)}° (speech: ${speech})`
}

export function RobotPanel({
  state,
  lifecyclePending,
  onWake,
  onSleep,
  onStop,
  onLook,
  onNudge,
}: RobotPanelProps) {
  const limits = useLimits()
  const isLifecyclePending = lifecyclePending !== null
  const motionDisabled = !state || !state.awake || state.busy || isLifecyclePending
  const lifecycleDisabled = !state || isLifecyclePending || state.busy
  const stopDisabled = !state

  return (
    <aside className="robot-panel" aria-label="Robot controls">
      <div className="panel-header">
        <h2>Robot</h2>
        {isLifecyclePending && (
          <span className="working-indicator" role="status" aria-live="polite">
            <span className="spinner" aria-hidden="true" />
            <span>working…</span>
          </span>
        )}
      </div>

      <section className="panel-section" aria-label="Robot status">
        <dl className="status-grid">
          <div className="status-row">
            <dt>Motors</dt>
            <dd>{state ? state.motors : '–'}</dd>
          </div>
          <div className="status-row">
            <dt>Awake</dt>
            <dd>{state ? (state.awake ? 'Yes' : 'No') : '–'}</dd>
          </div>
          <div className="status-row">
            <dt>Busy</dt>
            <dd>{state ? (state.busy ? 'Yes' : 'No') : '–'}</dd>
          </div>
          <div
            className={`status-row${state?.conflict ? ' status-row--conflict' : ''}`}
          >
            <dt>Conflict</dt>
            <dd>{state?.conflict ?? '–'}</dd>
          </div>
          <div className="status-row">
            <dt>Message</dt>
            <dd>{state?.message ?? '–'}</dd>
          </div>
          <div className="status-row">
            <dt>DOA</dt>
            <dd>{formatDoa(state)}</dd>
          </div>
        </dl>
      </section>

      <section className="panel-section" aria-label="Robot pose">
        <h3 className="section-title">Pose</h3>
        <table className="pose-table">
          <thead>
            <tr>
              <th>Axis</th>
              <th>Present</th>
              <th>Target</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Body yaw</td>
              <td>{formatDeg(state?.present.body_yaw_deg)}</td>
              <td>{formatDeg(state?.target.body_yaw_deg)}</td>
            </tr>
            <tr>
              <td>Head yaw</td>
              <td>{formatDeg(state?.present.head_yaw_deg)}</td>
              <td>{formatDeg(state?.target.head_yaw_deg)}</td>
            </tr>
            <tr>
              <td>Head pitch</td>
              <td>{formatDeg(state?.present.head_pitch_deg)}</td>
              <td>{formatDeg(state?.target.head_pitch_deg)}</td>
            </tr>
          </tbody>
        </table>
      </section>

      <section className="panel-section" aria-label="Power and safety">
        <div className="action-buttons">
          <button
            type="button"
            className="btn btn-primary"
            disabled={lifecycleDisabled}
            onClick={onWake}
          >
            Wake
          </button>
          <button
            type="button"
            className="btn"
            disabled={lifecycleDisabled}
            onClick={onSleep}
          >
            Sleep
          </button>
          <button
            type="button"
            className="btn btn-danger"
            disabled={stopDisabled}
            onClick={onStop}
          >
            Stop
          </button>
        </div>
      </section>

      <section className="panel-section" aria-label="Look sliders">
        <h3 className="section-title">Look</h3>
        <div className="sliders-group">
          <PoseSlider
            id="slider-body-yaw"
            label="Body yaw"
            min={limits.body_yaw_deg.min}
            max={limits.body_yaw_deg.max}
            step={1}
            targetValue={state?.target.body_yaw_deg ?? 0}
            disabled={motionDisabled}
            onCommit={(value) => onLook({ body_yaw_deg: value })}
          />
          <PoseSlider
            id="slider-head-yaw"
            label="Head yaw"
            min={limits.head_yaw_deg.min}
            max={limits.head_yaw_deg.max}
            step={0.5}
            targetValue={state?.target.head_yaw_deg ?? 0}
            disabled={motionDisabled}
            onCommit={(value) => onLook({ head_yaw_deg: value })}
          />
          <PoseSlider
            id="slider-head-pitch"
            label="Head pitch"
            min={limits.head_pitch_deg.min}
            max={limits.head_pitch_deg.max}
            step={0.5}
            targetValue={state?.target.head_pitch_deg ?? 0}
            disabled={motionDisabled}
            onCommit={(value) => onLook({ head_pitch_deg: value })}
          />
        </div>
      </section>

      <section className="panel-section" aria-label="Nudge controls">
        <h3 className="section-title">Nudge</h3>
        <div className="nudge-pad">
          <div className="nudge-row">
            <button
              type="button"
              className="btn nudge-btn"
              disabled={motionDisabled}
              aria-label="Nudge head pitch up"
              title="Head pitch up (-3°)"
              onClick={() => void onNudge({ d_head_pitch_deg: -3 })}
            >
              ▲
            </button>
          </div>
          <div className="nudge-row nudge-row--middle">
            <button
              type="button"
              className="btn nudge-btn"
              disabled={motionDisabled}
              aria-label="Nudge body yaw left"
              title="Body yaw left (+5°)"
              onClick={() => void onNudge({ d_body_yaw_deg: 5 })}
            >
              ◀
            </button>
            <button
              type="button"
              className="btn nudge-btn nudge-btn--small"
              disabled={motionDisabled}
              aria-label="Nudge head yaw left"
              title="Head yaw left (+3°)"
              onClick={() => void onNudge({ d_head_yaw_deg: 3 })}
            >
              ◁
            </button>
            <button
              type="button"
              className="btn btn-center"
              disabled={motionDisabled}
              onClick={() =>
                void onLook({
                  body_yaw_deg: 0,
                  head_yaw_deg: 0,
                  head_pitch_deg: 0,
                })
              }
            >
              Center
            </button>
            <button
              type="button"
              className="btn nudge-btn nudge-btn--small"
              disabled={motionDisabled}
              aria-label="Nudge head yaw right"
              title="Head yaw right (-3°)"
              onClick={() => void onNudge({ d_head_yaw_deg: -3 })}
            >
              ▷
            </button>
            <button
              type="button"
              className="btn nudge-btn"
              disabled={motionDisabled}
              aria-label="Nudge body yaw right"
              title="Body yaw right (-5°)"
              onClick={() => void onNudge({ d_body_yaw_deg: -5 })}
            >
              ▶
            </button>
          </div>
          <div className="nudge-row">
            <button
              type="button"
              className="btn nudge-btn"
              disabled={motionDisabled}
              aria-label="Nudge head pitch down"
              title="Head pitch down (+3°)"
              onClick={() => void onNudge({ d_head_pitch_deg: 3 })}
            >
              ▼
            </button>
          </div>
        </div>
        <p className="nudge-legend">
          ◀ ▶ body ±5° · ◁ ▷ head ±3° · ▲ ▼ pitch ∓3°
        </p>
      </section>
    </aside>
  )
}
