import { type FormEvent, useState } from 'react'
import type { FollowMode, TrackState, VisionStatus } from '../api/types'
import type { StateWsSubscribe } from '../api/useRobotState'
import { useVision } from '../api/useVision'

export interface VisionPanelProps {
  subscribe: StateWsSubscribe
  robotAwake?: boolean
}

const MODE_OPTIONS: { mode: FollowMode; label: string }[] = [
  { mode: 'off', label: 'Off' },
  { mode: 'teacher', label: 'Follow teacher' },
  { mode: 'any_face', label: 'Follow any face' },
]

const ENROLL_SECONDS = 12

function formatStateBadge(status: VisionStatus | null): {
  state: TrackState
  label: string
} {
  const state: TrackState = status?.state ?? 'idle'
  if (state === 'locked') {
    const name = status?.target_name
    const similarity = status?.similarity
    if (name && typeof similarity === 'number') {
      return { state, label: `${name} ${similarity.toFixed(2)}` }
    }
    if (name) {
      return { state, label: name }
    }
    return { state, label: 'locked' }
  }
  return { state, label: state }
}

function formatFps(status: VisionStatus | null): string {
  if (!status || typeof status.fps !== 'number') {
    return '– fps'
  }
  return `${status.fps.toFixed(1)} fps`
}

export function VisionPanel({ subscribe, robotAwake }: VisionPanelProps) {
  const {
    available,
    status,
    enrolling,
    teachers,
    error,
    enrolledNotice,
    enrollPending,
    deletingName,
    setMode,
    enroll,
    cancelEnroll,
    deleteTeacher,
  } = useVision(subscribe)

  const [teacherName, setTeacherName] = useState('')

  const badge = formatStateBadge(status)
  const currentMode: FollowMode = status?.mode ?? 'off'
  const isEnrolling = enrolling !== null
  const noTeachers = teachers.length === 0

  const handleEnrollSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    const trimmed = teacherName.trim()
    if (trimmed.length === 0 || isEnrolling || enrollPending) {
      return
    }
    void enroll(trimmed, ENROLL_SECONDS).then((ok) => {
      if (ok) {
        setTeacherName('')
      }
    })
  }

  const handleDeleteClick = (name: string) => {
    if (!window.confirm(`Delete teacher "${name}"?`)) {
      return
    }
    void deleteTeacher(name)
  }

  return (
    <section className="vision-panel" aria-label="Face following controls">
      <div className="panel-header">
        <div className="vision-title-group">
          <h2>Follow</h2>
          {available && (
            <span
              className={`vision-state-badge vision-state-badge--${badge.state}`}
            >
              {badge.label}
            </span>
          )}
        </div>
        {available && (
          <span className="vision-fps" aria-label="Vision frame rate">
            {formatFps(status)}
          </span>
        )}
      </div>

      {!available ? (
        <p className="vision-unavailable" role="status">
          Face recognition not available
        </p>
      ) : (
        <>
          <div
            className="vision-mode-group"
            role="group"
            aria-label="Follow mode"
          >
            {MODE_OPTIONS.map(({ mode, label }) => {
              const isActive = currentMode === mode
              const isDisabled = mode === 'teacher' && noTeachers
              return (
                <button
                  key={mode}
                  type="button"
                  className={`vision-mode-btn${isActive ? ' vision-mode-btn--active' : ''}`}
                  aria-pressed={isActive}
                  disabled={isDisabled}
                  title={isDisabled ? 'Enroll a teacher first' : undefined}
                  onClick={() => void setMode(mode)}
                >
                  {label}
                </button>
              )
            })}
          </div>

          {robotAwake === false && (
            <p className="vision-asleep-hint" role="status">
              Wake the robot to start following
            </p>
          )}

          {error !== null && (
            <p className="vision-error" role="alert">
              {error}
            </p>
          )}

          {enrolledNotice !== null && (
            <p className="vision-success" role="status">
              {enrolledNotice}
            </p>
          )}

          {isEnrolling && (
            <div
              className="vision-enroll-box"
              role="region"
              aria-label="Face enrollment progress"
            >
              <div className="vision-enroll-header">
                <span className="vision-enroll-title">
                  Enrolling {enrolling}…
                </span>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => void cancelEnroll()}
                >
                  Cancel
                </button>
              </div>
              <p className="vision-enroll-instruction">
                Kijk naar de robot en draai je hoofd langzaam links en rechts
              </p>
              {status?.message && (
                <p className="vision-enroll-hint" role="status">
                  {status.message}
                </p>
              )}
            </div>
          )}

          <div className="panel-section">
            <h3 className="section-title">Teachers</h3>
            {teachers.length === 0 ? (
              <p className="vision-teachers-empty">No teachers enrolled yet</p>
            ) : (
              <ul className="vision-teacher-list">
                {teachers.map((teacher) => (
                  <li key={teacher.name} className="vision-teacher-item">
                    <div className="vision-teacher-info">
                      <span className="vision-teacher-name">
                        {teacher.name}
                      </span>
                      <span className="vision-teacher-meta">
                        {teacher.samples} samples · {teacher.updated}
                      </span>
                    </div>
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={deletingName === teacher.name}
                      title={`Delete ${teacher.name}`}
                      onClick={() => handleDeleteClick(teacher.name)}
                    >
                      Delete
                    </button>
                  </li>
                ))}
              </ul>
            )}

            <form
              className="vision-enroll-form"
              aria-label="Add teacher"
              onSubmit={handleEnrollSubmit}
            >
              <label
                htmlFor="vision-teacher-name"
                className="vision-enroll-label"
              >
                Add teacher
              </label>
              <div className="vision-enroll-row">
                <input
                  id="vision-teacher-name"
                  type="text"
                  className="vision-enroll-input"
                  placeholder="Name"
                  value={teacherName}
                  disabled={isEnrolling || enrollPending}
                  onChange={(e) => setTeacherName(e.target.value)}
                />
                <button
                  type="submit"
                  className="btn btn-primary btn-sm"
                  disabled={
                    isEnrolling ||
                    enrollPending ||
                    teacherName.trim().length === 0
                  }
                >
                  Scan my face
                </button>
              </div>
            </form>
          </div>

          <p className="vision-privacy-note">
            Alleen een wiskundige vingerafdruk van het gezicht wordt lokaal
            bewaard, geen foto&apos;s.
          </p>
        </>
      )}
    </section>
  )
}
