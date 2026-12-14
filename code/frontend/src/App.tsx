import { useState } from 'react'
import {
  lookRobot,
  nudgeRobot,
  sleepRobot,
  stopRobot,
  wakeRobot,
} from './api/client'
import type { LookRequest, NudgeRequest } from './api/types'
import { useRobotState } from './api/useRobotState'
import { RobotPanel } from './components/RobotPanel'
import { VideoFeed } from './components/VideoFeed'
import { VisionPanel } from './components/VisionPanel'
import { VoicePanel } from './components/VoicePanel'
import './App.css'

type ConnectionColor = 'green' | 'orange' | 'red'

function getConnectionStatus(
  wsConnected: boolean,
  robotConnected: boolean,
): { color: ConnectionColor; label: string } {
  if (!wsConnected) {
    return { color: 'red', label: 'WebSocket disconnected' }
  }
  if (!robotConnected) {
    return { color: 'orange', label: 'Robot disconnected' }
  }
  return { color: 'green', label: 'Robot connected' }
}

function getErrorMessage(error: unknown): string {
  if (error instanceof Error) {
    return error.message
  }
  return String(error)
}

export function App() {
  const { state, connected: wsConnected, subscribe } = useRobotState()
  const [error, setError] = useState<string | null>(null)
  const [lifecyclePending, setLifecyclePending] = useState<
    'wake' | 'sleep' | null
  >(null)

  const connection = getConnectionStatus(wsConnected, state?.connected ?? false)

  const runAction = async (action: () => Promise<unknown>) => {
    try {
      setError(null)
      await action()
    } catch (err) {
      setError(getErrorMessage(err))
    }
  }

  const handleWake = () => {
    setLifecyclePending('wake')
    void runAction(wakeRobot).finally(() => {
      setLifecyclePending(null)
    })
  }

  const handleSleep = () => {
    setLifecyclePending('sleep')
    void runAction(sleepRobot).finally(() => {
      setLifecyclePending(null)
    })
  }

  const handleStop = () => {
    void runAction(stopRobot)
  }

  const handleLook = (request: LookRequest) => {
    return runAction(() => lookRobot(request))
  }

  const handleNudge = (request: NudgeRequest) => {
    return runAction(() => nudgeRobot(request))
  }

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="header-title-group">
          <h1>Reachy classroom assistant</h1>
          <span className="page-badge">Live</span>
        </div>
        <div className="connection-status" title={connection.label}>
          <span
            className={`connection-dot connection-dot--${connection.color}`}
            role="status"
            aria-label={connection.label}
          />
          <span className="connection-label">{connection.label}</span>
        </div>
      </header>

      {error !== null && (
        <div className="error-bar" role="alert">
          <span className="error-message">{error}</span>
          <button
            type="button"
            className="error-dismiss"
            aria-label="Dismiss error"
            onClick={() => setError(null)}
          >
            ×
          </button>
        </div>
      )}

      <main className="live-layout">
        <div className="left-column">
          <VideoFeed />
          <VoicePanel subscribe={subscribe} />
        </div>
        <div className="right-column">
          <VisionPanel
            subscribe={subscribe}
            robotAwake={state ? state.awake : undefined}
          />
          <RobotPanel
            state={state}
            lifecyclePending={lifecyclePending}
            onWake={handleWake}
            onSleep={handleSleep}
            onStop={handleStop}
            onLook={handleLook}
            onNudge={handleNudge}
          />
        </div>
      </main>
    </div>
  )
}

export default App
