import { useEffect, useRef, useState } from 'react'
import { getVolume, setVolume } from '../api/client'

/** Robot speaker volume (0-100). Sends one request when the slider is released. */
export function VolumeSlider() {
  const [volume, setVolumeState] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)
  const pending = useRef<number | null>(null)

  useEffect(() => {
    let cancelled = false
    getVolume()
      .then((r) => {
        if (!cancelled) setVolumeState(r.volume)
      })
      .catch(() => {
        if (!cancelled) setError('volume unavailable')
      })
    return () => {
      cancelled = true
    }
  }, [])

  const commit = () => {
    const v = pending.current
    if (v === null) return
    pending.current = null
    setVolume(v)
      .then((r) => {
        setVolumeState(r.volume)
        setError(null)
      })
      .catch((e: unknown) => setError(e instanceof Error ? e.message : 'could not set volume'))
  }

  return (
    <div className="volume-row">
      <label htmlFor="speaker-volume" className="volume-label">
        🔊 Volume
      </label>
      <input
        id="speaker-volume"
        type="range"
        min={0}
        max={100}
        step={5}
        value={volume ?? 0}
        disabled={volume === null}
        onChange={(e) => {
          const v = Number(e.target.value)
          pending.current = v
          setVolumeState(v)
        }}
        onPointerUp={commit}
        onKeyUp={commit}
        onTouchEnd={commit}
        onBlur={commit}
        className="volume-input"
      />
      <span className="volume-value" data-testid="volume-value">
        {volume === null ? '–' : `${volume}%`}
      </span>
      {error && <span className="volume-error">{error}</span>}
    </div>
  )
}
