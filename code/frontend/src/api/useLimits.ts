import { useEffect, useState } from 'react'
import { POSE_LIMITS } from './types'

export type PoseLimits = {
  -readonly [K in keyof typeof POSE_LIMITS]: { min: number; max: number }
}

type RawLimits = Partial<Record<keyof typeof POSE_LIMITS, [number, number]>>

function isRange(v: unknown): v is [number, number] {
  return Array.isArray(v) && v.length === 2 && v.every((x) => typeof x === 'number') && v[0] < v[1]
}

/** Slider ranges from GET /api/robot/limits (config/robot.yaml); falls back to POSE_LIMITS. */
export function useLimits(): PoseLimits {
  const [limits, setLimits] = useState<PoseLimits>({ ...POSE_LIMITS })

  useEffect(() => {
    let cancelled = false
    fetch('/api/robot/limits')
      .then((r) => (r.ok ? (r.json() as Promise<RawLimits>) : null))
      .then((raw) => {
        if (cancelled || !raw || typeof raw !== 'object') return
        const next: PoseLimits = { ...POSE_LIMITS }
        for (const key of Object.keys(POSE_LIMITS) as (keyof typeof POSE_LIMITS)[]) {
          const range = raw[key]
          if (isRange(range)) next[key] = { min: range[0], max: range[1] }
        }
        setLimits(next)
      })
      .catch(() => {
        /* keep defaults */
      })
    return () => {
      cancelled = true
    }
  }, [])

  return limits
}
