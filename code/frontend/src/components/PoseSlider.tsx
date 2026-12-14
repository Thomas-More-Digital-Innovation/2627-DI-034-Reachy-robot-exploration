import { useEffect, useRef, useState } from 'react'
import type { ChangeEvent } from 'react'

export interface PoseSliderProps {
  id: string
  label: string
  min: number
  max: number
  step?: number
  targetValue: number
  disabled: boolean
  onCommit: (value: number) => void | Promise<void>
}

export function PoseSlider({
  id,
  label,
  min,
  max,
  step = 1,
  targetValue,
  disabled,
  onCommit,
}: PoseSliderProps) {
  const [draftValue, setDraftValue] = useState<number | null>(null)
  const draftRef = useRef<number | null>(null)
  const mountedRef = useRef(true)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
    }
  }, [])

  const displayValue = !disabled && draftValue !== null ? draftValue : targetValue

  const handleChange = (event: ChangeEvent<HTMLInputElement>) => {
    if (disabled) {
      return
    }
    const next = Number(event.target.value)
    draftRef.current = next
    setDraftValue(next)
  }

  const commitIfPending = () => {
    if (draftRef.current === null) {
      return
    }
    if (disabled) {
      draftRef.current = null
      setDraftValue(null)
      return
    }
    const valueToCommit = draftRef.current
    draftRef.current = null
    void Promise.resolve(onCommit(valueToCommit)).finally(() => {
      if (mountedRef.current && draftRef.current === null) {
        setDraftValue(null)
      }
    })
  }

  return (
    <div className="slider-row">
      <div className="slider-header">
        <label htmlFor={id} className="slider-label">
          {label}
        </label>
        <span className="slider-value" data-testid={`${id}-value`}>
          {displayValue.toFixed(1)}°
        </span>
      </div>
      <div className="slider-track-row">
        <span className="slider-bound">{min}°</span>
        <input
          id={id}
          type="range"
          min={min}
          max={max}
          step={step}
          value={displayValue}
          disabled={disabled}
          onChange={handleChange}
          onPointerUp={commitIfPending}
          onKeyUp={commitIfPending}
          onTouchEnd={commitIfPending}
          onBlur={commitIfPending}
          className="slider-input"
        />
        <span className="slider-bound">{max}°</span>
      </div>
    </div>
  )
}
