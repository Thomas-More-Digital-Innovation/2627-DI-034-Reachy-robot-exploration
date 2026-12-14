import { useEffect, useRef, useState } from 'react'
import { MJPEG_STREAM_URL } from '../api/client'

const RETRY_INTERVAL_MS = 5000

export function VideoFeed() {
  const [hasError, setHasError] = useState(false)
  const [retryCount, setRetryCount] = useState(0)
  const retryTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)

  useEffect(() => {
    return () => {
      if (retryTimerRef.current !== null) {
        clearTimeout(retryTimerRef.current)
        retryTimerRef.current = null
      }
    }
  }, [])

  const scheduleRetry = () => {
    if (retryTimerRef.current !== null) {
      clearTimeout(retryTimerRef.current)
    }
    retryTimerRef.current = setTimeout(() => {
      retryTimerRef.current = null
      setRetryCount((count) => count + 1)
      setHasError(false)
    }, RETRY_INTERVAL_MS)
  }

  const handleError = () => {
    setHasError(true)
    scheduleRetry()
  }

  const handleLoad = () => {
    if (retryTimerRef.current !== null) {
      clearTimeout(retryTimerRef.current)
      retryTimerRef.current = null
    }
    setHasError(false)
  }

  const src =
    retryCount === 0
      ? MJPEG_STREAM_URL
      : `${MJPEG_STREAM_URL}?retry=${retryCount}`

  return (
    <section className="video-section" aria-label="Live video">
      <div className="video-frame">
        {hasError ? (
          <div className="video-fallback" role="status">
            <span>No video</span>
          </div>
        ) : (
          <img
            src={src}
            alt="Live robot camera feed"
            className="video-img"
            onError={handleError}
            onLoad={handleLoad}
          />
        )}
      </div>
    </section>
  )
}
