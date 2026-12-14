import { useCallback, useEffect, useRef, useState } from 'react'
import {
  ApiError,
  cancelVisionEnroll,
  deleteVisionTeacher,
  enrollVisionTeacher,
  getVisionStatus,
  getVisionTeachers,
  setVisionMode,
} from './client'
import type {
  FollowMode,
  StateWsMessage,
  TeacherInfo,
  TrackState,
  VisionStatus,
} from './types'
import type { StateWsSubscribe } from './useRobotState'

function getErrorMessage(error: unknown): string {
  if (error instanceof Error) {
    return error.message
  }
  return String(error)
}

export function isFollowMode(value: unknown): value is FollowMode {
  return value === 'off' || value === 'teacher' || value === 'any_face'
}

export function isTrackState(value: unknown): value is TrackState {
  return (
    value === 'idle' ||
    value === 'searching' ||
    value === 'locked' ||
    value === 'lost'
  )
}

export function isVisionStatus(value: unknown): value is VisionStatus {
  if (!value || typeof value !== 'object') {
    return false
  }
  const obj = value as Record<string, unknown>
  return isFollowMode(obj.mode) && isTrackState(obj.state)
}

export interface UseVisionResult {
  available: boolean
  status: VisionStatus | null
  enrolling: string | null
  teachers: TeacherInfo[]
  error: string | null
  enrolledNotice: string | null
  enrollPending: boolean
  deletingName: string | null
  setMode: (mode: FollowMode) => Promise<void>
  enroll: (name: string, seconds?: number) => Promise<boolean>
  cancelEnroll: () => Promise<void>
  deleteTeacher: (name: string) => Promise<void>
}

export function useVision(subscribe: StateWsSubscribe): UseVisionResult {
  const [available, setAvailable] = useState(true)
  const [status, setStatus] = useState<VisionStatus | null>(null)
  const [localEnrolling, setLocalEnrolling] = useState<string | null>(null)
  const [teachers, setTeachers] = useState<TeacherInfo[]>([])
  const [error, setError] = useState<string | null>(null)
  const [enrolledNotice, setEnrolledNotice] = useState<string | null>(null)
  const [enrollPending, setEnrollPending] = useState(false)
  const [deletingName, setDeletingName] = useState<string | null>(null)

  const receivedWsStatusRef = useRef(false)
  const mountedRef = useRef(true)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
    }
  }, [])

  const refreshTeachers = useCallback(async () => {
    try {
      const list = await getVisionTeachers()
      if (mountedRef.current && Array.isArray(list)) {
        setTeachers(list)
      }
    } catch (err) {
      if (
        mountedRef.current &&
        !(err instanceof ApiError && err.status === 404)
      ) {
        setError(getErrorMessage(err))
      }
    }
  }, [])

  useEffect(() => {
    let cancelled = false

    getVisionStatus()
      .then((res) => {
        if (cancelled) {
          return
        }
        setAvailable(true)
        if (!receivedWsStatusRef.current && isVisionStatus(res)) {
          setStatus(res)
        }
        void refreshTeachers()
      })
      .catch((err: unknown) => {
        if (cancelled) {
          return
        }
        if (err instanceof ApiError && err.status === 404) {
          setAvailable(false)
        }
      })

    return () => {
      cancelled = true
    }
  }, [refreshTeachers])

  useEffect(() => {
    const handleMessage = (msg: StateWsMessage) => {
      switch (msg.type) {
        case 'vision_status':
          receivedWsStatusRef.current = true
          setAvailable(true)
          setLocalEnrolling(null)
          if (isVisionStatus(msg.status)) {
            setStatus(msg.status)
          }
          break
        case 'vision_enrolled':
          setError(null)
          setLocalEnrolling(null)
          setStatus((prev) => (prev ? { ...prev, enrolling: null } : prev))
          setEnrolledNotice(
            `✓ ${msg.name} toegevoegd (${msg.samples} samples)`,
          )
          void refreshTeachers()
          break
        case 'vision_error':
          setEnrolledNotice(null)
          setLocalEnrolling(null)
          setError(msg.message)
          break
        default:
          break
      }
    }

    return subscribe(handleMessage)
  }, [subscribe, refreshTeachers])

  const setMode = useCallback(async (mode: FollowMode) => {
    try {
      setError(null)
      const next = await setVisionMode(mode)
      if (mountedRef.current && isVisionStatus(next)) {
        setStatus(next)
      }
    } catch (err) {
      if (mountedRef.current) {
        setError(getErrorMessage(err))
      }
    }
  }, [])

  const enroll = useCallback(
    async (name: string, seconds = 12): Promise<boolean> => {
      const trimmed = name.trim()
      if (trimmed.length === 0) {
        return false
      }
      setError(null)
      setEnrolledNotice(null)
      setEnrollPending(true)
      try {
        const res = await enrollVisionTeacher({ name: trimmed, seconds })
        if (!mountedRef.current) {
          return false
        }
        const enrollingName =
          res && typeof res.enrolling === 'string' ? res.enrolling : trimmed
        setLocalEnrolling(enrollingName)
        setStatus((prev) =>
          prev ? { ...prev, enrolling: enrollingName } : prev,
        )
        return true
      } catch (err) {
        if (mountedRef.current) {
          setError(getErrorMessage(err))
        }
        return false
      } finally {
        if (mountedRef.current) {
          setEnrollPending(false)
        }
      }
    },
    [],
  )

  const cancelEnroll = useCallback(async () => {
    try {
      setError(null)
      await cancelVisionEnroll()
      if (mountedRef.current) {
        setLocalEnrolling(null)
        setStatus((prev) => (prev ? { ...prev, enrolling: null } : prev))
      }
    } catch (err) {
      if (mountedRef.current) {
        setError(getErrorMessage(err))
      }
    }
  }, [])

  const deleteTeacher = useCallback(async (name: string) => {
    setError(null)
    setDeletingName(name)
    try {
      await deleteVisionTeacher(name)
      if (mountedRef.current) {
        setTeachers((prev) => prev.filter((t) => t.name !== name))
      }
    } catch (err) {
      if (mountedRef.current) {
        setError(getErrorMessage(err))
      }
    } finally {
      if (mountedRef.current) {
        setDeletingName(null)
      }
    }
  }, [])

  const enrolling = status?.enrolling ?? localEnrolling

  return {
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
  }
}
