import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { VolumeSlider } from '../VolumeSlider'

describe('VolumeSlider', () => {
  const fetchMock = vi.fn()

  beforeEach(() => {
    fetchMock.mockImplementation((_url: string, init?: RequestInit) => {
      const body = init?.body ? (JSON.parse(String(init.body)) as { volume: number }) : null
      const volume = body ? body.volume : 70
      return Promise.resolve(new Response(JSON.stringify({ volume }), { status: 200 }))
    })
    vi.stubGlobal('fetch', fetchMock)
  })
  afterEach(() => {
    vi.unstubAllGlobals()
    fetchMock.mockReset()
  })

  it('loads the current volume and sets it once on release', async () => {
    render(<VolumeSlider />)
    await waitFor(() => expect(screen.getByTestId('volume-value')).toHaveTextContent('70%'))
    const slider = screen.getByLabelText(/Volume/) as HTMLInputElement

    fireEvent.change(slider, { target: { value: '40' } })
    fireEvent.change(slider, { target: { value: '35' } })
    const posts = () => fetchMock.mock.calls.filter(([, init]) => (init as RequestInit | undefined)?.method === 'POST')
    expect(posts()).toHaveLength(0)

    fireEvent.pointerUp(slider)
    await waitFor(() => expect(posts()).toHaveLength(1))
    expect(JSON.parse(String((posts()[0][1] as RequestInit).body))).toEqual({ volume: 35 })
    await waitFor(() => expect(screen.getByTestId('volume-value')).toHaveTextContent('35%'))
  })
})
