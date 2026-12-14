import { render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { READ_ALOUD_TEXT, VoiceReference } from '../VoiceReference'

describe('VoiceReference', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('shows the read-aloud text and the saved recording status', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(() =>
        Promise.resolve(
          new Response(JSON.stringify({ exists: true, duration_s: 31.5, updated: '2026-12-14 11:00' }), {
            status: 200,
          }),
        ),
      ),
    )
    render(<VoiceReference />)
    expect(screen.getByText(READ_ALOUD_TEXT)).toBeInTheDocument()
    await waitFor(() => expect(screen.getByText(/recorded \(31.5 s/)).toBeInTheDocument())
    expect(screen.getByRole('button', { name: /Delete/ })).toBeInTheDocument()
  })

  it('shows "not recorded" when there is no reference', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(() => Promise.resolve(new Response(JSON.stringify({ exists: false, duration_s: 0, updated: null })))),
    )
    render(<VoiceReference />)
    await waitFor(() => expect(screen.getByText('not recorded')).toBeInTheDocument())
  })
})
