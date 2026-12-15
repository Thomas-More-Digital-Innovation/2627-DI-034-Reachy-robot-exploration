import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { StateWsMessage } from '../../api/types'
import type { StateWsListener, StateWsSubscribe } from '../../api/useRobotState'
import { VoicePanel } from '../VoicePanel'

function createWsBus() {
  const listeners = new Set<StateWsListener>()
  const subscribe: StateWsSubscribe = (listener) => {
    listeners.add(listener)
    return () => {
      listeners.delete(listener)
    }
  }
  const emit = (message: StateWsMessage) => {
    act(() => {
      for (const listener of listeners) {
        listener(message)
      }
    })
  }
  return { subscribe, emit }
}

describe('VoicePanel', () => {
  let fetchMock: ReturnType<typeof vi.fn>

  beforeEach(() => {
    fetchMock = vi.fn().mockImplementation((url: string) => {
      if (url === '/api/voice/state') {
        return Promise.resolve(
          new Response(JSON.stringify({ state: 'idle', history: [] }), {
            status: 200,
          }),
        )
      }
      if (url === '/api/voice/ptt/start') {
        return Promise.resolve(
          new Response(JSON.stringify({ state: 'listening' }), { status: 200 }),
        )
      }
      if (url === '/api/voice/ptt/stop') {
        return Promise.resolve(
          new Response(
            JSON.stringify({ state: 'thinking', turn_id: 'turn-1' }),
            { status: 200 },
          ),
        )
      }
      if (url === '/api/voice/cancel') {
        return Promise.resolve(
          new Response(JSON.stringify({ state: 'idle' }), { status: 200 }),
        )
      }
      if (url === '/api/voice/say') {
        return Promise.resolve(
          new Response(JSON.stringify({ state: 'speaking' }), { status: 200 }),
        )
      }
      if (url === '/api/voice/reset') {
        return Promise.resolve(new Response(JSON.stringify({}), { status: 200 }))
      }
      if (url === '/api/voice/listen') {
        return Promise.resolve(
          new Response(JSON.stringify({ state: 'idle', listening: true }), {
            status: 200,
          }),
        )
      }
      return Promise.resolve(new Response('{}', { status: 200 }))
    })
    vi.stubGlobal('fetch', fetchMock)
  })

  afterEach(() => {
    vi.useRealTimers()
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  const callsFor = (path: string) =>
    fetchMock.mock.calls.filter(([url]) => url === path)

  it('hold-to-talk: pointerdown calls ptt/start once and pointerup calls ptt/stop once', async () => {
    const { subscribe } = createWsBus()
    render(<VoicePanel subscribe={subscribe} />)

    const pttBtn = screen.getByRole('button', {
      name: 'Hold to talk (Space)',
    })

    // Pointer leave while not holding must NOT trigger stop
    fireEvent.pointerLeave(pttBtn)
    expect(callsFor('/api/voice/ptt/stop')).toHaveLength(0)

    fireEvent.pointerDown(pttBtn, { button: 0 })
    await waitFor(() => {
      expect(callsFor('/api/voice/ptt/start')).toHaveLength(1)
    })

    // Repeated pointerUp / pointerLeave only triggers stop once
    fireEvent.pointerUp(pttBtn)
    fireEvent.pointerLeave(pttBtn)

    await waitFor(() => {
      expect(callsFor('/api/voice/ptt/stop')).toHaveLength(1)
    })
    expect(callsFor('/api/voice/ptt/start')).toHaveLength(1)
  })

  it('Space key starts on keydown (ignoring repeat), stops on keyup, and is ignored when an input has focus', async () => {
    const { subscribe } = createWsBus()
    render(<VoicePanel subscribe={subscribe} />)

    // Space keydown starts PTT once
    fireEvent.keyDown(window, { key: ' ', code: 'Space', repeat: false })
    fireEvent.keyDown(window, { key: ' ', code: 'Space', repeat: true })

    await waitFor(() => {
      expect(callsFor('/api/voice/ptt/start')).toHaveLength(1)
    })

    // Space keyup stops PTT once
    fireEvent.keyUp(window, { key: ' ', code: 'Space' })
    await waitFor(() => {
      expect(callsFor('/api/voice/ptt/stop')).toHaveLength(1)
    })

    // Focus the Say input -> Space key must be ignored
    const sayInput = screen.getByLabelText('Text to say')
    sayInput.focus()
    fireEvent.keyDown(sayInput, { key: ' ', code: 'Space', repeat: false })
    fireEvent.keyUp(sayInput, { key: ' ', code: 'Space' })

    expect(callsFor('/api/voice/ptt/start')).toHaveLength(1)
    expect(callsFor('/api/voice/ptt/stop')).toHaveLength(1)
  })

  it('shows loading hint until voice_ready, reflects state labels, supports Stop and barge-in', async () => {
    const { subscribe, emit } = createWsBus()
    render(<VoicePanel subscribe={subscribe} />)

    expect(screen.getByText('voice model loading…')).toBeInTheDocument()
    expect(
      screen.queryByRole('button', { name: 'Stop' }),
    ).not.toBeInTheDocument()

    emit({ type: 'voice_ready' })
    expect(screen.queryByText('voice model loading…')).not.toBeInTheDocument()

    emit({ type: 'voice_state', state: 'listening' })
    const listeningBtn = screen.getByRole('button', {
      name: 'Listening… release to send',
    })
    expect(listeningBtn).toHaveClass('voice-ptt-btn--listening')
    expect(
      screen.queryByRole('button', { name: 'Stop' }),
    ).not.toBeInTheDocument()

    emit({ type: 'voice_state', state: 'thinking' })
    expect(
      screen.getByRole('button', { name: 'Thinking…' }),
    ).toBeInTheDocument()
    const stopBtn = screen.getByRole('button', { name: 'Stop' })
    fireEvent.click(stopBtn)
    await waitFor(() => {
      expect(callsFor('/api/voice/cancel')).toHaveLength(1)
    })

    // Speaking allows barge-in via PTT
    emit({ type: 'voice_state', state: 'speaking' })
    const speakingBtn = screen.getByRole('button', {
      name: 'Speaking… press to interrupt',
    })
    expect(screen.getByRole('button', { name: 'Stop' })).toBeInTheDocument()
    fireEvent.pointerDown(speakingBtn, { button: 0 })
    await waitFor(() => {
      expect(callsFor('/api/voice/ptt/start')).toHaveLength(1)
    })
    fireEvent.pointerUp(speakingBtn)
  })

  it('merges partial assistant transcripts by turn_id, replaces on final, displays user message, and clears on reset', async () => {
    const { subscribe, emit } = createWsBus()
    render(<VoicePanel subscribe={subscribe} />)

    emit({
      type: 'transcript',
      turn_id: 'turn-42',
      role: 'user',
      text: 'What is photosynthesis?',
      final: true,
    })

    emit({
      type: 'transcript',
      turn_id: 'turn-42',
      role: 'assistant',
      text: 'Plants use',
      final: false,
    })

    expect(screen.getByText('What is photosynthesis?')).toBeInTheDocument()
    const partial1 = screen.getByText('Plants use')
    expect(partial1).toHaveClass('voice-msg-bubble--partial')

    // Growing partial updates the same entry in place
    emit({
      type: 'transcript',
      turn_id: 'turn-42',
      role: 'assistant',
      text: 'Plants use sunlight to',
      final: false,
    })

    expect(screen.queryByText('Plants use')).not.toBeInTheDocument()
    const partial2 = screen.getByText('Plants use sunlight to')
    expect(partial2).toHaveClass('voice-msg-bubble--partial')

    // Final replaces it and removes partial style
    emit({
      type: 'transcript',
      turn_id: 'turn-42',
      role: 'assistant',
      text: 'Plants use sunlight to make food.',
      final: true,
    })

    expect(
      screen.queryByText('Plants use sunlight to'),
    ).not.toBeInTheDocument()
    const finalMsg = screen.getByText('Plants use sunlight to make food.')
    expect(finalMsg).not.toHaveClass('voice-msg-bubble--partial')

    // Clear resets history on server and clears transcript list
    fireEvent.click(screen.getByRole('button', { name: 'Clear' }))
    await waitFor(() => {
      expect(callsFor('/api/voice/reset')).toHaveLength(1)
    })
    expect(
      screen.queryByText('What is photosynthesis?'),
    ).not.toBeInTheDocument()
    expect(screen.getByText('No conversation yet')).toBeInTheDocument()
  })

  it('renders turn metrics compactly under assistant message with endpoint host tooltip', () => {
    const { subscribe, emit } = createWsBus()
    render(<VoicePanel subscribe={subscribe} />)

    emit({
      type: 'transcript',
      turn_id: 'turn-7',
      role: 'assistant',
      text: 'Hello there!',
      final: true,
    })
    emit({
      type: 'turn_metrics',
      turn_id: 'turn-7',
      stt_ms: 320,
      llm_first_token_ms: 850,
      first_audio_ms: 1400,
      total_ms: 4200,
      llm_endpoint: 'http://192.168.1.50:11434/v1',
    })

    const metricsEl = screen.getByText(
      'STT 320 ms · LLM 850 ms · first audio 1.4 s · total 4.2 s',
    )
    expect(metricsEl).toBeInTheDocument()
    expect(metricsEl).toHaveAttribute('title', '192.168.1.50:11434')
  })

  it('shows voice_error and clears it after 6 seconds', () => {
    vi.useFakeTimers()
    const { subscribe, emit } = createWsBus()
    render(<VoicePanel subscribe={subscribe} />)

    emit({ type: 'voice_error', message: 'Microphone capture failed' })
    expect(screen.getByRole('alert')).toHaveTextContent(
      'Microphone capture failed',
    )

    act(() => {
      vi.advanceTimersByTime(5999)
    })
    expect(screen.getByRole('alert')).toHaveTextContent(
      'Microphone capture failed',
    )

    act(() => {
      vi.advanceTimersByTime(1)
    })
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('shows Voice not available and hides controls when /api/voice/state returns 404', async () => {
    fetchMock.mockImplementation((url: string) => {
      if (url === '/api/voice/state') {
        return Promise.resolve(
          new Response(JSON.stringify({ detail: 'Voice disabled' }), {
            status: 404,
            statusText: 'Not Found',
          }),
        )
      }
      return Promise.resolve(new Response('{}', { status: 200 }))
    })

    const { subscribe } = createWsBus()
    render(<VoicePanel subscribe={subscribe} />)

    expect(await screen.findByText('Voice not available')).toBeInTheDocument()
    expect(
      screen.queryByRole('button', { name: 'Hold to talk (Space)' }),
    ).not.toBeInTheDocument()
    expect(screen.queryByLabelText('Text to say')).not.toBeInTheDocument()

    // Space bar must do nothing when voice is unavailable
    fireEvent.keyDown(window, { key: ' ', code: 'Space' })
    expect(callsFor('/api/voice/ptt/start')).toHaveLength(0)
  })

  it('submits Say text to POST /api/voice/say and clears the input', async () => {
    const { subscribe } = createWsBus()
    render(<VoicePanel subscribe={subscribe} />)

    const input = screen.getByLabelText('Text to say') as HTMLInputElement
    const sayBtn = screen.getByRole('button', { name: 'Say' })
    expect(sayBtn).toBeDisabled()

    fireEvent.change(input, { target: { value: 'Good morning class!' } })
    expect(sayBtn).toBeEnabled()
    fireEvent.click(sayBtn)

    await waitFor(() => {
      expect(callsFor('/api/voice/say')).toHaveLength(1)
    })
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/voice/say',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({ text: 'Good morning class!' }),
      }),
    )
    await waitFor(() => {
      expect(input.value).toBe('')
    })
  })

  it('hydrates history from GET /api/voice/state and caps transcript to the last 50 entries', async () => {
    fetchMock.mockImplementation((url: string) => {
      if (url === '/api/voice/state') {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              state: 'speaking',
              history: [
                { role: 'user', content: 'Earlier question' },
                { role: 'assistant', content: 'Earlier answer' },
              ],
            }),
            { status: 200 },
          ),
        )
      }
      return Promise.resolve(new Response('{}', { status: 200 }))
    })

    const { subscribe, emit } = createWsBus()
    render(<VoicePanel subscribe={subscribe} />)

    expect(await screen.findByText('Earlier question')).toBeInTheDocument()
    expect(screen.getByText('Earlier answer')).toBeInTheDocument()
    // Non-idle initial state also clears the loading hint
    expect(screen.queryByText('voice model loading…')).not.toBeInTheDocument()

    // Emit 55 distinct entries -> only last 50 remain
    for (let i = 1; i <= 55; i++) {
      emit({
        type: 'transcript',
        turn_id: `t-${i}`,
        role: 'user',
        text: `Message ${i}`,
        final: true,
      })
    }

    expect(screen.queryByText('Earlier question')).not.toBeInTheDocument()
    expect(screen.queryByText('Message 5')).not.toBeInTheDocument()
    expect(screen.getByText('Message 6')).toBeInTheDocument()
    expect(screen.getByText('Message 55')).toBeInTheDocument()
  })

  it('hands-free toggle calls POST /api/voice/listen(true/false), updates label, and keeps PTT working', async () => {
    fetchMock.mockImplementation((url: string, init?: RequestInit) => {
      if (url === '/api/voice/state') {
        return Promise.resolve(
          new Response(JSON.stringify({ state: 'idle', history: [] }), {
            status: 200,
          }),
        )
      }
      if (url === '/api/voice/listen') {
        const body = JSON.parse(String(init?.body)) as { enabled: boolean }
        return Promise.resolve(
          new Response(
            JSON.stringify({ state: 'idle', listening: body.enabled }),
            { status: 200 },
          ),
        )
      }
      if (url === '/api/voice/ptt/start') {
        return Promise.resolve(
          new Response(JSON.stringify({ state: 'listening' }), { status: 200 }),
        )
      }
      if (url === '/api/voice/ptt/stop') {
        return Promise.resolve(
          new Response(
            JSON.stringify({ state: 'thinking', turn_id: 'turn-2' }),
            { status: 200 },
          ),
        )
      }
      return Promise.resolve(new Response('{}', { status: 200 }))
    })

    const { subscribe, emit } = createWsBus()
    render(<VoicePanel subscribe={subscribe} />)

    // Missing `listening` field in GET /api/voice/state defaults to off
    const toggle = screen.getByRole('switch', { name: 'Hands-free' })
    expect(toggle).toHaveAttribute('aria-checked', 'false')
    expect(
      screen.getByRole('button', { name: 'Hold to talk (Space)' }),
    ).toBeInTheDocument()

    // Toggle on -> POST /api/voice/listen { enabled: true }
    fireEvent.click(toggle)
    await waitFor(() => {
      expect(toggle).toHaveAttribute('aria-checked', 'true')
    })
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/voice/listen',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({ enabled: true }),
      }),
    )
    const handsFreePttBtn = screen.getByRole('button', {
      name: 'Listening… just talk',
    })
    expect(handsFreePttBtn).toHaveClass('voice-ptt-btn--handsfree')

    // PTT still works while hands-free is on
    fireEvent.pointerDown(handsFreePttBtn, { button: 0 })
    await waitFor(() => {
      expect(callsFor('/api/voice/ptt/start')).toHaveLength(1)
    })
    fireEvent.pointerUp(handsFreePttBtn)
    await waitFor(() => {
      expect(callsFor('/api/voice/ptt/stop')).toHaveLength(1)
    })

    // Return to idle, then toggle off -> POST /api/voice/listen { enabled: false }
    emit({ type: 'voice_state', state: 'idle' })
    fireEvent.click(toggle)
    await waitFor(() => {
      expect(toggle).toHaveAttribute('aria-checked', 'false')
    })
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/voice/listen',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({ enabled: false }),
      }),
    )
    expect(
      screen.getByRole('button', { name: 'Hold to talk (Space)' }),
    ).toBeInTheDocument()
  })

  it('shows speaking indicator on vad events and resets it when listening turns off', async () => {
    const { subscribe, emit } = createWsBus()
    render(<VoicePanel subscribe={subscribe} />)

    emit({ type: 'voice_listen', enabled: true })
    const toggle = screen.getByRole('switch', { name: 'Hands-free' })
    expect(toggle).toHaveAttribute('aria-checked', 'true')

    const pttBtn = screen.getByRole('button', { name: 'Listening… just talk' })
    expect(pttBtn).not.toHaveClass('voice-ptt-btn--user-speaking')

    emit({ type: 'vad', speech: true })
    expect(pttBtn).toHaveClass('voice-ptt-btn--user-speaking')

    emit({ type: 'vad', speech: false })
    expect(pttBtn).not.toHaveClass('voice-ptt-btn--user-speaking')

    // Turn speaking back on, then turn listening off -> speaking resets
    emit({ type: 'vad', speech: true })
    expect(pttBtn).toHaveClass('voice-ptt-btn--user-speaking')

    emit({ type: 'voice_listen', enabled: false })
    expect(toggle).toHaveAttribute('aria-checked', 'false')
    const idleBtn = screen.getByRole('button', { name: 'Hold to talk (Space)' })
    expect(idleBtn).not.toHaveClass('voice-ptt-btn--user-speaking')
  })

  it('initialises hands-free toggle from GET /api/voice/state listening field and surfaces errors', async () => {
    fetchMock.mockImplementation((url: string) => {
      if (url === '/api/voice/state') {
        return Promise.resolve(
          new Response(
            JSON.stringify({ state: 'idle', history: [], listening: true }),
            { status: 200 },
          ),
        )
      }
      if (url === '/api/voice/listen') {
        return Promise.resolve(
          new Response(JSON.stringify({ detail: 'VAD unavailable' }), {
            status: 503,
            statusText: 'Service Unavailable',
          }),
        )
      }
      return Promise.resolve(new Response('{}', { status: 200 }))
    })

    const { subscribe } = createWsBus()
    render(<VoicePanel subscribe={subscribe} />)

    const toggle = screen.getByRole('switch', { name: 'Hands-free' })
    await waitFor(() => {
      expect(toggle).toHaveAttribute('aria-checked', 'true')
    })
    expect(
      screen.getByRole('button', { name: 'Listening… just talk' }),
    ).toBeInTheDocument()

    // Error from POST /api/voice/listen appears via showError
    fireEvent.click(toggle)
    expect(await screen.findByRole('alert')).toHaveTextContent(
      'VAD unavailable',
    )
  })
})
