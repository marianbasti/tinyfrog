import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { renderHook } from '@testing-library/react'
import { useDashboardStore } from '../store/dashboardStore'

// --- Controllable Mock WebSocket ---
const testState = {
  instances: [] as MockWS[],
}

class MockWS {
  static OPEN = 1
  static CONNECTING = 0
  static CLOSED = 3

  url: string
  onopen: (() => void) | null = null
  onclose: (() => void) | null = null
  onmessage: ((event: MessageEvent) => void) | null = null
  onerror: (() => void) | null = null
  _readyState = 0 // CONNECTING

  constructor(url: string) {
    this.url = url
    testState.instances.push(this)
  }

  send(data: string) {
    return data
  }

  close() {
    this._readyState = 3
    this.onclose?.()
  }

  open() {
    this._readyState = 1
    this.onopen?.()
  }

  dispatchMessage(data: string) {
    this.onmessage?.({ data } as MessageEvent)
  }

  get readyState() {
    return this._readyState
  }
}

// Stub WebSocket on BOTH globalThis and window (jsdom has separate objects)
vi.stubGlobal('WebSocket', MockWS as any)

// Also set on the jsdom window object
vi.doMock('ws', () => ({}))

// Now import the hook
import { useWebSocket } from './useWebSocket'

beforeEach(() => {
  testState.instances = []
  useDashboardStore.getState().clearMetrics()
  useDashboardStore.getState().clearLogs()
  useDashboardStore.getState().resetInference()
  useDashboardStore.getState().setIsConnected(false)
  vi.spyOn(console, 'log').mockImplementation(() => {})
})

afterEach(() => {
  for (const ws of testState.instances) {
    ws.close()
  }
})

describe('useWebSocket', () => {
  describe('message routing', () => {
    it('routes metric:update to store.addMetric', () => {
      renderHook(() => useWebSocket())
      const ws = testState.instances[0]
      expect(ws).toBeDefined()
      ws!.open()

      ws!.dispatchMessage(JSON.stringify({
        event: 'metric:update',
        payload: { metric: 'loss', value: 0.25, step: 42, timestamp: Date.now() },
      }))

      expect(useDashboardStore.getState().metrics.loss).toHaveLength(1)
      expect(useDashboardStore.getState().metrics.loss[0].value).toBe(0.25)
    })

    it('routes training:started to set training status', () => {
      renderHook(() => useWebSocket())
      const ws = testState.instances[0]!
      ws.open()

      ws.dispatchMessage(JSON.stringify({
        event: 'training:started',
        payload: { config: { epochs: 50 } },
      }))

      expect(useDashboardStore.getState().trainingStatus.is_training).toBe(true)
      expect(useDashboardStore.getState().trainingStatus.total_epochs).toBe(50)
    })

    it('routes training:stopped to clear training status', () => {
      renderHook(() => useWebSocket())
      const ws = testState.instances[0]!
      ws.open()

      ws.dispatchMessage(JSON.stringify({ event: 'training:stopped', payload: {} }))
      expect(useDashboardStore.getState().trainingStatus.is_training).toBe(false)
    })

    it('routes epoch:complete to add epoch summary', () => {
      renderHook(() => useWebSocket())
      const ws = testState.instances[0]!
      ws.open()

      ws.dispatchMessage(JSON.stringify({
        event: 'epoch:complete',
        payload: {
          epoch: 5, train_loss: 0.3, val_loss: 0.4,
          learning_rate: 0.001, duration: 120, timestamp: Date.now(),
        },
      }))

      expect(useDashboardStore.getState().epochSummaries).toHaveLength(1)
      expect(useDashboardStore.getState().epochSummaries[0].epoch).toBe(5)
    })

    it('routes training:log to add training log', () => {
      renderHook(() => useWebSocket())
      const ws = testState.instances[0]!
      ws.open()

      ws.dispatchMessage(JSON.stringify({
        event: 'training:log',
        payload: { job_id: 'job-1', message: 'Epoch done', level: 'info', timestamp: Date.now() },
      }))

      expect(useDashboardStore.getState().trainingLogs).toHaveLength(1)
      expect(useDashboardStore.getState().trainingLogs[0].message).toBe('Epoch done')
    })
  })

  describe('inference events', () => {
    it('handles inference:complete with errors', () => {
      renderHook(() => useWebSocket())
      const ws = testState.instances[0]!
      ws.open()

      ws.dispatchMessage(JSON.stringify({
        event: 'inference:complete',
        payload: { total_errors: 3 },
      }))

      expect(useDashboardStore.getState().inferenceIsRunning).toBe(false)
      expect(useDashboardStore.getState().inferenceHasErrors).toBe(true)
    })

    it('handles inference:complete without errors', () => {
      renderHook(() => useWebSocket())
      const ws = testState.instances[0]!
      ws.open()

      ws.dispatchMessage(JSON.stringify({
        event: 'inference:complete',
        payload: { total_errors: 0 },
      }))

      expect(useDashboardStore.getState().inferenceIsRunning).toBe(false)
      expect(useDashboardStore.getState().inferenceHasErrors).toBe(false)
    })

    it('handles inference:embeddings', () => {
      renderHook(() => useWebSocket())
      const ws = testState.instances[0]!
      ws.open()

      ws.dispatchMessage(JSON.stringify({
        event: 'inference:embeddings',
        payload: {
          embeddings: [[1, 2, 3], [4, 5, 6]],
          labels: [0, 1],
          sample_paths: ['/a.wav', '/b.wav'],
          total_processed: 2,
        },
      }))

      const state = useDashboardStore.getState()
      expect(state.embeddings).not.toBeNull()
      expect(state.embeddings?.embeddings).toHaveLength(2)
      expect(state.inferenceProgress?.percent).toBe(100)
    })

    it('handles inference:predictions', () => {
      renderHook(() => useWebSocket())
      const ws = testState.instances[0]!
      ws.open()

      ws.dispatchMessage(JSON.stringify({
        event: 'inference:predictions',
        payload: {
          predictions: [{
            file: '/a.wav', filename: 'a.wav', predicted_class: 0,
            predicted_label: 'cat', confidence: 0.9,
            probabilities: [0.9, 0.1], true_label: 0, correct: true,
          }],
          total_processed: 1,
        },
      }))

      const state = useDashboardStore.getState()
      expect(state.inferencePredictions).toHaveLength(1)
      expect(state.inferenceProgress?.mode).toBe('classification')
    })
  })

  describe('connection state', () => {
    it('sets isConnected to true on open', () => {
      renderHook(() => useWebSocket())
      const ws = testState.instances[0]!
      ws.open()
      expect(useDashboardStore.getState().isConnected).toBe(true)
    })

    it('sets isConnected to false on close', () => {
      renderHook(() => useWebSocket())
      const ws = testState.instances[0]!
      ws.open()
      ws.close()
      expect(useDashboardStore.getState().isConnected).toBe(false)
    })
  })

  describe('emit', () => {
    it('sends messages when connected', () => {
      const { result } = renderHook(() => useWebSocket())
      const ws = testState.instances[0]!
      ws.open()

      const sendSpy = vi.spyOn(ws, 'send')
      result.current.emit('start_training', { epochs: 10 })
      expect(sendSpy).toHaveBeenCalledWith(
        JSON.stringify({ event: 'start_training', payload: { epochs: 10 } })
      )
    })

    it('does not send when not connected', () => {
      const { result } = renderHook(() => useWebSocket())
      const ws = testState.instances[0]!
      // Don't open — readyState is CONNECTING (0)

      const sendSpy = vi.spyOn(ws, 'send')
      result.current.emit('start_training', { epochs: 10 })
      expect(sendSpy).not.toHaveBeenCalled()
    })
  })

  describe('error handling', () => {
    it('handles malformed JSON gracefully', () => {
      const consoleSpy = vi.spyOn(console, 'error').mockImplementation(() => {})
      renderHook(() => useWebSocket())
      const ws = testState.instances[0]!
      ws.open()

      expect(() => ws.dispatchMessage('{invalid json}')).not.toThrow()
      consoleSpy.mockRestore()
    })
  })
})
