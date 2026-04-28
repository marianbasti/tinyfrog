import { useEffect, useRef, useCallback } from 'react'
import { useDashboardStore } from '../store/dashboardStore'

const WS_URL = (import.meta as any).env?.VITE_WS_URL || 'ws://localhost:8000/ws'
const RECONNECT_BASE_DELAY = 1000
const MAX_RECONNECT_DELAY = 30000

export function useWebSocket() {
  const wsRef = useRef<WebSocket | null>(null)
  const reconnectTimeoutRef = useRef<number | null>(null)
  const reconnectAttemptsRef = useRef(0)
  const storeRef = useRef(useDashboardStore.getState())

  // Always point to the latest store state (avoids stale closure issues)
  useEffect(() => {
    storeRef.current = useDashboardStore.getState()
  }, [])

  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return
    if (wsRef.current?.readyState === WebSocket.CONNECTING) return

    const ws = new WebSocket(WS_URL)
    wsRef.current = ws

    ws.onopen = () => {
      console.log('[WebSocket] Connected')
      storeRef.current.setIsConnected(true)
      reconnectAttemptsRef.current = 0 // reset on successful connect
    }

    ws.onclose = () => {
      console.log('[WebSocket] Disconnected')
      storeRef.current.setIsConnected(false)

      const delay = Math.min(
        RECONNECT_BASE_DELAY * Math.pow(2, reconnectAttemptsRef.current),
        MAX_RECONNECT_DELAY
      )
      reconnectAttemptsRef.current++
      console.log(`[WebSocket] Reconnecting in ${delay}ms (attempt ${reconnectAttemptsRef.current})`)

      reconnectTimeoutRef.current = window.setTimeout(() => {
        connect()
      }, delay)
    }

    ws.onmessage = (event) => {
      try {
        const message = JSON.parse(event.data)
        const { event: eventName, payload } = message
        const store = storeRef.current

        switch (eventName) {
          case 'metric:update':
            store.addMetric(payload)
            break
          case 'metric:gradient_norms':
            store.setGradientNorms(payload)
            break
          case 'embedding:update':
            store.setEmbeddings(payload)
            break
          case 'cluster:results':
            store.setClusterResult(payload)
            break
          case 'metric:confusion_matrix':
            store.setConfusionMatrix(payload)
            break
          case 'metric:class_metrics':
            store.setClassMetrics(payload)
            break
          case 'model:parameters':
            store.setParameterStats(payload)
            break
          case 'epoch:complete':
            store.addEpochSummary(payload)
            break
          case 'training:started':
            store.setTrainingStatus({
              is_training: true,
              current_epoch: 0,
              total_epochs: payload.config?.epochs || 100,
              current_step: 0,
              config: payload.config
            })
            break
          case 'training:stopped':
            store.setTrainingStatus({
              is_training: false,
              current_epoch: 0,
              total_epochs: 0,
              current_step: 0
            })
            break
          case 'training:log':
            store.addTrainingLog(payload)
            break
          case 'inference:progress':
            store.setInferenceProgress(payload)
            break
          case 'inference:complete':
            store.setInferenceRunning(false)
            if (payload.total_errors > 0) {
              store.setInferenceHasErrors(true)
            }
            break
          case 'inference:embeddings':
            store.setEmbeddings({
              embeddings: payload.embeddings,
              labels: payload.labels,
              sample_paths: payload.sample_paths,
              epoch: 0,
              reduction_method: 'none',
            })
            store.setInferenceProgress({
              processed: payload.total_processed,
              total: payload.total_processed,
              percent: 100,
              mode: 'embedding',
            })
            break
          case 'inference:predictions':
            store.setInferencePredictions(payload.predictions)
            store.setInferenceProgress({
              processed: payload.total_processed,
              total: payload.total_processed,
              percent: 100,
              mode: 'classification',
            })
            break
        }
      } catch (e) {
        console.error('Failed to parse WebSocket message:', e)
      }
    }
  }, [])

  useEffect(() => {
    connect()

    return () => {
      if (reconnectTimeoutRef.current) {
        clearTimeout(reconnectTimeoutRef.current)
      }
      wsRef.current?.close()
    }
  }, [connect])

  const emit = useCallback((event: string, payload: any) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ event, payload }))
    }
  }, [])

  return { isConnected: wsRef.current?.readyState === WebSocket.OPEN, emit }
}
