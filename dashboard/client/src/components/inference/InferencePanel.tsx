import { useCallback, useRef } from 'react'
import { useWebSocket } from '../../hooks/useWebSocket'
import { useDashboardStore } from '../../store/dashboardStore'
import { useToast } from '../../context/ToastContext'
import { InferenceConfig } from './InferenceConfig'
import { InferenceResults } from './InferenceResults'

const API_BASE = (import.meta as any).env?.VITE_API_URL || 'http://localhost:8000'

export function InferencePanel() {
  useWebSocket()
  const {
    inferenceConfig,
    inferenceIsRunning,
    setInferenceRunning,
    setInferenceProgress,
    setInferenceHasErrors,
    setEmbeddings,
    setClusterResult,
    setInferencePredictions,
    setConfusionMatrix,
    setClassMetrics,
  } = useDashboardStore()
  const { toast } = useToast()
  const isRunningRef = useRef(false)

  const handleRun = useCallback(async () => {
    if (isRunningRef.current || !inferenceConfig.model_path || !inferenceConfig.data_path) return
    isRunningRef.current = true
    setInferenceRunning(true)
    setInferenceHasErrors(false)
    setInferenceProgress(null)

    try {
      // Send via REST API (simpler for bulk operations)
      const response = await fetch(`${API_BASE}/api/inference/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          paths: [inferenceConfig.data_path],
          mode: inferenceConfig.mode,
          batch_size: inferenceConfig.batch_size,
          max_samples: inferenceConfig.max_samples,
        }),
      })

      const data = await response.json()

      if (data.error) {
        toast(`Inference failed: ${data.error}`, 'error')
        setInferenceHasErrors(true)
        setInferenceRunning(false)
        isRunningRef.current = false
        return
      }

      // Process results
      if (inferenceConfig.mode === 'embedding' && data.embeddings) {
        setEmbeddings({
          embeddings: data.embeddings,
          labels: data.labels || undefined,
          sample_paths: data.sample_paths || undefined,
          epoch: 0,
          reduction_method: 'none',
        })
        setInferenceProgress({
          processed: data.total_processed || 0,
          total: data.total_processed || 0,
          percent: 100,
          mode: 'embedding',
        })

        // Auto-cluster embeddings if we have enough samples
        if (data.embeddings.length >= 4) {
          try {
            const clusterResponse = await fetch(`${API_BASE}/api/inference/cluster`, {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                method: inferenceConfig.cluster_method,
                n_clusters: inferenceConfig.n_clusters,
              }),
            })
            if (clusterResponse.ok) {
              const clusterData = await clusterResponse.json()
              setClusterResult(clusterData)
            }
          } catch {
            // clustering is optional
          }
        }

        toast(`Extracted ${data.total_processed} embeddings`, 'success')
      }

      if (inferenceConfig.mode === 'classification' && data.predictions) {
        setInferencePredictions(data.predictions)
        setInferenceProgress({
          processed: data.total_processed || 0,
          total: data.total_processed || 0,
          percent: 100,
          mode: 'classification',
        })

        // Compute confusion matrix if ground truth labels are available
        const withLabels = data.predictions.filter((p: any) => p.correct !== null)
        if (withLabels.length >= 2 && data.class_names) {
          // Build confusion matrix
          const classCount = data.class_names.length
          const matrix = Array.from({ length: classCount }, () => Array(classCount).fill(0))
          withLabels.forEach((p: any) => {
            if (p.true_label >= 0 && p.predicted_class >= 0) {
              matrix[p.true_label][p.predicted_class]++
            }
          })
          setConfusionMatrix({
            matrix,
            classNames: data.class_names,
            epoch: 0,
          })

          // Compute per-class metrics
          const classMetrics: any[] = []
          for (let c = 0; c < classCount; c++) {
            const tp = withLabels.filter((p: any) => p.true_label === c && p.predicted_class === c).length
            const fp = withLabels.filter((p: any) => p.true_label !== c && p.predicted_class === c).length
            const fn = withLabels.filter((p: any) => p.true_label === c && p.predicted_class !== c).length
            const precision = tp + fp > 0 ? tp / (tp + fp) : 0
            const recall = tp + fn > 0 ? tp / (tp + fn) : 0
            const f1 = precision + recall > 0 ? 2 * precision * recall / (precision + recall) : 0
            classMetrics.push({
              class_name: data.class_names[c] || `class_${c}`,
              precision,
              recall,
              f1_score: f1,
              support: tp + fn,
              epoch: 0,
            })
          }
          setClassMetrics(classMetrics)
        }

        const accuracy = withLabels.length > 0
          ? (withLabels.filter((p: any) => p.correct === true).length / withLabels.length * 100).toFixed(1)
          : 'N/A'
        toast(`Classified ${data.total_processed} samples (${accuracy}% accuracy)`, 'success')
      }

      if (data.total_errors > 0) {
        setInferenceHasErrors(true)
      }
    } catch (err: any) {
      toast(`Failed to run inference: ${err.message}`, 'error')
      setInferenceHasErrors(true)
    } finally {
      setInferenceRunning(false)
      isRunningRef.current = false
    }
  }, [inferenceConfig, setInferenceRunning, setInferenceProgress, setInferenceHasErrors, toast, setEmbeddings, setClusterResult, setInferencePredictions, setConfusionMatrix, setClassMetrics])

  return (
    <div className="space-y-6">
      <InferenceConfig onRun={handleRun} isRunning={inferenceIsRunning} />
      <InferenceResults mode={inferenceConfig.mode} />
    </div>
  )
}
