import { afterEach, describe, expect, it } from 'vitest'
import { useDashboardStore } from './dashboardStore'
import type { TrainingMetric, EpochSummary } from '../types'

// Reset store after each test so tests are isolated
afterEach(() => {
  useDashboardStore.getState().clearMetrics()
  useDashboardStore.getState().clearLogs()
  useDashboardStore.getState().resetInference()
})

describe('dashboardStore', () => {
  describe('initial state', () => {
    it('has correct default training status', () => {
      const state = useDashboardStore.getState()
      expect(state.trainingStatus.is_training).toBe(false)
      expect(state.trainingStatus.current_epoch).toBe(0)
      expect(state.trainingStatus.total_epochs).toBe(0)
    })

    it('has empty metric arrays', () => {
      const state = useDashboardStore.getState()
      expect(state.metrics.loss).toEqual([])
      expect(state.metrics.val_loss).toEqual([])
      expect(state.metrics.learning_rate).toEqual([])
      expect(state.metrics.accuracy).toEqual([])
      expect(state.metrics.val_accuracy).toEqual([])
    })

    it('is not connected by default', () => {
      expect(useDashboardStore.getState().isConnected).toBe(false)
    })

    it('has default inference config', () => {
      const { inferenceConfig } = useDashboardStore.getState()
      expect(inferenceConfig.mode).toBe('embedding')
      expect(inferenceConfig.batch_size).toBe(32)
      expect(inferenceConfig.n_clusters).toBe(2)
    })
  })

  describe('addMetric', () => {
    it('appends a metric to the correct list', () => {
      const metric: TrainingMetric = {
        metric: 'loss',
        value: 0.5,
        step: 1,
        timestamp: Date.now(),
      }
      useDashboardStore.getState().addMetric(metric)

      expect(useDashboardStore.getState().metrics.loss).toHaveLength(1)
      expect(useDashboardStore.getState().metrics.loss[0]).toEqual(metric)
    })

    it('respects the history limit of 1000', () => {
      const metrics: TrainingMetric[] = Array.from({ length: 1010 }, (_, i) => ({
        metric: 'loss',
        value: i,
        step: i,
        timestamp: Date.now(),
      }))

      for (const m of metrics) {
        useDashboardStore.getState().addMetric(m)
      }

      expect(useDashboardStore.getState().metrics.loss).toHaveLength(1000)
      // Should have dropped the oldest entries
      expect(useDashboardStore.getState().metrics.loss[0].value).toBe(10)
      expect(useDashboardStore.getState().metrics.loss[999].value).toBe(1009)
    })
  })

  describe('addEpochSummary', () => {
    it('appends epoch summaries', () => {
      const summary: EpochSummary = {
        epoch: 1,
        train_loss: 0.3,
        val_loss: 0.4,
        learning_rate: 0.001,
        duration: 120,
        timestamp: Date.now(),
      }
      useDashboardStore.getState().addEpochSummary(summary)

      expect(useDashboardStore.getState().epochSummaries).toHaveLength(1)
      expect(useDashboardStore.getState().epochSummaries[0].epoch).toBe(1)
    })
  })

  describe('training lifecycle', () => {
    it('startTraining sets training status correctly', () => {
      useDashboardStore.getState().startTraining({
        script: 'finetune',
        epochs: 50,
        batch_size: 32,
        learning_rate: 0.001,
        output_path: '/tmp/out',
      })

      const state = useDashboardStore.getState()
      expect(state.trainingStatus.is_training).toBe(true)
      expect(state.trainingStatus.total_epochs).toBe(50)
    })

    it('stopTraining sets is_training to false', () => {
      useDashboardStore.getState().startTraining({
        script: 'finetune',
        epochs: 50,
        batch_size: 32,
        learning_rate: 0.001,
        output_path: '/tmp/out',
      })
      useDashboardStore.getState().stopTraining()

      expect(useDashboardStore.getState().trainingStatus.is_training).toBe(false)
    })
  })

  describe('clearMetrics', () => {
    it('resets all metrics and related state to defaults', () => {
      const metric: TrainingMetric = { metric: 'loss', value: 1, step: 1, timestamp: Date.now() }
      useDashboardStore.getState().addMetric(metric)
      useDashboardStore.getState().setGradientNorms({
        layer_names: ['fc1'],
        norms: [1.0],
        step: 1,
        epoch: 1,
      })
      useDashboardStore.getState().addEpochSummary({
        epoch: 1,
        train_loss: 0.5,
        learning_rate: 0.001,
        duration: 60,
        timestamp: Date.now(),
      })

      useDashboardStore.getState().clearMetrics()

      const state = useDashboardStore.getState()
      expect(state.metrics.loss).toEqual([])
      expect(state.gradientNorms).toBeNull()
      expect(state.embeddings).toBeNull()
      expect(state.clusterResult).toBeNull()
      expect(state.confusionMatrix).toBeNull()
      expect(state.classMetrics).toEqual([])
      expect(state.parameterStats).toEqual([])
      expect(state.epochSummaries).toEqual([])
      expect(state.trainingLogs).toEqual([])
    })
  })

  describe('inference actions', () => {
    it('setInferenceConfig merges partial config', () => {
      const state = useDashboardStore.getState()
      state.setInferenceConfig({ batch_size: 64, mode: 'classification' })

      const updated = useDashboardStore.getState().inferenceConfig
      expect(updated.batch_size).toBe(64)
      expect(updated.mode).toBe('classification')
      expect(updated.n_clusters).toBe(2) // preserved default
    })

    it('resetInference restores defaults', () => {
      useDashboardStore.getState().setInferenceConfig({ batch_size: 128 })
      useDashboardStore.getState().setInferenceRunning(true)
      useDashboardStore.getState().setInferenceHasErrors(true)

      useDashboardStore.getState().resetInference()

      const state = useDashboardStore.getState()
      expect(state.inferenceConfig.batch_size).toBe(32)
      expect(state.inferenceIsRunning).toBe(false)
      expect(state.inferenceHasErrors).toBe(false)
      expect(state.inferencePredictions).toEqual([])
      expect(state.inferenceProgress).toBeNull()
    })
  })

  describe('training logs', () => {
    it('addTrainingLog appends logs', () => {
      useDashboardStore.getState().addTrainingLog({
        job_id: 'job-1',
        message: 'Training started',
        level: 'info',
        timestamp: Date.now(),
      })

      expect(useDashboardStore.getState().trainingLogs).toHaveLength(1)
    })

    it('clearLogs empties the log list', () => {
      useDashboardStore.getState().addTrainingLog({
        job_id: 'job-1',
        message: 'log1',
        level: 'info',
        timestamp: Date.now(),
      })
      useDashboardStore.getState().clearLogs()
      expect(useDashboardStore.getState().trainingLogs).toEqual([])
    })
  })

  describe('setIsConnected', () => {
    it('toggles connection status', () => {
      useDashboardStore.getState().setIsConnected(true)
      expect(useDashboardStore.getState().isConnected).toBe(true)

      useDashboardStore.getState().setIsConnected(false)
      expect(useDashboardStore.getState().isConnected).toBe(false)
    })
  })
})
