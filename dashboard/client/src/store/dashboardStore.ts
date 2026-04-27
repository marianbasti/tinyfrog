import { create } from 'zustand'
import type { DashboardState } from '../types'

const METRIC_HISTORY_LIMIT = 1000
const LOG_HISTORY_LIMIT = 500

export const useDashboardStore = create<DashboardState>((set) => ({
  trainingStatus: {
    is_training: false,
    current_epoch: 0,
    total_epochs: 0,
    current_step: 0
  },
  metrics: {
    loss: [],
    val_loss: [],
    learning_rate: [],
    accuracy: [],
    val_accuracy: []
  },
  gradientNorms: null,
  embeddings: null,
  clusterResult: null,
  confusionMatrix: null,
  classMetrics: [],
  parameterStats: [],
  epochSummaries: [],
  isConnected: false,
  reductionMethod: 'umap',
  trainingJob: null,
  trainingLogs: [],
  
  setTrainingStatus: (status) => set({ trainingStatus: status }),
  
  addMetric: (metric) => set((state) => {
    const metricList = state.metrics[metric.metric] || []
    const updated = [...metricList, metric].slice(-METRIC_HISTORY_LIMIT)
    return {
      metrics: {
        ...state.metrics,
        [metric.metric]: updated
      }
    }
  }),
  
  setGradientNorms: (norms) => set({ gradientNorms: norms }),
  
  setEmbeddings: (data) => set({ embeddings: data }),
  
  setClusterResult: (result) => set({ clusterResult: result }),
  
  setConfusionMatrix: (data) => set({ confusionMatrix: data }),
  
  setClassMetrics: (metrics) => set({ classMetrics: metrics }),
  
  setParameterStats: (stats) => set({ parameterStats: stats }),
  
  addEpochSummary: (summary) => set((state) => ({
    epochSummaries: [...state.epochSummaries, summary].slice(-100)
  })),
  
  setIsConnected: (connected) => set({ isConnected: connected }),
  
  setReductionMethod: (method) => set({ reductionMethod: method }),
  
  startTraining: (config) => set({
    trainingStatus: {
      is_training: true,
      current_epoch: 0,
      total_epochs: config.epochs || 100,
      current_step: 0,
      config: config
    }
  }),
  
  stopTraining: () => set((state) => ({
    trainingStatus: {
      ...state.trainingStatus,
      is_training: false
    }
  })),
  
  setTrainingJob: (job) => set({ trainingJob: job }),
  
  addTrainingLog: (log) => set((state) => ({
    trainingLogs: [...state.trainingLogs, log].slice(-LOG_HISTORY_LIMIT)
  })),
  
  clearLogs: () => set({ trainingLogs: [] }),
  
  clearMetrics: () => set({
    metrics: {
      loss: [],
      val_loss: [],
      learning_rate: [],
      accuracy: [],
      val_accuracy: []
    },
    gradientNorms: null,
    embeddings: null,
    clusterResult: null,
    confusionMatrix: null,
    classMetrics: [],
    parameterStats: [],
    epochSummaries: [],
    trainingLogs: []
  })
}))
