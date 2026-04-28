export interface MetricPoint {
  step: number
  value: number
  timestamp: number
  epoch?: number
}

export interface TrainingMetric {
  metric: string
  value: number
  step: number
  epoch?: number
  timestamp: number
}

export interface GradientNorms {
  layer_names: string[]
  norms: number[]
  step: number
  epoch: number
}

export interface EmbeddingData {
  embeddings: number[][]
  labels?: number[]
  sample_paths?: string[]
  epoch: number
  reduction_method: string
}

export interface ClusterResult {
  labels: number[]
  n_clusters: number
  method: string
  silhouette_score?: number
  inertia?: number
}

export interface ConfusionMatrixData {
  matrix: number[][]
  classNames: string[]
  epoch: number
}

export interface ClassMetrics {
  class_name: string
  precision: number
  recall: number
  f1_score: number
  support: number
  epoch: number
}

export interface EpochSummary {
  epoch: number
  train_loss: number
  val_loss?: number
  train_acc?: number
  val_acc?: number
  learning_rate: number
  duration: number
  timestamp: number
}

export interface ParameterStats {
  layer_name: string
  mean: number
  std: number
  min: number
  max: number
  sparsity?: number
}

export interface TrainingStatus {
  is_training: boolean
  current_epoch: number
  total_epochs: number
  current_step: number
  config?: Record<string, any>
}

export interface WebSocketMessage {
  event: string
  payload: any
}

export type ReductionMethod = 'umap' | 'tsne' | 'pca'

export type VisualizationType = 
  | 'loss_curve'
  | 'confusion_matrix'
  | 'roc_curve'
  | 'embedding_2d'
  | 'embedding_3d'
  | 'parameter_histogram'

export interface TrainingConfig {
  script: 'finetune' | 'pretrain'
  epochs: number
  batch_size: number
  learning_rate: number
  data_path?: string
  frog_dir?: string
  noise_dir?: string
  pretrained_path?: string
  output_path: string
  embedding_dim?: number
  use_attention?: boolean
  chunk_duration?: number
  sample_rate?: number
  n_mels?: number
  val_split?: number
}

export interface TrainingJob {
  id: string
  status: 'pending' | 'running' | 'completed' | 'failed'
  config: TrainingConfig
  started_at?: string
  completed_at?: string
  error?: string
}

export interface TrainingLog {
  job_id: string
  message: string
  level: 'info' | 'warning' | 'error'
  timestamp: number
}

export interface TrainingPreset {
  id: number
  name: string
  config: TrainingConfig
  created_at: number
  is_default: boolean
}

export interface InferenceModelInfo {
  name: string
  path: string
  model_type: string
  embedding_dim: number
  use_attention: boolean
  num_classes: number
  size: number
}

export interface InferencePrediction {
  file: string
  filename: string
  predicted_class: number
  predicted_label: string
  confidence: number
  probabilities: number[]
  true_label: number
  correct: boolean | null
}

export interface InferenceProgress {
  processed: number
  total: number
  percent: number
  mode: string
}

export interface InferenceConfig {
  model_path: string
  mode: 'embedding' | 'classification'
  data_path: string
  batch_size: number
  max_samples: number
  chunk_duration: number
  cluster_method: string
  n_clusters: number
}

export interface DashboardState {
  trainingStatus: TrainingStatus
  metrics: Record<string, MetricPoint[]>
  gradientNorms: GradientNorms | null
  embeddings: EmbeddingData | null
  clusterResult: ClusterResult | null
  confusionMatrix: ConfusionMatrixData | null
  classMetrics: ClassMetrics[]
  parameterStats: ParameterStats[]
  epochSummaries: EpochSummary[]
  isConnected: boolean
  reductionMethod: ReductionMethod
  trainingJob: TrainingJob | null
  trainingLogs: TrainingLog[]
  
  // Inference state
  inferenceModel: InferenceModelInfo | null
  inferenceConfig: InferenceConfig
  inferencePredictions: InferencePrediction[]
  inferenceProgress: InferenceProgress | null
  inferenceIsRunning: boolean
  inferenceHasErrors: boolean
  
  // Actions
  setTrainingStatus: (status: TrainingStatus) => void
  addMetric: (metric: TrainingMetric) => void
  setGradientNorms: (norms: GradientNorms) => void
  setEmbeddings: (data: EmbeddingData) => void
  setClusterResult: (result: ClusterResult) => void
  setConfusionMatrix: (data: ConfusionMatrixData) => void
  setClassMetrics: (metrics: ClassMetrics[]) => void
  setParameterStats: (stats: ParameterStats[]) => void
  addEpochSummary: (summary: EpochSummary) => void
  setIsConnected: (connected: boolean) => void
  setReductionMethod: (method: ReductionMethod) => void
  clearMetrics: () => void
  clearLogs: () => void
  startTraining: (config: TrainingConfig) => void
  stopTraining: () => void
  setTrainingJob: (job: TrainingJob) => void
  addTrainingLog: (log: TrainingLog) => void
  
  // Inference actions
  setInferenceModel: (model: InferenceModelInfo | null) => void
  setInferenceConfig: (config: Partial<InferenceConfig>) => void
  setInferencePredictions: (predictions: InferencePrediction[]) => void
  setInferenceProgress: (progress: InferenceProgress | null) => void
  setInferenceRunning: (running: boolean) => void
  setInferenceHasErrors: (hasErrors: boolean) => void
  resetInference: () => void
}
