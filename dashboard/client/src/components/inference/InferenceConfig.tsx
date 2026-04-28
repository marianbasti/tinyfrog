import { useState, useEffect, useCallback } from 'react'
import { Loader2, Check, AlertCircle, FolderOpen, Brain, ChevronDown, ChevronUp } from 'lucide-react'
import { useDashboardStore } from '../../store/dashboardStore'
import { Tooltip } from '../ui/Tooltip'
import { useToast } from '../../context/ToastContext'

const API_BASE = (import.meta as any).env?.VITE_API_URL || 'http://localhost:8000'

interface InferenceConfigProps {
  onRun: () => void
  isRunning: boolean
}

export function InferenceConfig({ onRun, isRunning }: InferenceConfigProps) {
  const {
    inferenceConfig,
    setInferenceConfig,
    inferenceModel,
    setInferenceModel,
    inferenceProgress,
  } = useDashboardStore()
  const { toast } = useToast()

  const [availableModels, setAvailableModels] = useState<Array<{ name: string; path: string; size: number }>>([])
  const [isLoadingModels, setIsLoadingModels] = useState(false)
  const [isLoadModel, setIsLoadModel] = useState(false)
  const [showAdvanced, setShowAdvanced] = useState(false)
  const [modelPathInput, setModelPathInput] = useState('')

  const fetchModels = useCallback(async () => {
    setIsLoadingModels(true)
    try {
      const response = await fetch(`${API_BASE}/api/models/list`)
      if (response.ok) {
        const data = await response.json()
        setAvailableModels(data.models)
      }
    } catch {
      // silently fail
    } finally {
      setIsLoadingModels(false)
    }
  }, [])

  useEffect(() => {
    fetchModels()
  }, [fetchModels])

  // Sync input with selected model
  useEffect(() => {
    if (inferenceModel) {
      setModelPathInput(inferenceModel.path)
    }
  }, [inferenceModel])

  const handleLoadModel = async (path: string) => {
    if (!path) {
      toast('Please select or enter a model path', 'warning')
      return
    }
    setIsLoadModel(true)
    try {
      const response = await fetch(`${API_BASE}/api/inference/load-model`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_path: path }),
      })
      const data = await response.json()
      if (data.status === 'loaded') {
        setInferenceModel({
          name: data.name,
          path: data.path,
          model_type: data.model_type,
          embedding_dim: data.embedding_dim || 64,
          use_attention: data.use_attention || false,
          num_classes: data.num_classes || 2,
          size: 0,
        })
        setInferenceConfig({ model_path: data.path })
        setModelPathInput(data.path)
        toast(`Model "${data.name}" loaded (${data.model_type})`, 'success')
      } else {
        toast(`Failed to load model: ${data.error}`, 'error')
      }
    } catch {
      toast('Failed to connect to server', 'error')
    } finally {
      setIsLoadModel(false)
    }
  }

  const formatFileSize = (bytes: number) => {
    if (bytes < 1024) return `${bytes} B`
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
  }

  const inputClass = "w-full px-3 py-2 border border-gray-300 rounded-md focus:ring-2 focus:ring-blue-500 focus:border-blue-500 disabled:bg-gray-100 disabled:text-gray-500 text-sm transition-colors"
  const labelClass = "block text-sm font-medium text-gray-700 mb-1"

  const progress = inferenceProgress?.percent || 0

  return (
    <div className="bg-white rounded-lg shadow p-6 space-y-5">
      {/* Header */}
      <div className="flex items-center justify-between">
        <h3 className="text-base font-semibold text-gray-900 flex items-center gap-2">
          <Brain className="w-4 h-4 text-purple-500" />
          Model & Data Configuration
        </h3>
        <button
          onClick={() => setShowAdvanced(!showAdvanced)}
          className="flex items-center gap-1 text-xs text-gray-500 hover:text-gray-700 transition-colors"
        >
          {showAdvanced ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          {showAdvanced ? 'Hide' : 'Advanced'}
        </button>
      </div>

      {/* Model Selection */}
      <div className="space-y-3">
        <label className={labelClass}>
          Model File <Tooltip content="Select a pretrained .pth model for inference">?</Tooltip>
        </label>

        {/* Model dropdown */}
        <div className="flex gap-2">
          <div className="relative flex-1">
            <select
              value={modelPathInput}
              onChange={(e) => {
                setModelPathInput(e.target.value)
                const model = availableModels.find(m => m.path === e.target.value)
                if (model) {
                  setInferenceConfig({ model_path: model.path })
                }
              }}
              disabled={isRunning}
              className={`${inputClass} pr-8 appearance-none bg-white`}
            >
              <option value="">Select a model...</option>
              {availableModels.map(model => (
                <option key={model.path} value={model.path}>
                  {model.name} ({formatFileSize(model.size)})
                </option>
              ))}
            </select>
            <ChevronDown className="absolute right-2.5 top-1/2 -translate-y-1/2 w-4 h-4 text-gray-400 pointer-events-none" />
          </div>
          <button
            onClick={() => handleLoadModel(modelPathInput)}
            disabled={isLoadModel || !modelPathInput || isRunning}
            className="px-4 py-2 bg-purple-600 text-white rounded-md hover:bg-purple-700 disabled:opacity-50 disabled:cursor-not-allowed text-sm font-medium transition-colors flex items-center gap-1.5"
          >
            {isLoadModel ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Brain className="w-3.5 h-3.5" />}
            {isLoadModel ? 'Loading...' : inferenceModel ? 'Reload' : 'Load'}
          </button>
          <button
            onClick={fetchModels}
            disabled={isLoadingModels}
            className="px-3 py-2 bg-gray-100 text-gray-600 rounded-md hover:bg-gray-200 disabled:opacity-50 transition-colors"
          >
            {isLoadingModels ? <Loader2 className="w-4 h-4 animate-spin" /> : <FolderOpen className="w-4 h-4" />}
          </button>
        </div>

        {/* Or enter custom path */}
        <div className="flex gap-2">
          <input
            type="text"
            value={modelPathInput}
            onChange={(e) => setModelPathInput(e.target.value)}
            placeholder="Or enter a custom path..."
            className={`${inputClass} flex-1`}
          />
        </div>

        {/* Model info badge */}
        {inferenceModel && (
          <div className="flex items-center gap-2 p-2.5 bg-purple-50 border border-purple-200 rounded-md animate-slide-in">
            <Check className="w-3.5 h-3.5 text-purple-600 flex-shrink-0" />
            <span className="text-xs text-purple-700">
              <strong>{inferenceModel.name}</strong> — type: {inferenceModel.model_type}, dim: {inferenceModel.embedding_dim}, classes: {inferenceModel.num_classes}
            </span>
          </div>
        )}
      </div>

      {/* Data Path */}
      <div>
        <label className={labelClass}>
          Audio Data Path <Tooltip content="Directory containing audio files for inference">?</Tooltip>
        </label>
        <div className="flex gap-2">
          <input
            type="text"
            value={inferenceConfig.data_path}
            onChange={(e) => setInferenceConfig({ data_path: e.target.value })}
            placeholder="e.g., /path/to/audio/data"
            disabled={isRunning}
            className={inputClass}
          />
          <button
            onClick={() => {
              const input = document.createElement('input')
              input.type = 'file'
              input.webkitdirectory = true
              input.onchange = (e: any) => {
                const dir = e.target.files?.[0]?.webkitRelativePath?.split('/')[0]
                if (dir) {
                  setInferenceConfig({ data_path: dir })
                }
              }
              input.click()
            }}
            className="px-3 py-2 bg-gray-100 text-gray-600 rounded-md hover:bg-gray-200 transition-colors"
            title="Select directory"
          >
            <FolderOpen className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Mode Selection */}
      <div>
        <label className={labelClass}>Inference Mode</label>
        <div className="flex rounded-md shadow-sm">
          {([
            { value: 'embedding' as const, label: 'Embedding Extraction', desc: 'Extract feature vectors for visualization' },
            { value: 'classification' as const, label: 'Classification', desc: 'Predict classes from a trained classifier' },
          ]).map((mode, idx) => (
            <button
              key={mode.value}
              onClick={() => setInferenceConfig({ mode: mode.value })}
              className={`flex-1 px-4 py-3 text-sm font-medium transition-colors border ${
                inferenceConfig.mode === mode.value
                  ? 'bg-purple-600 text-white border-purple-600 z-10'
                  : 'bg-white text-gray-600 border-gray-300 hover:bg-gray-50'
              } ${idx === 0 ? 'rounded-l-md' : 'rounded-r-md -ml-px'}`}
              title={mode.desc}
            >
              {mode.label}
            </button>
          ))}
        </div>
      </div>

      {/* Advanced Options */}
      {showAdvanced && (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 p-4 bg-gray-50 rounded-lg border border-gray-200 animate-slide-in">
          <div>
            <label className={labelClass}>Batch Size</label>
            <input
              type="number"
              value={inferenceConfig.batch_size}
              onChange={(e) => setInferenceConfig({ batch_size: Math.max(1, parseInt(e.target.value) || 1) })}
              disabled={isRunning}
              className={inputClass}
              min="1"
            />
          </div>
          <div>
            <label className={labelClass}>Max Samples</label>
            <input
              type="number"
              value={inferenceConfig.max_samples}
              onChange={(e) => setInferenceConfig({ max_samples: Math.max(1, parseInt(e.target.value) || 1) })}
              disabled={isRunning}
              className={inputClass}
              min="1"
            />
          </div>
          <div>
            <label className={labelClass}>Chunk Duration (s)</label>
            <input
              type="number"
              value={inferenceConfig.chunk_duration}
              onChange={(e) => setInferenceConfig({ chunk_duration: Math.max(0.1, parseFloat(e.target.value) || 0.1) })}
              disabled={isRunning}
              className={inputClass}
              step="0.5"
              min="0.1"
            />
          </div>
          {inferenceConfig.mode === 'embedding' && (
            <>
              <div>
                <label className={labelClass}>Clustering Method</label>
                <select
                  value={inferenceConfig.cluster_method}
                  onChange={(e) => setInferenceConfig({ cluster_method: e.target.value })}
                  disabled={isRunning}
                  className={inputClass}
                >
                  <option value="kmeans">K-Means</option>
                  <option value="dbscan">DBSCAN</option>
                </select>
              </div>
              <div>
                <label className={labelClass}>Num Clusters</label>
                <input
                  type="number"
                  value={inferenceConfig.n_clusters}
                  onChange={(e) => setInferenceConfig({ n_clusters: Math.max(2, parseInt(e.target.value) || 2) })}
                  disabled={isRunning || inferenceConfig.cluster_method === 'dbscan'}
                  className={inputClass}
                  min="2"
                />
              </div>
            </>
          )}
        </div>
      )}

      {/* Progress Bar */}
      {isRunning && inferenceProgress && (
        <div className="space-y-2 animate-slide-in">
          <div className="flex items-center justify-between text-sm">
            <span className="text-gray-600 font-medium">
              Processing... {inferenceProgress.processed} / {inferenceProgress.total}
            </span>
            <span className="text-purple-600 font-bold">{inferenceProgress.percent}%</span>
          </div>
          <div className="w-full bg-gray-200 rounded-full h-2.5 overflow-hidden">
            <div
              className="bg-purple-600 h-2.5 rounded-full transition-all duration-300 ease-out"
              style={{ width: `${progress}%` }}
            />
          </div>
        </div>
      )}

      {/* Error indicator */}
      {!isRunning && progress > 0 && progress < 100 && (
        <div className="flex items-center gap-2 p-2.5 bg-red-50 border border-red-200 rounded-md text-xs text-red-700">
          <AlertCircle className="w-3.5 h-3.5 flex-shrink-0" />
          Processing was interrupted
        </div>
      )}

      {/* Action Button */}
      <div className="flex gap-3 pt-2">
        <button
          onClick={onRun}
          disabled={!inferenceModel || !inferenceConfig.data_path || isRunning}
          className="flex items-center gap-2 px-5 py-2.5 bg-purple-600 text-white rounded-md hover:bg-purple-700 disabled:opacity-50 disabled:cursor-not-allowed font-medium text-sm transition-colors shadow-sm"
        >
          {isRunning ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin" />
              Running Inference...
            </>
          ) : (
            <>
              <Brain className="w-4 h-4" />
              Run {inferenceConfig.mode === 'embedding' ? 'Embedding' : 'Classification'}
            </>
          )}
        </button>
      </div>
    </div>
  )
}
