import React, { useState, useEffect, useRef, useCallback } from 'react'
import { Play, Square, Loader2, Terminal, Trash2, List } from 'lucide-react'
import { useDashboardStore } from '../../store/dashboardStore'
import type { TrainingConfig, TrainingJob, TrainingPreset } from '../../types'
import { Tooltip } from '../ui/Tooltip'
import { useToast } from '../../context/ToastContext'

const API_BASE = (import.meta as any).env?.VITE_API_URL || 'http://localhost:8000'

export function TrainingConfigPanel({ setActiveTab }: { setActiveTab?: (tab: string) => void }) {
  const { trainingStatus, trainingLogs, startTraining, stopTraining, setTrainingJob, clearLogs } = useDashboardStore()
  const { toast } = useToast()

  const [config, setConfig] = useState<TrainingConfig>({
    script: 'finetune',
    epochs: 20,
    batch_size: 32,
    learning_rate: 0.001,
    frog_dir: 'tinyfrog/data/Etiqueas_NOISE_depurado/Batrachyla_leptopus_1798audios',
    noise_dir: 'tinyfrog/data/Etiqueas_NOISE_depurado/NOISE_2248audios',
    pretrained_path: 'tinyfrog/models/simclr_best_backbone.pth',
    output_path: 'tinyfrog/models/fine_tuned_classifier.pth',
    embedding_dim: 64,
    use_attention: false,
    chunk_duration: 4.0,
    sample_rate: 16000,
    n_mels: 64,
    val_split: 0.2,
    data_path: '',
  })
  const [isSubmitting, setIsSubmitting] = useState(false)
  const [job, setJob] = useState<TrainingJob | null>(null)
  const [allJobs, setAllJobs] = useState<TrainingJob[]>([])
  const [showLogs, setShowLogs] = useState(false)
  const [pretrainedModels, setPretrainedModels] = useState<Array<{name: string, path: string}>>([])
  const [presets, setPresets] = useState<TrainingPreset[]>([])
  const [showPresets, setShowPresets] = useState(false)
  const [presetName, setPresetName] = useState('')
  const logsEndRef = useRef<HTMLDivElement>(null)

  // Auto-show logs when training starts
  useEffect(() => {
    if (trainingStatus.is_training) {
      setShowLogs(true)
    }
  }, [trainingStatus.is_training])

  // Scroll to bottom of logs
  useEffect(() => {
    if (showLogs && logsEndRef.current) {
      logsEndRef.current.scrollIntoView({ behavior: 'smooth' })
    }
  }, [trainingLogs, showLogs])

  const fetchPretrainedModels = useCallback(async () => {
    try {
      const response = await fetch(`${API_BASE}/api/models/list`)
      if (response.ok) {
        const data = await response.json()
        setPretrainedModels(data.models.map((m: any) => ({ name: m.name, path: m.path })))
      }
    } catch {
      // silently fail - server might not be running yet
    }
  }, [])

  const fetchPresets = useCallback(async () => {
    try {
      const response = await fetch(`${API_BASE}/api/presets`)
      if (response.ok) {
        const data = await response.json()
        setPresets(data.presets)
      }
    } catch {
      // silently fail
    }
  }, [])

  const fetchJobs = useCallback(async () => {
    try {
      const response = await fetch(`${API_BASE}/api/training/jobs`)
      if (response.ok) {
        const data = await response.json()
        setAllJobs(data.jobs.map((j: any) => ({
          ...j,
          config: JSON.parse(j.config),
          started_at: j.started_at ? new Date(j.started_at * 1000).toISOString() : undefined,
          completed_at: j.completed_at ? new Date(j.completed_at * 1000).toISOString() : undefined
        })))
      }
    } catch {
      // silently fail
    }
  }, [])

  useEffect(() => {
    fetchPretrainedModels()
    fetchPresets()
    fetchJobs()
  }, [fetchPretrainedModels, fetchPresets, fetchJobs])

  // Handle job creation when training starts via websocket
  useEffect(() => {
    if (trainingStatus.is_training && !job) {
      const newJobId = Date.now().toString()
      setJob({ id: newJobId, status: 'running', config })
      setTrainingJob({ id: newJobId, status: 'running', config })
    }
  }, [trainingStatus.is_training]) // eslint-disable-line react-hooks/exhaustive-deps

  const handleSubmit = async () => {
    setIsSubmitting(true)
    try {
      const response = await fetch(`${API_BASE}/api/training/submit`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config),
      })

      if (response.ok) {
        const data = await response.json()
        startTraining(config)
        const newJobId = data.job_id || Date.now().toString()
        setJob({ id: newJobId, status: 'running', config })
        setTrainingJob({ id: newJobId, status: 'running', config })
        clearLogs()
        fetchJobs()
        toast('Training started successfully', 'success')
        if (setActiveTab) {
          setActiveTab('metrics')
        }
      } else {
        const error = await response.json().catch(() => ({}))
        toast(`Failed to start training: ${error.detail || error.error || 'Unknown error'}`, 'error')
      }
    } catch {
      toast('Failed to connect to server. Is the backend running?', 'error')
    } finally {
      setIsSubmitting(false)
    }
  }

  const handleStop = async (jobId?: string) => {
    try {
      await fetch(`${API_BASE}/api/training/stop`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ job_id: jobId, reason: 'user_requested' }),
      })
      if (jobId) {
        setAllJobs(prev => prev.map(j => j.id === jobId ? { ...j, status: 'completed' as const } : j))
      } else {
        stopTraining()
        if (job) {
          setJob({ ...job, status: 'completed' })
          setTrainingJob({ ...job, status: 'completed' })
        }
      }
      toast('Training stopped', 'info')
      fetchJobs()
    } catch {
      toast('Failed to stop training', 'error')
    }
  }

  const handleInputChange = (field: keyof TrainingConfig, value: any) => {
    setConfig(prev => ({ ...prev, [field]: value }))
  }

  const handleSavePreset = async () => {
    if (!presetName.trim()) {
      toast('Please enter a preset name', 'warning')
      return
    }
    try {
      const response = await fetch(`${API_BASE}/api/presets`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: presetName, config, is_default: false }),
      })
      if (response.ok) {
        setPresetName('')
        setShowPresets(false)
        fetchPresets()
        toast('Preset saved', 'success')
      } else {
        toast('Failed to save preset', 'error')
      }
    } catch {
      toast('Failed to save preset', 'error')
    }
  }

  const handleLoadPreset = async (preset: TrainingPreset) => {
    setConfig(preset.config)
    setShowPresets(false)
    toast(`Loaded preset "${preset.name}"`, 'success')
  }

  const handleDeletePreset = async (presetId: number, e: React.MouseEvent) => {
    e.stopPropagation()
    try {
      await fetch(`${API_BASE}/api/presets/${presetId}`, { method: 'DELETE' })
      fetchPresets()
      toast('Preset deleted', 'info')
    } catch {
      toast('Failed to delete preset', 'error')
    }
  }

  const handleDeleteJob = async (jobId: string, e: React.MouseEvent) => {
    e.stopPropagation()
    try {
      await fetch(`${API_BASE}/api/training/jobs/${jobId}`, { method: 'DELETE' })
      fetchJobs()
      toast('Job deleted', 'info')
    } catch {
      toast('Failed to delete job', 'error')
    }
  }

  const currentLogs = job ? trainingLogs.filter(log => log.job_id === job.id) : []

  // Form field rendering helpers
  const inputClass = "w-full px-3 py-2 border border-gray-300 rounded-md focus:ring-2 focus:ring-blue-500 focus:border-blue-500 disabled:bg-gray-100 disabled:text-gray-500 transition-colors"

  return (
    <div className="space-y-6">
      {/* Config Card */}
      <div className="bg-white rounded-lg shadow p-6">
        <div className="flex items-center justify-between mb-5">
          <h3 className="text-base font-semibold text-gray-900 flex items-center gap-2">
            <Terminal className="w-4 h-4 text-gray-500" />
            Training Configuration
          </h3>
          <button
            onClick={() => setShowPresets(!showPresets)}
            className={`flex items-center gap-1.5 px-3 py-1.5 text-sm rounded-md transition-colors ${
              showPresets ? 'bg-blue-100 text-blue-700' : 'bg-gray-100 text-gray-600 hover:bg-gray-200'
            }`}
          >
            <List className="w-3.5 h-3.5" />
            Presets
          </button>
        </div>

        {/* Presets Panel */}
        {showPresets && (
          <div className="mb-5 p-4 bg-gray-50 rounded-lg border border-gray-200 animate-slide-in">
            <div className="flex gap-2 mb-3">
              <input
                type="text"
                value={presetName}
                onChange={(e) => setPresetName(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && handleSavePreset()}
                placeholder="Preset name"
                className="flex-1 px-3 py-2 border border-gray-300 rounded-md text-sm focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
              />
              <button
                onClick={handleSavePreset}
                className="px-3 py-2 bg-green-600 text-white rounded-md hover:bg-green-700 text-sm font-medium transition-colors"
              >
                Save
              </button>
            </div>
            <div className="space-y-1.5 max-h-48 overflow-y-auto log-scroll">
              {presets.length === 0 ? (
                <p className="text-sm text-gray-400 py-2 text-center">No presets saved yet</p>
              ) : (
                presets.map(preset => (
                  <div
                    key={preset.id}
                    onClick={() => handleLoadPreset(preset)}
                    className="flex items-center justify-between p-2.5 bg-white border border-gray-200 rounded-md cursor-pointer hover:border-blue-300 hover:bg-blue-50/50 transition-colors"
                  >
                    <span className={`text-sm ${preset.is_default ? 'font-medium text-blue-600' : 'text-gray-700'}`}>
                      {preset.name}
                      {preset.is_default && <span className="ml-1.5 text-xs text-gray-400">(default)</span>}
                    </span>
                    <button
                      onClick={(e) => handleDeletePreset(preset.id, e)}
                      className="p-1 text-gray-400 hover:text-red-600 hover:bg-red-50 rounded transition-colors"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>
        )}

        {/* Form Fields */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-x-6 gap-y-4">
          {/* Script */}
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">
              Script <Tooltip content="Fine-tune a pretrained model or pre-train from scratch">?</Tooltip>
            </label>
            <select
              value={config.script}
              onChange={(e) => handleInputChange('script', e.target.value)}
              disabled={trainingStatus.is_training}
              className={inputClass}
            >
              <option value="finetune">Fine-tune</option>
              <option value="pretrain">Pre-train</option>
            </select>
          </div>

          {/* Pretrain: Data Path */}
          {config.script === 'pretrain' && (
            <div className="md:col-span-2">
              <label className="block text-sm font-medium text-gray-700 mb-1">
                Data Path <Tooltip content="Path to the directory containing training data for pre-training">?</Tooltip>
              </label>
              <input
                type="text"
                value={config.data_path || ''}
                onChange={(e) => handleInputChange('data_path', e.target.value)}
                disabled={trainingStatus.is_training}
                placeholder="e.g., tinyfrog/data/training_set"
                className={inputClass}
              />
            </div>
          )}

          {/* Epochs */}
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">
              Epochs <Tooltip content="Number of full passes through the training dataset">?</Tooltip>
            </label>
            <input
              type="number"
              value={config.epochs}
              onChange={(e) => handleInputChange('epochs', Math.max(1, parseInt(e.target.value) || 1))}
              disabled={trainingStatus.is_training}
              className={inputClass}
              min="1"
            />
          </div>

          {/* Batch Size */}
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">
              Batch Size <Tooltip content="Samples per weight update (larger = more stable, higher memory)">?</Tooltip>
            </label>
            <input
              type="number"
              value={config.batch_size}
              onChange={(e) => handleInputChange('batch_size', Math.max(1, parseInt(e.target.value) || 1))}
              disabled={trainingStatus.is_training}
              className={inputClass}
              min="1"
            />
          </div>

          {/* Learning Rate */}
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">
              Learning Rate <Tooltip content="Step size for optimizer (e.g., 0.001 = 1e-3)">?</Tooltip>
            </label>
            <input
              type="number"
              value={config.learning_rate}
              onChange={(e) => handleInputChange('learning_rate', parseFloat(e.target.value) || 0)}
              disabled={trainingStatus.is_training}
              className={inputClass}
              step="0.0001"
              min="0"
            />
          </div>

          {/* Finetune-specific fields */}
          {config.script === 'finetune' && (
            <>
              <div className="md:col-span-2">
                <label className="block text-sm font-medium text-gray-700 mb-1">
                  Frog Directory <Tooltip content="Path to frog audio files for training">?</Tooltip>
                </label>
                <input
                  type="text"
                  value={config.frog_dir}
                  onChange={(e) => handleInputChange('frog_dir', e.target.value)}
                  disabled={trainingStatus.is_training}
                  className={inputClass}
                />
              </div>

              <div className="md:col-span-2">
                <label className="block text-sm font-medium text-gray-700 mb-1">
                  Noise Directory <Tooltip content="Path to background noise audio files for augmentation">?</Tooltip>
                </label>
                <input
                  type="text"
                  value={config.noise_dir}
                  onChange={(e) => handleInputChange('noise_dir', e.target.value)}
                  disabled={trainingStatus.is_training}
                  className={inputClass}
                />
              </div>

              {/* Pretrained Model */}
              <div className="md:col-span-2">
                <label className="block text-sm font-medium text-gray-700 mb-1">
                  Pretrained Model <Tooltip content="Starting weights for fine-tuning (faster convergence)">?</Tooltip>
                </label>
                {pretrainedModels.length > 0 ? (
                  <select
                    value={config.pretrained_path || ''}
                    onChange={(e) => handleInputChange('pretrained_path', e.target.value)}
                    disabled={trainingStatus.is_training}
                    className={inputClass}
                  >
                    <option value="">Select a model...</option>
                    {pretrainedModels.map(model => (
                      <option key={model.path} value={model.path}>{model.name}</option>
                    ))}
                  </select>
                ) : (
                  <input
                    type="text"
                    value={config.pretrained_path || ''}
                    onChange={(e) => handleInputChange('pretrained_path', e.target.value)}
                    disabled={trainingStatus.is_training}
                    placeholder="Enter model path or wait for server..."
                    className={inputClass}
                  />
                )}
              </div>
            </>
          )}

          {/* Output Path */}
          <div className="md:col-span-2">
            <label className="block text-sm font-medium text-gray-700 mb-1">
              Output Path <Tooltip content="Where the trained model will be saved">?</Tooltip>
            </label>
            <input
              type="text"
              value={config.output_path}
              onChange={(e) => handleInputChange('output_path', e.target.value)}
              disabled={trainingStatus.is_training}
              className={inputClass}
            />
          </div>

          {/* Embedding Dim */}
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">
              Embedding Dim <Tooltip content="Size of the feature vectors (higher = more expressive, more memory)">?</Tooltip>
            </label>
            <input
              type="number"
              value={config.embedding_dim}
              onChange={(e) => handleInputChange('embedding_dim', Math.max(1, parseInt(e.target.value) || 1))}
              disabled={trainingStatus.is_training}
              className={inputClass}
              min="1"
            />
          </div>

          {/* Val Split */}
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">
              Validation Split <Tooltip content="Fraction of data for validation (0.2 = 20%)">?</Tooltip>
            </label>
            <input
              type="number"
              value={config.val_split}
              onChange={(e) => handleInputChange('val_split', Math.min(1, Math.max(0, parseFloat(e.target.value) || 0)))}
              disabled={trainingStatus.is_training}
              className={inputClass}
              step="0.05"
              min="0"
              max="1"
            />
          </div>

          {/* Use Attention */}
          <div className="flex items-center h-[42px]">
            <label className="flex items-center gap-2 cursor-pointer group">
              <div className="relative">
                <input
                  type="checkbox"
                  checked={config.use_attention}
                  onChange={(e) => handleInputChange('use_attention', e.target.checked)}
                  disabled={trainingStatus.is_training}
                  className="sr-only peer"
                />
                <div className="w-9 h-5 bg-gray-300 peer-checked:bg-blue-600 rounded-full transition-colors peer-disabled:opacity-50" />
                <div className="absolute left-0.5 top-0.5 w-4 h-4 bg-white rounded-full shadow-sm transition-transform peer-checked:translate-x-4" />
              </div>
              <span className="text-sm text-gray-700 group-hover:text-gray-900">Use Attention</span>
            </label>
          </div>
        </div>

        {/* Action Buttons */}
        <div className="mt-6 flex gap-3">
          {!trainingStatus.is_training ? (
            <button
              onClick={handleSubmit}
              disabled={isSubmitting}
              className="flex items-center gap-2 px-5 py-2.5 bg-blue-600 text-white rounded-md hover:bg-blue-700 disabled:opacity-50 font-medium text-sm transition-colors shadow-sm"
            >
              {isSubmitting ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Starting...
                </>
              ) : (
                <>
                  <Play className="w-4 h-4" />
                  Start Training
                </>
              )}
            </button>
          ) : (
            <button
              onClick={() => handleStop()}
              className="flex items-center gap-2 px-5 py-2.5 bg-red-600 text-white rounded-md hover:bg-red-700 font-medium text-sm transition-colors shadow-sm"
            >
              <Square className="w-4 h-4" />
              Stop Training
            </button>
          )}

          <button
            onClick={() => setShowLogs(!showLogs)}
            className={`flex items-center gap-2 px-5 py-2.5 rounded-md font-medium text-sm transition-colors ${
              showLogs
                ? 'bg-gray-800 text-white hover:bg-gray-900'
                : 'bg-gray-200 text-gray-700 hover:bg-gray-300'
            }`}
          >
            <Terminal className="w-4 h-4" />
            {showLogs ? 'Hide Logs' : 'Show Logs'}
            {currentLogs.length > 0 && (
              <span className="px-1.5 py-0.5 bg-blue-600/20 text-blue-700 rounded-full text-xs">
                {currentLogs.length}
              </span>
            )}
          </button>
        </div>
      </div>

      {/* Training Status Banner - simplified since header shows full progress */}
      {trainingStatus.is_training && (
        <div className="bg-blue-50 border border-blue-200 rounded-lg p-3 animate-slide-in">
          <div className="flex items-center gap-2 text-sm text-blue-700">
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
            <span>Training in progress — switch to <strong>Metrics</strong> tab for live charts</span>
          </div>
        </div>
      )}

      {/* Logs Panel */}
      {showLogs && (
        <div className="bg-gray-900 rounded-lg shadow overflow-hidden">
          <div className="flex items-center justify-between px-4 py-2.5 border-b border-gray-700/50">
            <span className="text-sm font-medium text-gray-300 flex items-center gap-2">
              <Terminal className="w-3.5 h-3.5" />
              Training Logs
              {currentLogs.length > 0 && (
                <span className="text-xs text-gray-500">({currentLogs.length} messages)</span>
              )}
            </span>
          </div>
          <div className="font-mono text-sm h-64 overflow-y-auto log-scroll p-4">
            {currentLogs.length === 0 ? (
              <div className="text-gray-500 text-sm">No logs yet. Start training to see output...</div>
            ) : (
              <>
                {currentLogs.map((log, i) => (
                  <div key={i} className={`leading-relaxed ${
                    log.level === 'error' ? 'text-red-400' :
                    log.level === 'warning' ? 'text-yellow-300' :
                    'text-green-400'
                  }`}>
                    <span className="text-gray-600">[{new Date(log.timestamp * 1000).toLocaleTimeString()}]</span> {log.message}
                  </div>
                ))}
                <div ref={logsEndRef} />
              </>
            )}
          </div>
        </div>
      )}

      {/* Job History */}
      {allJobs.length > 0 && (
        <div className="bg-white rounded-lg shadow p-6">
          <h3 className="text-base font-semibold text-gray-900 mb-4">Recent Jobs</h3>
          <div className="space-y-2">
            {allJobs.map(job => (
              <div key={job.id} className="flex items-center justify-between p-3.5 bg-gray-50 rounded-lg hover:bg-gray-100/70 transition-colors">
                <div className="min-w-0">
                  <div className="text-sm font-medium text-gray-900">{job.id.slice(0, 8)}...</div>
                  <div className="text-xs text-gray-500 mt-0.5 truncate max-w-xs">
                    {job.config.script} • {job.config.epochs} epochs • lr={job.config.learning_rate}
                    {job.started_at && ` • ${new Date(job.started_at).toLocaleTimeString()}`}
                  </div>
                </div>
                <div className="flex items-center gap-2 flex-shrink-0 ml-4">
                  <span className={`px-2 py-0.5 text-xs font-medium rounded-full ${
                    job.status === 'running' ? 'bg-green-100 text-green-700' :
                    job.status === 'completed' ? 'bg-blue-100 text-blue-700' :
                    job.status === 'failed' ? 'bg-red-100 text-red-700' :
                    'bg-gray-100 text-gray-700'
                  }`}>{job.status}</span>
                  {job.status === 'running' && (
                    <button
                      onClick={() => handleStop(job.id)}
                      className="p-1 text-gray-400 hover:text-red-600 hover:bg-red-50 rounded transition-colors"
                      title="Stop job"
                    >
                      <Square className="w-3.5 h-3.5" />
                    </button>
                  )}
                  {job.status !== 'running' && (
                    <button
                      onClick={(e) => handleDeleteJob(job.id, e)}
                      className="p-1 text-gray-400 hover:text-red-600 hover:bg-red-50 rounded transition-colors"
                      title="Delete job"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
