import { Play, PauseCircle, Clock, Hash, TrendingDown, Target } from 'lucide-react'
import { useDashboardStore } from '../../store/dashboardStore'

export function TrainingStats() {
  const { trainingStatus, metrics, epochSummaries } = useDashboardStore()

  const latestEpoch = epochSummaries[epochSummaries.length - 1]
  const latestLoss = metrics.loss ? metrics.loss[metrics.loss.length - 1] : null

  const avgEpochDuration = (() => {
    if (!latestEpoch?.duration) return null
    const last5 = epochSummaries.slice(-5).filter(e => e.duration > 0)
    if (last5.length === 0) return latestEpoch.duration
    return last5.reduce((a, b) => a + b.duration, 0) / last5.length
  })()

  const etaSeconds = avgEpochDuration
    ? (trainingStatus.total_epochs - trainingStatus.current_epoch) * avgEpochDuration
    : null
  const etaFormatted = etaSeconds
    ? etaSeconds > 3600
      ? `${(etaSeconds / 3600).toFixed(1)}h`
      : etaSeconds > 60
        ? `${(etaSeconds / 60).toFixed(0)}m ${Math.round(etaSeconds % 60)}s`
        : `${Math.round(etaSeconds)}s`
    : null

  const stats = [
    {
      label: 'Status',
      value: trainingStatus.is_training ? 'Running' : 'Idle',
      color: trainingStatus.is_training ? 'text-green-600' : 'text-gray-400',
      icon: trainingStatus.is_training ? Play : PauseCircle,
    },
    {
      label: 'Epoch',
      value: `${trainingStatus.current_epoch + 1} / ${trainingStatus.total_epochs}`,
      color: 'text-gray-900',
      icon: Hash,
    },
    {
      label: 'Step',
      value: trainingStatus.current_step.toLocaleString(),
      color: 'text-gray-900',
      icon: Clock,
    },
    {
      label: 'Loss',
      value: latestLoss ? latestLoss.value.toFixed(6) : '—',
      color: latestLoss ? 'text-gray-900' : 'text-gray-400',
      icon: TrendingDown,
    },
  ]

  if (latestEpoch?.val_acc !== undefined) {
    stats.push({
      label: 'Val Acc.',
      value: `${(latestEpoch.val_acc * 100).toFixed(1)}%`,
      color: 'text-green-600',
      icon: Target,
    })
  }

  if (etaFormatted) {
    stats.push({
      label: 'ETA',
      value: etaFormatted,
      color: 'text-gray-900',
      icon: Clock,
    })
  }

  return (
    <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-4">
      {stats.map((stat, idx) => {
        const Icon = stat.icon
        return (
          <div key={idx} className="bg-white rounded-lg shadow p-4 flex items-center gap-3">
            <div className={`flex-shrink-0 p-2 rounded-md bg-gray-50`}>
              <Icon className={`w-4 h-4 ${stat.color}`} />
            </div>
            <div className="min-w-0">
              <p className="text-xs font-medium text-gray-500 uppercase tracking-wide">{stat.label}</p>
              <p className={`text-lg font-bold truncate ${stat.color}`}>{stat.value}</p>
            </div>
          </div>
        )
      })}
    </div>
  )
}
