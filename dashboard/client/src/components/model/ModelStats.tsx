import { useMemo } from 'react'
import { Layers, Activity, TrendingDown } from 'lucide-react'
import { useDashboardStore } from '../../store/dashboardStore'

export function ModelStats() {
  const { parameterStats } = useDashboardStore()

  const totalLayers = parameterStats.length

  const avgSparsity = useMemo(() => {
    if (!parameterStats.length) return null
    const sparseParams = parameterStats.filter(p => p.sparsity && p.sparsity > 0)
    return ((sparseParams.length / parameterStats.length) * 100).toFixed(1)
  }, [parameterStats])

  const avgStd = useMemo(() => {
    if (!parameterStats.length) return null
    const sum = parameterStats.reduce((acc, p) => acc + p.std, 0)
    return (sum / parameterStats.length).toFixed(6)
  }, [parameterStats])

  const maxNorm = useMemo(() => {
    if (!parameterStats.length) return null
    return Math.max(...parameterStats.map(p => p.max)).toFixed(4)
  }, [parameterStats])

  const stats = [
    {
      label: 'Layers',
      value: totalLayers > 0 ? String(totalLayers) : '—',
      icon: Layers,
      color: totalLayers > 0 ? 'text-gray-900' : 'text-gray-400',
    },
    {
      label: 'Sparse %',
      value: avgSparsity !== null ? `${avgSparsity}%` : '—',
      icon: TrendingDown,
      color: avgSparsity !== null ? 'text-gray-900' : 'text-gray-400',
    },
    {
      label: 'Avg Std',
      value: avgStd !== null ? avgStd : '—',
      icon: Activity,
      color: avgStd !== null ? 'text-gray-900' : 'text-gray-400',
    },
    {
      label: 'Max Param',
      value: maxNorm !== null ? maxNorm : '—',
      icon: TrendingDown,
      color: maxNorm !== null ? 'text-gray-900' : 'text-gray-400',
    },
  ]

  return (
    <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
      {stats.map((stat, idx) => {
        const Icon = stat.icon
        return (
          <div key={idx} className="bg-white rounded-lg shadow p-4 flex items-center gap-3">
            <div className="flex-shrink-0 p-2 rounded-md bg-gray-50">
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
