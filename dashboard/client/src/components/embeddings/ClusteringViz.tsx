import { Tags } from 'lucide-react'
import { useDashboardStore } from '../../store/dashboardStore'

const CLUSTER_COLORS = [
  '#3b82f6', '#ef4444', '#10b981', '#f59e0b', '#8b5cf6',
  '#ec4899', '#06b6d4', '#84cc16', '#f97316', '#6366f1',
]

export function ClusteringViz() {
  const { clusterResult } = useDashboardStore()

  if (!clusterResult || clusterResult.labels.length === 0) {
    return (
      <div className="bg-white rounded-lg shadow p-8 flex flex-col items-center justify-center min-h-[160px]">
        <div className="w-12 h-12 rounded-full bg-gray-100 flex items-center justify-center mb-3">
          <Tags className="w-6 h-6 text-gray-400" />
        </div>
        <p className="text-sm text-gray-500 font-medium">No clustering results</p>
        <p className="text-xs text-gray-400 mt-1">Clustering runs on embeddings during training</p>
      </div>
    )
  }

  const clusterSizes = clusterResult.labels.reduce((acc, label) => {
    acc[label] = (acc[label] || 0) + 1
    return acc
  }, {} as Record<number, number>)

  const stats = [
    { label: 'Method', value: clusterResult.method.toUpperCase() },
    { label: 'Clusters', value: String(clusterResult.n_clusters) },
  ]
  if (clusterResult.silhouette_score !== undefined) {
    stats.push({ label: 'Silhouette', value: clusterResult.silhouette_score.toFixed(3) })
  }
  if (clusterResult.inertia !== undefined) {
    stats.push({ label: 'Inertia', value: clusterResult.inertia.toFixed(2) })
  }

  return (
    <div className="bg-white rounded-lg shadow p-6">
      <h3 className="text-base font-semibold text-gray-900 mb-4 flex items-center gap-2">
        <Tags className="w-4 h-4 text-gray-500" />
        Clustering Results
      </h3>

      {/* Stats Row */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mb-6">
        {stats.map((stat, idx) => (
          <div key={idx} className="bg-gray-50 rounded-lg p-3">
            <p className="text-xs text-gray-500 uppercase tracking-wide">{stat.label}</p>
            <p className="text-lg font-bold text-gray-900 mt-0.5">{stat.value}</p>
          </div>
        ))}
      </div>

      {/* Distribution Bars */}
      <div className="space-y-2">
        <h4 className="text-sm font-medium text-gray-700">Cluster Distribution</h4>
        {Object.entries(clusterSizes)
          .sort((a, b) => b[1] - a[1])
          .map(([label, size], idx) => (
            <div key={label} className="flex items-center gap-3">
              <span className="text-xs text-gray-500 w-20 flex-shrink-0">Cluster {label}</span>
              <div className="flex-1 bg-gray-100 rounded-full h-2.5 overflow-hidden">
                <div
                  className="h-2.5 rounded-full transition-all duration-500"
                  style={{
                    width: `${(size / clusterResult.labels.length) * 100}%`,
                    backgroundColor: CLUSTER_COLORS[idx % CLUSTER_COLORS.length],
                  }}
                />
              </div>
              <span className="text-xs font-medium text-gray-700 w-8 text-right">{size}</span>
            </div>
          ))}
      </div>
    </div>
  )
}
