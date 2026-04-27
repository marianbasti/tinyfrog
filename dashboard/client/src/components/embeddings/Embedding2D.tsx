import { useMemo } from 'react'
// @ts-expect-error react-plotly.js lacks type declarations
import Plot from 'react-plotly.js'
import { MapPin } from 'lucide-react'
import { useDashboardStore } from '../../store/dashboardStore'

const CLUSTER_COLORS = [
  '#3b82f6', '#ef4444', '#10b981', '#f59e0b', '#8b5cf6',
  '#ec4899', '#06b6d4', '#84cc16', '#f97316', '#6366f1',
]

export function Embedding2D() {
  const { embeddings, clusterResult, reductionMethod } = useDashboardStore()

  const traces = useMemo(() => {
    if (!embeddings || embeddings.embeddings.length === 0) return []

    // If embeddings are > 2D, take first 2 components
    const data2d = embeddings.embeddings.map(e => [e[0] ?? 0, e[1] ?? 0])
    const labels = clusterResult?.labels || embeddings.labels || []
    const hasLabels = labels.length > 0 && new Set(labels).size > 1

    if (hasLabels) {
      const uniqueLabels = Array.from(new Set(labels)).sort((a, b) => a - b)

      return uniqueLabels.map((label, idx) => ({
        x: data2d.filter((_, i) => labels[i] === label).map(e => e[0]),
        y: data2d.filter((_, i) => labels[i] === label).map(e => e[1]),
        mode: 'markers',
        name: `Cluster ${label}`,
        marker: {
          color: CLUSTER_COLORS[idx % CLUSTER_COLORS.length],
          size: 8,
          opacity: 0.75,
          line: { width: 1, color: 'rgba(255,255,255,0.3)' },
        },
        type: 'scatter' as const,
      }))
    }

    return [
      {
        x: data2d.map(e => e[0]),
        y: data2d.map(e => e[1]),
        mode: 'markers',
        marker: {
          color: CLUSTER_COLORS[0],
          size: 8,
          opacity: 0.7,
        },
        type: 'scatter' as const,
      }
    ]
  }, [embeddings, clusterResult])

  const layout = {
    title: { text: `2D Projection (${reductionMethod.toUpperCase()})`, font: { size: 14 } },
    xaxis: { title: 'Dim 1', gridcolor: '#f3f4f6' },
    yaxis: { title: 'Dim 2', gridcolor: '#f3f4f6', scaleanchor: 'x', scaleratio: 1 },
    showlegend: traces.length > 1,
    legend: { x: 1.02, y: 1, font: { size: 11 } },
    margin: { t: 50, b: 40, l: 50, r: 20 },
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    hovermode: 'closest' as const,
  }

  const config = { responsive: true, displayModeBar: false }

  if (traces.length === 0) {
    return (
      <div className="bg-white rounded-lg shadow p-8 flex flex-col items-center justify-center h-full">
        <div className="w-12 h-12 rounded-full bg-gray-100 flex items-center justify-center mb-3">
          <MapPin className="w-6 h-6 text-gray-400" />
        </div>
        <p className="text-sm text-gray-500 font-medium">No embedding data</p>
        <p className="text-xs text-gray-400 mt-1">Start training to generate embeddings</p>
      </div>
    )
  }

  return (
    <div className="bg-white rounded-lg shadow p-4 h-full">
      <Plot
        data={traces}
        layout={layout}
        config={config}
        useResizeHandler={true}
        style={{ width: '100%', height: '100%' }}
      />
    </div>
  )
}
