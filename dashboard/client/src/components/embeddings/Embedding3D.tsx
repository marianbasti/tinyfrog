import { useMemo } from 'react'
// @ts-expect-error react-plotly.js lacks type declarations
import Plot from 'react-plotly.js'
import { Box } from 'lucide-react'
import { useDashboardStore } from '../../store/dashboardStore'

const CLUSTER_COLORS = [
  '#3b82f6', '#ef4444', '#10b981', '#f59e0b', '#8b5cf6',
  '#ec4899', '#06b6d4', '#84cc16', '#f97316', '#6366f1',
]

export function Embedding3D() {
  const { embeddings, clusterResult, reductionMethod } = useDashboardStore()

  const traces = useMemo(() => {
    if (!embeddings || embeddings.embeddings.length === 0) return []

    // Pad with zeros if < 3 components
    const data3d = embeddings.embeddings.map(e => [e[0] ?? 0, e[1] ?? 0, e[2] ?? 0])
    const labels = clusterResult?.labels || embeddings.labels || []
    const hasLabels = labels.length > 0 && new Set(labels).size > 1

    if (hasLabels) {
      const uniqueLabels = Array.from(new Set(labels)).sort((a, b) => a - b)

      return uniqueLabels.map((label, idx) => ({
        x: data3d.filter((_, i) => labels[i] === label).map(e => e[0]),
        y: data3d.filter((_, i) => labels[i] === label).map(e => e[1]),
        z: data3d.filter((_, i) => labels[i] === label).map(e => e[2]),
        mode: 'markers',
        name: `Cluster ${label}`,
        marker: {
          color: CLUSTER_COLORS[idx % CLUSTER_COLORS.length],
          size: 5,
          opacity: 0.8,
        },
        type: 'scatter3d' as const,
      }))
    }

    return [
      {
        x: data3d.map(e => e[0]),
        y: data3d.map(e => e[1]),
        z: data3d.map(e => e[2]),
        mode: 'markers',
        marker: {
          color: CLUSTER_COLORS[0],
          size: 5,
          opacity: 0.8,
        },
        type: 'scatter3d' as const,
      }
    ]
  }, [embeddings, clusterResult])

  const layout = {
    title: { text: `3D Projection (${reductionMethod.toUpperCase()})`, font: { size: 14 } },
    scene: {
      xaxis: { title: 'Dim 1' },
      yaxis: { title: 'Dim 2' },
      zaxis: { title: 'Dim 3' },
      camera: {
        eye: { x: 1.5, y: 1.5, z: 1.2 },
      },
    },
    showlegend: traces.length > 1,
    margin: { t: 50, b: 20, l: 0, r: 0 },
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
  }

  const config = { responsive: true, displayModeBar: false }

  if (traces.length === 0) {
    return (
      <div className="bg-white rounded-lg shadow p-8 flex flex-col items-center justify-center h-full">
        <div className="w-12 h-12 rounded-full bg-gray-100 flex items-center justify-center mb-3">
          <Box className="w-6 h-6 text-gray-400" />
        </div>
        <p className="text-sm text-gray-500 font-medium">No 3D embedding data</p>
        <p className="text-xs text-gray-400 mt-1">Embeddings must have ≥3 components</p>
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
