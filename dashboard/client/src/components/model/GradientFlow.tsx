import { useMemo } from 'react'
// @ts-expect-error react-plotly.js lacks type declarations
import Plot from 'react-plotly.js'
import { Zap } from 'lucide-react'
import { useDashboardStore } from '../../store/dashboardStore'

export function GradientFlow() {
  const { gradientNorms } = useDashboardStore()

  const traces = useMemo(() => {
    if (!gradientNorms) return []

    const colors = gradientNorms.norms.map(n => {
      if (n === 0) return '#9ca3af'
      if (n < 0.01) return '#10b981'
      if (n < 0.1) return '#f59e0b'
      if (n < 1) return '#f97316'
      return '#ef4444'
    })

    return [
      {
        x: gradientNorms.layer_names,
        y: gradientNorms.norms,
        mode: 'lines+markers',
        name: 'Gradient Norm',
        line: { color: '#6366f1', width: 2 },
        marker: {
          color: colors,
          size: 8,
        },
        type: 'scatter' as const,
        hovertemplate: '<b>%{x}</b><br>Norm: %{y:.4f}<extra></extra>',
      }
    ]
  }, [gradientNorms])

  const layout = {
    title: { text: 'Gradient Flow Through Layers', font: { size: 14 } },
    xaxis: {
      title: 'Layer',
      tickangle: -45,
      gridcolor: '#f3f4f6',
    },
    yaxis: { title: 'Gradient Norm', type: 'log', gridcolor: '#f3f4f6' },
    showlegend: false,
    margin: { t: 50, b: 120, l: 60, r: 20 },
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
  }

  const config = { responsive: true, displayModeBar: false }

  if (traces.length === 0) {
    return (
      <div className="bg-white rounded-lg shadow p-8 flex flex-col items-center justify-center min-h-[260px]">
        <div className="w-12 h-12 rounded-full bg-gray-100 flex items-center justify-center mb-3">
          <Zap className="w-6 h-6 text-gray-400" />
        </div>
        <p className="text-sm text-gray-500 font-medium">No gradient flow data</p>
        <p className="text-xs text-gray-400 mt-1">Data appears during training</p>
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
