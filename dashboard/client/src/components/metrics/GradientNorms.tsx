import { useMemo } from 'react'
// @ts-expect-error react-plotly.js lacks type declarations
import Plot from 'react-plotly.js'
import { BarChart3 } from 'lucide-react'
import { useDashboardStore } from '../../store/dashboardStore'

export function GradientNorms() {
  const { gradientNorms } = useDashboardStore()

  const data = useMemo(() => {
    if (!gradientNorms) return null

    return {
      x: gradientNorms.layer_names,
      y: gradientNorms.norms,
      type: 'bar' as const,
      marker: {
        color: gradientNorms.norms.map(n =>
          n > 1 ? '#ef4444' : n > 0.1 ? '#f59e0b' : '#10b981'
        ),
        opacity: 0.85,
      },
      hovertemplate: '<b>%{x}</b><br>Norm: %{y:.4f}<extra></extra>',
    }
  }, [gradientNorms])

  if (!data || !gradientNorms) {
    return (
      <div className="bg-white rounded-lg shadow p-8 flex flex-col items-center justify-center min-h-[200px]">
        <div className="w-12 h-12 rounded-full bg-gray-100 flex items-center justify-center mb-3">
          <BarChart3 className="w-6 h-6 text-gray-400" />
        </div>
        <p className="text-sm text-gray-500 font-medium">No gradient data</p>
        <p className="text-xs text-gray-400 mt-1">Gradient norms appear during training</p>
      </div>
    )
  }

  const layout = {
    title: { text: `Gradient Norms by Layer (Step ${gradientNorms.step}, Epoch ${gradientNorms.epoch})`, font: { size: 14 } },
    xaxis: { title: 'Layer', tickangle: -45, gridcolor: '#f3f4f6' },
    yaxis: { title: 'Gradient Norm', type: 'log', gridcolor: '#f3f4f6' },
    showlegend: false,
    margin: { t: 50, b: 120, l: 60, r: 20 },
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    bargap: 0.2,
  }

  const config = { responsive: true, displayModeBar: false }

  return (
    <div className="bg-white rounded-lg shadow p-4">
      <Plot
        data={[data]}
        layout={layout}
        config={config}
        useResizeHandler={true}
        style={{ width: '100%', height: 360 }}
      />
    </div>
  )
}
