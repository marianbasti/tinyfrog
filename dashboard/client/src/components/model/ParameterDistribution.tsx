import { useMemo } from 'react'
// @ts-expect-error react-plotly.js lacks type declarations
import Plot from 'react-plotly.js'
import { BarChart3 } from 'lucide-react'
import { useDashboardStore } from '../../store/dashboardStore'

export function ParameterDistribution() {
  const { parameterStats } = useDashboardStore()

  const data = useMemo(() => {
    if (!parameterStats || parameterStats.length === 0) return null

    return {
      x: parameterStats.map(s => s.mean),
      y: parameterStats.map(s => s.layer_name),
      mode: 'markers',
      marker: {
        size: 10,
        color: '#6366f1',
        opacity: 0.8,
      },
      error_x: {
        type: 'data',
        array: parameterStats.map(s => s.std),
        arrayminus: parameterStats.map(s => s.std),
        color: '#94a3b8',
        thickness: 2,
        width: 4,
      },
      type: 'scatter' as const,
      text: parameterStats.map(s => `${s.layer_name}<br>Mean: ${s.mean.toFixed(6)}<br>Std: ±${s.std.toFixed(6)}`),
      hovertemplate: '<b>%{text}</b><extra></extra>',
    }
  }, [parameterStats])

  const layout = {
    title: { text: 'Parameter Mean ± Std by Layer', font: { size: 14 } },
    xaxis: { title: 'Mean Value', gridcolor: '#f3f4f6' },
    yaxis: { title: '', autorange: 'reversed', gridcolor: '#f3f4f6' },
    margin: { t: 50, b: 80, l: 60, r: 20 },
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    hovermode: 'y unified' as const,
  }

  const config = { responsive: true, displayModeBar: false }

  if (!data) {
    return (
      <div className="bg-white rounded-lg shadow p-8 flex flex-col items-center justify-center min-h-[260px]">
        <div className="w-12 h-12 rounded-full bg-gray-100 flex items-center justify-center mb-3">
          <BarChart3 className="w-6 h-6 text-gray-400" />
        </div>
        <p className="text-sm text-gray-500 font-medium">No parameter statistics</p>
        <p className="text-xs text-gray-400 mt-1">Statistics appear during training</p>
      </div>
    )
  }

  return (
    <div className="bg-white rounded-lg shadow p-4 h-full">
      <Plot
        data={[data]}
        layout={layout}
        config={config}
        useResizeHandler={true}
        style={{ width: '100%', height: '100%' }}
      />
    </div>
  )
}
