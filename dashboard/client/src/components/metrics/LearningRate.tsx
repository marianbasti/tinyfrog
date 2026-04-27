import { useMemo } from 'react'
// @ts-expect-error react-plotly.js lacks type declarations
import Plot from 'react-plotly.js'
import { TrendingUp } from 'lucide-react'
import { useDashboardStore } from '../../store/dashboardStore'

export function LearningRate() {
  const { metrics } = useDashboardStore()

  const latestStep = metrics.learning_rate?.length 
    ? metrics.learning_rate[metrics.learning_rate.length - 1].step 
    : null

  const lrData = useMemo(() => {
    const lr = metrics.learning_rate || []
    if (lr.length === 0) return null

    return {
      x: lr.map(p => p.step),
      y: lr.map(p => p.value),
      mode: 'lines',
      name: 'Learning Rate',
      line: { color: '#10b981', width: 2, shape: 'spline' as const },
      type: 'scatter' as const,
    }
  }, [metrics.learning_rate])

  if (!lrData) {
    return (
      <div className="bg-white rounded-lg shadow p-8 flex flex-col items-center justify-center min-h-[360px]">
        <div className="w-12 h-12 rounded-full bg-gray-100 flex items-center justify-center mb-3">
          <TrendingUp className="w-6 h-6 text-gray-400" />
        </div>
        <p className="text-sm text-gray-500 font-medium">No learning rate data</p>
        <p className="text-xs text-gray-400 mt-1">Data appears during training</p>
      </div>
    )
  }

  const layout = {
    title: { 
      text: latestStep !== null 
        ? `Learning Rate Schedule (Step ${latestStep.toLocaleString()})` 
        : 'Learning Rate Schedule',
      font: { size: 14 } 
    },
    xaxis: { title: 'Step', gridcolor: '#f3f4f6' },
    yaxis: { title: 'LR', type: 'log', gridcolor: '#f3f4f6' },
    showlegend: false,
    margin: { t: 50, b: 40, l: 55, r: 20 },
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    hovermode: 'x unified' as const,
  }

  const config = { responsive: true, displayModeBar: false }

  return (
    <div className="bg-white rounded-lg shadow p-4 h-full">
      <Plot
        data={[lrData]}
        layout={layout}
        config={config}
        useResizeHandler={true}
        style={{ width: '100%', height: '100%' }}
      />
    </div>
  )
}
