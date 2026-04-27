import { useMemo } from 'react'
// @ts-expect-error react-plotly.js lacks type declarations
import Plot from 'react-plotly.js'
import { Activity } from 'lucide-react'
import { useDashboardStore } from '../../store/dashboardStore'

export function LossCurves() {
  const { metrics } = useDashboardStore()

  const latestStep = metrics.loss?.length 
    ? metrics.loss[metrics.loss.length - 1].step 
    : null

  const traces = useMemo(() => {
    const lossData = metrics.loss || []
    const valLoss = metrics.val_loss || []
    const traces: any[] = []

    if (lossData.length > 0) {
      traces.push({
        x: lossData.map(p => p.step),
        y: lossData.map(p => p.value),
        mode: 'lines',
        name: 'Training Loss',
        line: { color: '#3b82f6', width: 2 },
      })
    }

    if (valLoss.length > 0) {
      traces.push({
        x: valLoss.map(p => p.step),
        y: valLoss.map(p => p.value),
        mode: 'lines',
        name: 'Validation Loss',
        line: { color: '#f97316', width: 2 },
      })
    }

    return traces
  }, [metrics.loss, metrics.val_loss])

  const layout = {
    title: { 
      text: latestStep !== null 
        ? `Training & Validation Loss (Step ${latestStep.toLocaleString()})` 
        : 'Training & Validation Loss',
      font: { size: 14 } 
    },
    xaxis: { title: 'Step', gridcolor: '#f3f4f6' },
    yaxis: { title: 'Loss', gridcolor: '#f3f4f6' },
    showlegend: true,
    legend: { x: 0, y: 1 },
    margin: { t: 50, b: 40, l: 50, r: 20 },
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    hovermode: 'x unified' as const,
  }

  const config = { responsive: true, displayModeBar: false }

  if (traces.length === 0) {
    return (
      <div className="bg-white rounded-lg shadow p-8 flex flex-col items-center justify-center min-h-[360px]">
        <div className="w-12 h-12 rounded-full bg-gray-100 flex items-center justify-center mb-3">
          <Activity className="w-6 h-6 text-gray-400" />
        </div>
        <p className="text-sm text-gray-500 font-medium">No loss data yet</p>
        <p className="text-xs text-gray-400 mt-1">Start training to see metrics</p>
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
