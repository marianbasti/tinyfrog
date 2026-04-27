import { useMemo, useState } from 'react'
// @ts-expect-error react-plotly.js lacks type declarations
import Plot from 'react-plotly.js'
import { Grid3X3 } from 'lucide-react'
import { useDashboardStore } from '../../store/dashboardStore'

type NormalizeType = 'none' | 'row' | 'col'

export function ConfusionMatrix() {
  const { confusionMatrix } = useDashboardStore()
  const [normalize, setNormalize] = useState<NormalizeType>('none')

  const plotData = useMemo(() => {
    if (!confusionMatrix) return null

    let data: number[][] = confusionMatrix.matrix

    if (normalize === 'row') {
      data = confusionMatrix.matrix.map(row => {
        const sum = row.reduce((a, b) => a + b, 0)
        return sum > 0 ? row.map(v => v / sum) : row
      })
    } else if (normalize === 'col') {
      const cols = confusionMatrix.matrix[0].length
      const rows = confusionMatrix.matrix.length
      data = Array.from({ length: rows }, (_, i) =>
        Array.from({ length: cols }, (_, j) => {
          const colSum = confusionMatrix.matrix.reduce((a, r) => a + r[j], 0)
          return colSum > 0 ? confusionMatrix.matrix[i][j] / colSum : 0
        })
      )
    }

    const textTemplate = normalize
      ? '<b>%{x}</b><br>Value: %{text:.2f}<extra></extra>'
      : '<b>%{x}</b><br>Count: %{text}<extra></extra>'

    return {
      z: data,
      x: confusionMatrix.classNames,
      y: confusionMatrix.classNames,
      type: 'heatmap' as const,
      colorscale: normalize ? 'Blues' : 'RdYlBu' as any,
      showscale: true,
      hoverongaps: false,
      text: data.map(row => row.map(v => normalize ? v.toFixed(2) : String(v))),
      texttemplate: '%{text}',
      hovertemplate: textTemplate,
    }
  }, [confusionMatrix, normalize])

  const layout = {
    title: {
      text: `Confusion Matrix${normalize !== 'none' ? ` (${normalize === 'row' ? 'Row %' : 'Col %'})` : ''}`,
      font: { size: 14 },
    },
    xaxis: { title: 'Predicted', side: 'bottom' },
    yaxis: { title: 'Actual', autorange: 'reversed' },
    margin: { t: 60, b: 80, l: 80, r: 40 },
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
  }

  const config = { responsive: true, displayModeBar: false }

  if (!plotData) {
    return (
      <div className="bg-white rounded-lg shadow p-8 flex flex-col items-center justify-center min-h-[260px]">
        <div className="w-12 h-12 rounded-full bg-gray-100 flex items-center justify-center mb-3">
          <Grid3X3 className="w-6 h-6 text-gray-400" />
        </div>
        <p className="text-sm text-gray-500 font-medium">No confusion matrix data</p>
        <p className="text-xs text-gray-400 mt-1">Data appears after training epochs complete</p>
      </div>
    )
  }

  const normalizeOptions: { value: NormalizeType; label: string }[] = [
    { value: 'none', label: 'Raw' },
    { value: 'row', label: 'Row %' },
    { value: 'col', label: 'Col %' },
  ]

  return (
    <div className="bg-white rounded-lg shadow p-4">
      <div className="mb-3 flex gap-1">
        {normalizeOptions.map(opt => (
          <button
            key={opt.value}
            onClick={() => setNormalize(opt.value)}
            className={`px-3 py-1.5 text-sm rounded-md font-medium transition-colors ${
              normalize === opt.value
                ? 'bg-blue-100 text-blue-700'
                : 'text-gray-600 hover:bg-gray-100'
            }`}
          >
            {opt.label}
          </button>
        ))}
      </div>
      <Plot
        data={[plotData]}
        layout={layout}
        config={config}
        useResizeHandler={true}
        style={{ width: '100%', height: 500 }}
      />
    </div>
  )
}
