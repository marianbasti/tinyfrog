import { useMemo, useState } from 'react'
import { CheckCircle2, XCircle, MapPin, Grid3X3, Download, Tag } from 'lucide-react'
// @ts-expect-error react-plotly.js lacks type declarations
import Plot from 'react-plotly.js'
import { useDashboardStore } from '../../store/dashboardStore'

const CLUSTER_COLORS = [
  '#3b82f6', '#ef4444', '#10b981', '#f59e0b', '#8b5cf6',
  '#ec4899', '#06b6d4', '#84cc16', '#f97316', '#6366f1',
]

interface InferenceResultsProps {
  mode: 'embedding' | 'classification'
}

export function InferenceResults({ mode }: InferenceResultsProps) {
  if (mode === 'classification') {
    return <ClassificationResults />
  }
  return <EmbeddingResults />
}

// ─── Embedding Visualization ─────────────────────────────────────────

function EmbeddingResults() {
  const { embeddings, clusterResult, reductionMethod } = useDashboardStore()
  const [nComponents, setNComponents] = useState<2 | 3>(2)

  const traces = useMemo(() => {
    if (!embeddings || embeddings.embeddings.length === 0) return []

    const dimCount = nComponents === 3 ? 3 : 2
    const dataN = embeddings.embeddings.map(e =>
      Array.from({ length: dimCount }, (_, i) => e[i] ?? 0)
    )
    const labels = clusterResult?.labels || embeddings.labels || []
    const hasLabels = labels.length > 0 && new Set(labels).size > 1

    if (hasLabels) {
      const uniqueLabels = Array.from(new Set(labels)).sort((a, b) => a - b)
      return uniqueLabels.map((label, idx) => {
        const x = dataN.filter((_, i) => labels[i] === label).map(e => e[0])
        const y = dataN.filter((_, i) => labels[i] === label).map(e => e[1])
        const z = nComponents === 3 ? dataN.filter((_, i) => labels[i] === label).map(e => e[2]) : undefined

        if (nComponents === 3) {
          return {
            x, y, z,
            mode: 'markers',
            name: label >= 0 ? `Class ${label}` : 'Unknown',
            marker: { color: CLUSTER_COLORS[idx % CLUSTER_COLORS.length], size: 5 },
            type: 'scatter3d' as const,
          }
        }
        return {
          x, y,
          mode: 'markers',
          name: label >= 0 ? `Class ${label}` : 'Unknown',
          marker: {
            color: CLUSTER_COLORS[idx % CLUSTER_COLORS.length],
            size: 8,
            opacity: 0.75,
            line: { width: 1, color: 'rgba(255,255,255,0.3)' },
          },
          type: 'scatter' as const,
        }
      })
    }

    const x = dataN.map(e => e[0])
    const y = dataN.map(e => e[1])
    const z = nComponents === 3 ? dataN.map(e => e[2]) : undefined

    if (nComponents === 3) {
      return [{ x, y, z, mode: 'markers', marker: { color: CLUSTER_COLORS[0], size: 5 }, type: 'scatter3d' as const }]
    }
    return [{ x, y, mode: 'markers', marker: { color: CLUSTER_COLORS[0], size: 8, opacity: 0.7 }, type: 'scatter' as const }]
  }, [embeddings, clusterResult, nComponents])

  const handleExport = () => {
    if (!embeddings || embeddings.embeddings.length === 0) return
    const labels = embeddings.sample_paths || embeddings.embeddings.map((_, i) => `point_${i}`)
    const dimCount = nComponents === 3 ? 3 : 2
    const dimNames = ['x', 'y', 'z'].slice(0, dimCount)
    let csv = `${dimNames.join(',')},label\n`
    embeddings.embeddings.forEach((e, i) => {
      csv += `${dimNames.map((_, di) => e[di] ?? 0).join(',')},${labels[i] || ''}\n`
    })
    const blob = new Blob([csv], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `embeddings_${reductionMethod}_${Date.now()}.csv`
    a.click()
    URL.revokeObjectURL(url)
  }

  if (!embeddings || embeddings.embeddings.length === 0) {
    return (
      <div className="bg-white rounded-lg shadow p-8 flex flex-col items-center justify-center min-h-[400px]">
        <div className="w-14 h-14 rounded-full bg-purple-50 flex items-center justify-center mb-3">
          <MapPin className="w-7 h-7 text-purple-400" />
        </div>
        <p className="text-sm text-gray-600 font-medium">No embedding data yet</p>
        <p className="text-xs text-gray-400 mt-1">Load a model and run embedding inference to visualize results</p>
      </div>
    )
  }

  const layout: any = {
    title: { text: `${nComponents}D Embedding Projection`, font: { size: 14 } },
    xaxis: { title: 'Dim 1', gridcolor: '#f3f4f6' },
    yaxis: { title: 'Dim 2', gridcolor: '#f3f4f6', scaleanchor: nComponents === 2 ? 'x' : undefined, scaleratio: nComponents === 2 ? 1 : undefined },
    showlegend: traces.length > 1,
    legend: { x: 1.02, y: 1, font: { size: 11 } },
    margin: { t: 50, b: 40, l: 50, r: 20 },
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    hovermode: 'closest',
  }
  if (nComponents === 3) {
    layout.scene = {
      xaxis: { title: 'Dim 1' },
      yaxis: { title: 'Dim 2' },
      zaxis: { title: 'Dim 3' },
    }
    delete layout.xaxis
    delete layout.yaxis
  }

  return (
    <div className="space-y-4">
      {/* Controls */}
      <div className="bg-white rounded-lg shadow p-4 flex flex-wrap items-center gap-3">
        <div className="flex rounded-md shadow-sm">
          {([2, 3] as const).map(n => (
            <button
              key={n}
              onClick={() => setNComponents(n)}
              className={`px-4 py-2 text-sm font-medium transition-colors ${
                nComponents === n
                  ? 'bg-purple-600 text-white'
                  : 'bg-white text-gray-600 hover:bg-gray-50 border border-gray-300'
              } ${n === 2 ? 'rounded-l-md' : n === 3 ? 'rounded-r-md' : ''}`}
            >
              {n}D
            </button>
          ))}
        </div>
        <span className="text-xs text-gray-400">•</span>
        <span className="text-xs text-gray-500">{embeddings.embeddings.length} samples</span>
        <div className="flex-1" />
        <button
          onClick={handleExport}
          className="flex items-center gap-1.5 px-3 py-1.5 bg-gray-600 text-white rounded-md hover:bg-gray-700 text-xs font-medium transition-colors"
        >
          <Download className="w-3 h-3" />
          Export CSV
        </button>
      </div>

      {/* Plot */}
      <div className="bg-white rounded-lg shadow p-4 h-full">
        <Plot
          data={traces}
          layout={layout}
          config={{ responsive: true, displayModeBar: false }}
          useResizeHandler={true}
          style={{ width: '100%', height: '100%', minHeight: 400 }}
        />
      </div>

      {/* Clustering Stats */}
      {clusterResult && clusterResult.labels.length > 0 && (
        <ClusteringStats clusterResult={clusterResult} />
      )}
    </div>
  )
}

// ─── Classification Results ──────────────────────────────────────────

function ClassificationResults() {
  const { inferencePredictions } = useDashboardStore()
  const [filter, setFilter] = useState<'all' | 'correct' | 'incorrect'>('all')
  const [sortBy, setSortBy] = useState<'filename' | 'confidence'>('confidence')
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc')

  // Compute stats
  const stats = useMemo(() => {
    const total = inferencePredictions.length
    if (total === 0) return null

    const withLabels = inferencePredictions.filter(p => p.correct !== null)
    const correct = withLabels.filter(p => p.correct === true).length
    const accuracy = withLabels.length > 0 ? correct / withLabels.length : 0
    const avgConfidence = inferencePredictions.reduce((s, p) => s + p.confidence, 0) / total

    // Per-class breakdown
    const classCounts: Record<string, { total: number; correct: number }> = {}
    inferencePredictions.forEach(p => {
      const label = p.predicted_label
      if (!classCounts[label]) classCounts[label] = { total: 0, correct: 0 }
      classCounts[label].total++
      if (p.correct === true) classCounts[label].correct++
    })

    return { total, correct, accuracy, avgConfidence, classCounts, withLabels: withLabels.length }
  }, [inferencePredictions])

  // Filter and sort predictions
  const displayPredictions = useMemo(() => {
    let preds = [...inferencePredictions]

    if (filter === 'correct') preds = preds.filter(p => p.correct === true)
    else if (filter === 'incorrect') preds = preds.filter(p => p.correct === false)

    preds.sort((a, b) => {
      const mul = sortDir === 'desc' ? -1 : 1
      if (sortBy === 'confidence') return (b.confidence - a.confidence) * mul
      return a.filename.localeCompare(b.filename) * mul
    })

    return preds
  }, [inferencePredictions, filter, sortBy, sortDir])

  const confidenceColor = (conf: number) =>
    conf >= 0.8 ? 'text-green-600' : conf >= 0.5 ? 'text-yellow-600' : 'text-red-600'

  if (!stats) {
    return (
      <div className="bg-white rounded-lg shadow p-8 flex flex-col items-center justify-center min-h-[400px]">
        <div className="w-14 h-14 rounded-full bg-purple-50 flex items-center justify-center mb-3">
          <Grid3X3 className="w-7 h-7 text-purple-400" />
        </div>
        <p className="text-sm text-gray-600 font-medium">No classification results yet</p>
        <p className="text-xs text-gray-400 mt-1">Load a classifier model and run classification inference</p>
      </div>
    )
  }

  return (
    <div className="space-y-4">
      {/* Stats Cards */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <div className="bg-white rounded-lg shadow p-4">
          <p className="text-xs text-gray-500 uppercase tracking-wide">Total Samples</p>
          <p className="text-2xl font-bold text-gray-900 mt-1">{stats.total}</p>
        </div>
        <div className="bg-white rounded-lg shadow p-4">
          <p className="text-xs text-gray-500 uppercase tracking-wide">Accuracy</p>
          <p className={`text-2xl font-bold mt-1 ${confidenceColor(stats.accuracy)}`}>
            {(stats.accuracy * 100).toFixed(1)}%
          </p>
        </div>
        <div className="bg-white rounded-lg shadow p-4">
          <p className="text-xs text-gray-500 uppercase tracking-wide">Avg Confidence</p>
          <p className={`text-2xl font-bold mt-1 ${confidenceColor(stats.avgConfidence)}`}>
            {(stats.avgConfidence * 100).toFixed(1)}%
          </p>
        </div>
        <div className="bg-white rounded-lg shadow p-4">
          <p className="text-xs text-gray-500 uppercase tracking-wide">Classified</p>
          <p className="text-2xl font-bold text-gray-900 mt-1">{stats.withLabels}</p>
        </div>
      </div>

      {/* Per-class breakdown */}
      {Object.keys(stats.classCounts).length > 0 && (
        <div className="bg-white rounded-lg shadow p-5">
          <h3 className="text-sm font-semibold text-gray-900 mb-3 flex items-center gap-2">
            <Tag className="w-4 h-4 text-gray-500" />
            Class Distribution
          </h3>
          <div className="space-y-2">
            {Object.entries(stats.classCounts)
              .sort((a, b) => b[1].total - a[1].total)
              .map(([label, data], idx) => (
                <div key={label} className="flex items-center gap-3">
                  <span className="text-xs font-medium text-gray-700 w-20 flex-shrink-0 truncate" title={label}>
                    {label}
                  </span>
                  <div className="flex-1 bg-gray-100 rounded-full h-2.5 overflow-hidden">
                    <div
                      className="h-2.5 rounded-full transition-all duration-500"
                      style={{
                        width: `${(data.total / stats.total) * 100}%`,
                        backgroundColor: CLUSTER_COLORS[idx % CLUSTER_COLORS.length],
                      }}
                    />
                  </div>
                  <span className="text-xs text-gray-500 w-16 text-right">
                    {data.total}
                    {data.correct > 0 && ` (${data.correct}✓)`}
                  </span>
                </div>
              ))}
          </div>
        </div>
      )}

      {/* Results Table */}
      <div className="bg-white rounded-lg shadow overflow-hidden">
        {/* Table Controls */}
        <div className="p-4 border-b border-gray-200 flex flex-wrap items-center gap-3">
          <div className="flex gap-1">
            {([
              { value: 'all' as const, label: 'All' },
              { value: 'correct' as const, label: 'Correct' },
              { value: 'incorrect' as const, label: 'Incorrect' },
            ]).map(opt => (
              <button
                key={opt.value}
                onClick={() => setFilter(opt.value)}
                className={`px-3 py-1.5 text-xs rounded-md font-medium transition-colors ${
                  filter === opt.value
                    ? 'bg-purple-100 text-purple-700'
                    : 'text-gray-500 hover:bg-gray-100'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
          <span className="text-xs text-gray-300">|</span>
          <button
            onClick={() => setSortBy('confidence')}
            className={`text-xs font-medium transition-colors ${sortBy === 'confidence' ? 'text-purple-600' : 'text-gray-500 hover:text-gray-700'}`}
          >
            Confidence {sortBy === 'confidence' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
          </button>
          <button
            onClick={() => setSortBy('filename')}
            className={`text-xs font-medium transition-colors ${sortBy === 'filename' ? 'text-purple-600' : 'text-gray-500 hover:text-gray-700'}`}
          >
            Name {sortBy === 'filename' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
          </button>
          <button
            onClick={() => setSortDir(d => d === 'asc' ? 'desc' : 'asc')}
            className="text-xs text-gray-400 hover:text-gray-600"
          >
            {sortDir === 'asc' ? '↑ Asc' : '↓ Desc'}
          </button>
          <div className="flex-1" />
          <span className="text-xs text-gray-500">{displayPredictions.length} of {stats.total}</span>
        </div>

        {/* Table */}
        <div className="overflow-x-auto max-h-96 overflow-y-auto">
          <table className="min-w-full divide-y divide-gray-200">
            <thead className="bg-gray-50 sticky top-0">
              <tr>
                <th className="px-4 py-2.5 text-left text-xs font-semibold text-gray-500 uppercase tracking-wider">File</th>
                <th className="px-4 py-2.5 text-left text-xs font-semibold text-gray-500 uppercase tracking-wider">Predicted</th>
                <th className="px-4 py-2.5 text-right text-xs font-semibold text-gray-500 uppercase tracking-wider">Confidence</th>
                <th className="px-4 py-2.5 text-center text-xs font-semibold text-gray-500 uppercase tracking-wider">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-100">
              {displayPredictions.map((pred, idx) => (
                <tr key={idx} className="hover:bg-gray-50 transition-colors">
                  <td className="px-4 py-2.5 text-sm font-medium text-gray-900 max-w-xs truncate" title={pred.file}>
                    {pred.filename}
                  </td>
                  <td className="px-4 py-2.5 text-sm text-gray-700">
                    <span className="inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium bg-purple-100 text-purple-700">
                      {pred.predicted_label}
                    </span>
                  </td>
                  <td className="px-4 py-2.5 text-sm text-right font-medium">
                    <span className={confidenceColor(pred.confidence)}>
                      {(pred.confidence * 100).toFixed(1)}%
                    </span>
                  </td>
                  <td className="px-4 py-2.5 text-center">
                    {pred.correct === true && (
                      <CheckCircle2 className="w-4 h-4 text-green-500 mx-auto" />
                    )}
                    {pred.correct === false && (
                      <XCircle className="w-4 h-4 text-red-500 mx-auto" />
                    )}
                    {pred.correct === null && (
                      <span className="text-xs text-gray-400">—</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}

// ─── Clustering Stats ────────────────────────────────────────────────

interface ClusterResultData {
  labels: (number | string)[]
  n_clusters: number
  method: string
  silhouette_score?: number
  inertia?: number
}

function ClusteringStats({ clusterResult }: { clusterResult: ClusterResultData }) {
  const clusterSizes = clusterResult.labels.reduce((acc: Record<string, number>, label: number | string) => {
    const key = String(label)
    acc[key] = (acc[key] || 0) + 1
    return acc
  }, {} as Record<string, number>)

  const stats: { label: string; value: string }[] = [
    { label: 'Method', value: clusterResult.method.toUpperCase() },
    { label: 'Clusters', value: String(clusterResult.n_clusters) },
  ]
  if (clusterResult.silhouette_score !== undefined && clusterResult.silhouette_score !== null) {
    stats.push({ label: 'Silhouette', value: clusterResult.silhouette_score.toFixed(3) })
  }
  if (clusterResult.inertia !== undefined && clusterResult.inertia !== null) {
    stats.push({ label: 'Inertia', value: clusterResult.inertia.toFixed(2) })
  }

  return (
    <div className="bg-white rounded-lg shadow p-5">
      <h3 className="text-sm font-semibold text-gray-900 mb-3 flex items-center gap-2">
        <Tag className="w-4 h-4 text-gray-500" />
        Clustering Results
      </h3>
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mb-4">
        {stats.map((stat, idx) => (
          <div key={idx} className="bg-gray-50 rounded-lg p-3">
            <p className="text-xs text-gray-500 uppercase tracking-wide">{stat.label}</p>
            <p className="text-lg font-bold text-gray-900 mt-0.5">{stat.value}</p>
          </div>
        ))}
      </div>
      <div className="space-y-2">
        <h4 className="text-xs font-medium text-gray-600">Cluster Distribution</h4>
        {Object.entries(clusterSizes)
          .sort((a, b) => b[1] - a[1])
          .map(([label, size], idx) => (
            <div key={label} className="flex items-center gap-3">
              <span className="text-xs text-gray-500 w-20 flex-shrink-0">
                {Number(label) >= 0 ? `Class ${label}` : 'Unknown'}
              </span>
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
