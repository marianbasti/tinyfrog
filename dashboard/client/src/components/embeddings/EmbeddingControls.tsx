import { Download, RefreshCw } from 'lucide-react'
import { useDashboardStore } from '../../store/dashboardStore'

interface EmbeddingControlsProps {
  reductionMethod: 'umap' | 'tsne' | 'pca'
  setReductionMethod: (method: 'umap' | 'tsne' | 'pca') => void
  nComponents: 2 | 3
  setNComponents: (n: 2 | 3) => void
  onRefresh: () => void
  isClustering: boolean
  colorByCluster: boolean
  setColorByCluster: (v: boolean) => void
}

export function EmbeddingControls({
  reductionMethod,
  setReductionMethod,
  nComponents,
  setNComponents,
  onRefresh,
  isClustering,
  colorByCluster,
  setColorByCluster,
}: EmbeddingControlsProps) {
  const { embeddings } = useDashboardStore()

  const handleExport = () => {
    if (!embeddings || embeddings.embeddings.length === 0) return

    const labels = embeddings.sample_paths || embeddings.labels?.map((_l, i) => `sample_${i}`) || embeddings.embeddings.map((_, i) => `point_${i}`)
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

  return (
    <div className="bg-white rounded-lg shadow p-4">
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 items-end">
        {/* Reduction Method */}
        <div>
          <label className="block text-xs font-medium text-gray-500 mb-1 uppercase tracking-wide">
            Reduction
          </label>
          <select
            value={reductionMethod}
            onChange={(e) => setReductionMethod(e.target.value as 'umap' | 'tsne' | 'pca')}
            className="w-full px-3 py-2 border border-gray-300 rounded-md text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
          >
            <option value="umap">UMAP</option>
            <option value="tsne">t-SNE</option>
            <option value="pca">PCA</option>
          </select>
        </div>

        {/* Dimensions */}
        <div>
          <label className="block text-xs font-medium text-gray-500 mb-1 uppercase tracking-wide">
            View
          </label>
          <div className="flex rounded-md shadow-sm">
            {([2, 3] as const).map(n => (
              <button
                key={n}
                onClick={() => setNComponents(n)}
                className={`px-4 py-2 text-sm font-medium transition-colors ${
                  nComponents === n
                    ? 'bg-blue-600 text-white'
                    : 'bg-white text-gray-600 hover:bg-gray-50 border border-gray-300'
                } ${n === 2 ? 'rounded-l-md' : n === 3 ? 'rounded-r-md' : ''}`}
              >
                {n}D
              </button>
            ))}
          </div>
        </div>

        {/* Color by Cluster */}
        <div className="flex items-center h-[38px]">
          <label className="flex items-center gap-2 cursor-pointer group">
            <input
              type="checkbox"
              checked={colorByCluster}
              onChange={(e) => setColorByCluster(e.target.checked)}
              className="w-4 h-4 text-blue-600 border-gray-300 rounded focus:ring-blue-500"
            />
            <span className="text-sm text-gray-700 group-hover:text-gray-900">Color by Cluster</span>
          </label>
        </div>

        {/* Actions */}
        <div className="flex gap-2">
          <button
            onClick={onRefresh}
            disabled={isClustering}
            className="flex items-center gap-1.5 px-3 py-2 bg-blue-600 text-white rounded-md hover:bg-blue-700 disabled:opacity-50 text-sm font-medium transition-colors"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${isClustering ? 'animate-spin' : ''}`} />
            {isClustering ? 'Processing...' : 'Refresh'}
          </button>

          <button
            onClick={handleExport}
            disabled={!embeddings || embeddings.embeddings.length === 0}
            className="flex items-center gap-1.5 px-3 py-2 bg-gray-600 text-white rounded-md hover:bg-gray-700 disabled:opacity-40 disabled:cursor-not-allowed text-sm font-medium transition-colors"
          >
            <Download className="w-3.5 h-3.5" />
            Export
          </button>
        </div>
      </div>
    </div>
  )
}
