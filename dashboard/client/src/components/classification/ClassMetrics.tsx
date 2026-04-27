import { useMemo } from 'react'
import { FileText } from 'lucide-react'
import { useDashboardStore } from '../../store/dashboardStore'

const metricColor = (value: number) =>
  value >= 0.8 ? 'text-green-600' : value >= 0.6 ? 'text-yellow-600' : 'text-red-600'

export function ClassMetrics() {
  const { classMetrics } = useDashboardStore()

  const totals = useMemo(() => {
    if (classMetrics.length === 0) return null

    const totalSupport = classMetrics.reduce((sum, m) => sum + m.support, 0)
    if (totalSupport === 0) return null

    return {
      precision: classMetrics.reduce((sum, m) => sum + m.precision * m.support, 0) / totalSupport,
      recall: classMetrics.reduce((sum, m) => sum + m.recall * m.support, 0) / totalSupport,
      f1_score: classMetrics.reduce((sum, m) => sum + m.f1_score * m.support, 0) / totalSupport,
      support: totalSupport,
    }
  }, [classMetrics])

  if (classMetrics.length === 0) {
    return (
      <div className="bg-white rounded-lg shadow p-8 flex flex-col items-center justify-center min-h-[260px]">
        <div className="w-12 h-12 rounded-full bg-gray-100 flex items-center justify-center mb-3">
          <FileText className="w-6 h-6 text-gray-400" />
        </div>
        <p className="text-sm text-gray-500 font-medium">No class metrics available</p>
        <p className="text-xs text-gray-400 mt-1">Metrics appear after training epochs complete</p>
      </div>
    )
  }

  return (
    <div className="bg-white rounded-lg shadow p-6">
      <h3 className="text-base font-semibold text-gray-900 mb-4 flex items-center gap-2">
        <FileText className="w-4 h-4 text-gray-500" />
        Per-Class Metrics
      </h3>

      <div className="overflow-x-auto">
        <table className="min-w-full divide-y divide-gray-200">
          <thead>
            <tr className="bg-gray-50">
              <th className="px-4 py-2.5 text-left text-xs font-semibold text-gray-500 uppercase tracking-wider rounded-tl-md">Class</th>
              <th className="px-4 py-2.5 text-right text-xs font-semibold text-gray-500 uppercase tracking-wider">Precision</th>
              <th className="px-4 py-2.5 text-right text-xs font-semibold text-gray-500 uppercase tracking-wider">Recall</th>
              <th className="px-4 py-2.5 text-right text-xs font-semibold text-gray-500 uppercase tracking-wider">F1 Score</th>
              <th className="px-4 py-2.5 text-right text-xs font-semibold text-gray-500 uppercase tracking-wider rounded-tr-md">Support</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-gray-100">
            {classMetrics.map((metric, idx) => (
              <tr key={idx} className="hover:bg-gray-50 transition-colors">
                <td className="px-4 py-3 text-sm font-medium text-gray-900">
                  {metric.class_name}
                </td>
                <td className="px-4 py-3 text-sm text-right font-medium">
                  <span className={metricColor(metric.precision)}>
                    {(metric.precision * 100).toFixed(1)}%
                  </span>
                </td>
                <td className="px-4 py-3 text-sm text-right font-medium">
                  <span className={metricColor(metric.recall)}>
                    {(metric.recall * 100).toFixed(1)}%
                  </span>
                </td>
                <td className="px-4 py-3 text-sm text-right font-bold">
                  <span className={metricColor(metric.f1_score)}>
                    {(metric.f1_score * 100).toFixed(1)}%
                  </span>
                </td>
                <td className="px-4 py-3 text-sm text-right text-gray-500">
                  {metric.support}
                </td>
              </tr>
            ))}
          </tbody>
          {totals && (
            <tfoot>
              <tr className="bg-gray-50 font-semibold">
                <td className="px-4 py-3 text-sm text-gray-900 rounded-bl-md">Weighted Avg</td>
                <td className="px-4 py-3 text-sm text-right">
                  <span className={metricColor(totals.precision)}>
                    {(totals.precision * 100).toFixed(1)}%
                  </span>
                </td>
                <td className="px-4 py-3 text-sm text-right">
                  <span className={metricColor(totals.recall)}>
                    {(totals.recall * 100).toFixed(1)}%
                  </span>
                </td>
                <td className="px-4 py-3 text-sm text-right">
                  <span className={metricColor(totals.f1_score)}>
                    {(totals.f1_score * 100).toFixed(1)}%
                  </span>
                </td>
                <td className="px-4 py-3 text-sm text-right text-gray-600 rounded-br-md">
                  {totals.support}
                </td>
              </tr>
            </tfoot>
          )}
        </table>
      </div>
    </div>
  )
}
