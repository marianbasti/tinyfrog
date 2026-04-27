import { Wifi, WifiOff, RefreshCw } from 'lucide-react'
import { useDashboardStore } from '../../store/dashboardStore'

interface HeaderProps {
  title: string
}

export function Header({ title }: HeaderProps) {
  const { isConnected, trainingStatus, epochSummaries, clearMetrics } = useDashboardStore()

  const progress = trainingStatus.total_epochs > 0
    ? ((trainingStatus.current_epoch / trainingStatus.total_epochs) * 100).toFixed(1)
    : '0'

  const trainingComplete = !trainingStatus.is_training && trainingStatus.total_epochs > 0

  return (
    <header className="bg-white border-b border-gray-200 px-6 py-3.5 flex flex-col gap-2">
      <div className="flex items-center justify-between">
        <h2 className="text-xl font-semibold text-gray-900">{title}</h2>

        <div className="flex items-center gap-4">
          {trainingStatus.is_training && (
            <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium bg-blue-50 text-blue-700 ring-1 ring-inset ring-blue-200">
              <span className="w-1.5 h-1.5 rounded-full bg-blue-500 animate-pulse" />
              Training
            </span>
          )}
          {trainingComplete && (
            <button
              onClick={clearMetrics}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium bg-green-50 text-green-700 ring-1 ring-inset ring-green-200 hover:bg-green-100 transition-colors"
            >
              <RefreshCw className="w-3 h-3" />
              New Training
            </button>
          )}

          <div className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium ring-1 ring-inset ${
            isConnected
              ? 'bg-green-50 text-green-700 ring-green-200'
              : 'bg-red-50 text-red-700 ring-red-200'
          }`}>
            {isConnected ? (
              <Wifi className="w-3.5 h-3.5" />
            ) : (
              <WifiOff className="w-3.5 h-3.5" />
            )}
            {isConnected ? 'Live' : 'Disconnected'}
          </div>
        </div>
      </div>

      {trainingStatus.is_training && (
        <div className="flex items-center gap-4 text-xs text-gray-500 animate-fade-in">
          <span>Epoch {trainingStatus.current_epoch + 1} / {trainingStatus.total_epochs}</span>
          <span>•</span>
          <span>Step {trainingStatus.current_step.toLocaleString()}</span>
          {epochSummaries.length > 0 && (
            <>
              <span>•</span>
              <span>{epochSummaries[epochSummaries.length - 1].learning_rate?.toExponential(2)} lr</span>
            </>
          )}
        </div>
      )}

      {trainingStatus.is_training && (
        <div className="w-full bg-gray-200 rounded-full h-1.5 overflow-hidden">
          <div
            className="bg-blue-600 h-1.5 rounded-full transition-all duration-500 ease-out"
            style={{ width: `${progress}%` }}
          />
        </div>
      )}
    </header>
  )
}
