import { ConfusionMatrix } from './ConfusionMatrix'
import { ClassMetrics } from './ClassMetrics'

export function ClassificationPanel() {
  return (
    <div className="space-y-6">
      <ConfusionMatrix />
      <ClassMetrics />
    </div>
  )
}
