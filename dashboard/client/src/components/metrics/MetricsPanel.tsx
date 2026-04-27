import { LossCurves } from './LossCurves'
import { LearningRate } from './LearningRate'
import { TrainingStats } from './TrainingStats'
import { GradientNorms } from './GradientNorms'

export function MetricsPanel() {
  return (
    <div className="space-y-6">
      <TrainingStats />
      
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 min-h-[400px]">
        <LossCurves />
        <LearningRate />
      </div>
      
      <GradientNorms />
    </div>
  )
}
