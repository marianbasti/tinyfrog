import { ParameterDistribution } from './ParameterDistribution'
import { GradientFlow } from './GradientFlow'
import { ModelStats } from './ModelStats'

export function ModelPanel() {
  return (
    <div className="space-y-6">
      <ModelStats />
      
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 min-h-[400px]">
        <ParameterDistribution />
        <GradientFlow />
      </div>
    </div>
  )
}
