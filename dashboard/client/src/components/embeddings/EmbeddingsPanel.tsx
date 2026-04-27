import { useState } from 'react'
import { EmbeddingControls } from './EmbeddingControls'
import { Embedding2D } from './Embedding2D'
import { Embedding3D } from './Embedding3D'
import { ClusteringViz } from './ClusteringViz'
import { useDashboardStore } from '../../store/dashboardStore'

export function EmbeddingsPanel() {
  const { reductionMethod, setReductionMethod } = useDashboardStore()
  const [nComponents, setNComponents] = useState<2 | 3>(2)
  const [colorByCluster, setColorByCluster] = useState(true)
  const [isClustering, setIsClustering] = useState(false)

  const handleRefresh = () => {
    setIsClustering(true)
    setTimeout(() => setIsClustering(false), 1000)
  }

  return (
    <div className="space-y-6">
      <EmbeddingControls
        reductionMethod={reductionMethod}
        setReductionMethod={setReductionMethod}
        nComponents={nComponents}
        setNComponents={setNComponents}
        onRefresh={handleRefresh}
        isClustering={isClustering}
        colorByCluster={colorByCluster}
        setColorByCluster={setColorByCluster}
      />

      <div className="min-h-[400px]">
        {nComponents === 2 ? <Embedding2D /> : <Embedding3D />}
      </div>

      <ClusteringViz />
    </div>
  )
}
