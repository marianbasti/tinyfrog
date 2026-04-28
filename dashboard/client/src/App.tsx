import { useState } from 'react'
import { DashboardLayout } from './components/dashboard/DashboardLayout'
import { MetricsPanel } from './components/metrics/MetricsPanel'
import { EmbeddingsPanel } from './components/embeddings/EmbeddingsPanel'
import { ModelPanel } from './components/model/ModelPanel'
import { ClassificationPanel } from './components/classification/ClassificationPanel'
import { TrainingConfigPanel } from './components/training/TrainingConfigPanel'
import { InferencePanel } from './components/inference/InferencePanel'
import { useWebSocket } from './hooks/useWebSocket'

const tabTitles: Record<string, string> = {
  training: 'Launch Training',
  metrics: 'Training Metrics',
  embeddings: 'Embedding Visualization',
  model: 'Model Diagnostics',
  classification: 'Classification Results',
  inference: 'Model Inference',
}

const TAB_ORDER = ['training', 'metrics', 'embeddings', 'model', 'classification', 'inference'] as const

function App() {
  const [activeTab, setActiveTab] = useState('training')

  function setTab(tab: string) {
    if (TAB_ORDER.includes(tab as any)) {
      setActiveTab(tab)
    }
  }

  useWebSocket()

  const renderContent = () => {
    switch (activeTab) {
      case 'training':
        return <TrainingConfigPanel setActiveTab={setTab} />
      case 'metrics':
        return <MetricsPanel />
      case 'embeddings':
        return <EmbeddingsPanel />
      case 'model':
        return <ModelPanel />
      case 'classification':
        return <ClassificationPanel />
      case 'inference':
        return <InferencePanel />
      default:
        return <TrainingConfigPanel setActiveTab={setTab} />
    }
  }

  return (
    <DashboardLayout
      title={tabTitles[activeTab]}
      activeTab={activeTab}
      setActiveTab={setTab}
    >
      {renderContent()}
    </DashboardLayout>
  )
}

export default App
