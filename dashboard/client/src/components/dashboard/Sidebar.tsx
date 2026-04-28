import React, { useRef } from 'react'
import { Activity, BarChart3, Box, FlaskConical, Layers, PieChart, Play } from 'lucide-react'

interface SidebarProps {
  activeTab: string
  setActiveTab: (tab: string) => void
}

const TABS = [
  { id: 'training', label: 'Launch Training', icon: Play },
  { id: 'metrics', label: 'Training Metrics', icon: Activity },
  { id: 'embeddings', label: 'Embeddings', icon: Box },
  { id: 'model', label: 'Model Diagnostics', icon: Layers },
  { id: 'classification', label: 'Classification', icon: PieChart },
  { id: 'inference', label: 'Inference', icon: FlaskConical },
] as const

export function Sidebar({ activeTab, setActiveTab }: SidebarProps) {
  const navRef = useRef<HTMLUListElement>(null)

  const handleKeyDown = (e: React.KeyboardEvent, index: number) => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowRight') {
      e.preventDefault()
      const next = TABS[(index + 1) % TABS.length]
      document.getElementById(`tab-${next.id}`)?.focus()
    } else if (e.key === 'ArrowUp' || e.key === 'ArrowLeft') {
      e.preventDefault()
      const prev = TABS[(index - 1 + TABS.length) % TABS.length]
      document.getElementById(`tab-${prev.id}`)?.focus()
    } else if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault()
      setActiveTab(TABS[index].id)
    }
  }

  return (
    <div className="w-64 bg-gray-900 text-white h-full flex flex-col flex-shrink-0">
      <div className="p-5 border-b border-gray-700/50">
        <h1 className="text-lg font-bold flex items-center gap-2.5">
          <BarChart3 className="w-5 h-5 text-blue-400" />
          <span className="tracking-tight">TinyFrog</span>
        </h1>
      </div>

      <nav className="flex-1 p-3 overflow-y-auto">
        <p className="px-4 pt-2 pb-1 text-xs font-semibold uppercase tracking-wider text-gray-500">
          Navigation
        </p>
        <ul ref={navRef} className="space-y-1 mt-1" role="tablist">
          {TABS.map((tab, idx) => {
            const Icon = tab.icon
            const isActive = activeTab === tab.id
            return (
              <li key={tab.id}>
                <button
                  id={`tab-${tab.id}`}
                  onClick={() => setActiveTab(tab.id)}
                  onKeyDown={(e) => handleKeyDown(e, idx)}
                  role="tab"
                  aria-selected={isActive}
                  tabIndex={isActive ? 0 : -1}
                  className={`w-full flex items-center gap-3 px-4 py-2.5 rounded-lg transition-all duration-150 text-sm font-medium ${
                    isActive
                      ? 'bg-blue-600 text-white shadow-sm shadow-blue-600/30'
                      : 'text-gray-400 hover:text-white hover:bg-gray-800/70'
                  }`}
                >
                  <Icon className={`w-4 h-4 ${isActive ? 'text-blue-100' : ''}`} />
                  <span>{tab.label}</span>
                </button>
              </li>
            )
          })}
        </ul>
      </nav>

      <div className="p-4 border-t border-gray-700/50">
        <p className="text-xs text-gray-500">TinyFrog Dashboard v1.0</p>
      </div>
    </div>
  )
}
