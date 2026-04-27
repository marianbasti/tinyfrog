import React, { useState } from 'react'
import { HelpCircle } from 'lucide-react'

interface TooltipProps {
  content: string
  children: React.ReactNode
}

export function Tooltip({ content, children }: TooltipProps) {
  const [show, setShow] = useState(false)

  return (
    <span className="relative inline-flex items-center">
      {children}
      <button
        type="button"
        onMouseEnter={() => setShow(true)}
        onMouseLeave={() => setShow(false)}
        onFocus={() => setShow(true)}
        onBlur={() => setShow(false)}
        className="ml-1 text-gray-400 hover:text-gray-600 focus:outline-none transition-colors"
      >
        <HelpCircle className="w-3.5 h-3.5" />
      </button>
      {show && (
        <>
          <div className="fixed inset-0 z-[49]" onClick={() => setShow(false)} />
          <div className="absolute z-50 left-1/2 -translate-x-1/2 top-full mt-1.5 px-3 py-2 text-xs text-white bg-gray-800 rounded-lg shadow-xl whitespace-nowrap max-w-xs w-max animate-slide-in">
            {content}
            <div className="absolute -top-1 left-1/2 -translate-x-1/2 w-2 h-2 bg-gray-800 rotate-45" />
          </div>
        </>
      )}
    </span>
  )
}
