import '@testing-library/jest-dom'
import { vi } from 'vitest'

// Suppress harmless act() warnings from Zustand's synchronous state updates
vi.spyOn(console, 'error').mockImplementation((...args: any[]) => {
  if (args[0]?.includes?.('not wrapped in act')) return
  console.error(...args)
})
