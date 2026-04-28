import { afterEach, describe, expect, it } from 'vitest'
import { render, screen } from '@testing-library/react'
import { TrainingStats } from './TrainingStats'
import { useDashboardStore } from '../../store/dashboardStore'

afterEach(() => {
  useDashboardStore.getState().clearMetrics()
  useDashboardStore.getState().clearLogs()
})

describe('TrainingStats', () => {
  it('shows Idle status when not training', () => {
    render(<TrainingStats />)

    expect(screen.getByText('Idle')).toBeInTheDocument()
    expect(screen.getByText('Status')).toBeInTheDocument()
  })

  it('shows Running status when training', () => {
    useDashboardStore.getState().startTraining({
      script: 'finetune',
      epochs: 50,
      batch_size: 32,
      learning_rate: 0.001,
      output_path: '/tmp/out',
    })

    render(<TrainingStats />)

    expect(screen.getByText('Running')).toBeInTheDocument()
  })

  it('displays epoch and step info', () => {
    useDashboardStore.getState().setTrainingStatus({
      is_training: true,
      current_epoch: 4,
      total_epochs: 50,
      current_step: 1234,
    })

    render(<TrainingStats />)

    expect(screen.getByText('5 / 50')).toBeInTheDocument()
    expect(screen.getByText('1,234')).toBeInTheDocument()
  })

  it('shows latest loss value', () => {
    useDashboardStore.getState().addMetric({
      metric: 'loss',
      value: 0.123456,
      step: 100,
      timestamp: Date.now(),
    })

    render(<TrainingStats />)

    expect(screen.getByText('0.123456')).toBeInTheDocument()
  })

  it('shows "—" for loss when no metrics', () => {
    render(<TrainingStats />)

    // Loss should show "—" (em dash) when no data
    const lossElements = screen.getAllByText('—')
    expect(lossElements.length).toBeGreaterThanOrEqual(1)
  })

  it('shows Val Acc. when epoch has validation accuracy', () => {
    useDashboardStore.getState().addEpochSummary({
      epoch: 3,
      train_loss: 0.4,
      val_loss: 0.5,
      train_acc: 0.85,
      val_acc: 0.90,
      learning_rate: 0.001,
      duration: 120,
      timestamp: Date.now(),
    })

    render(<TrainingStats />)

    expect(screen.getByText('90.0%')).toBeInTheDocument()
    expect(screen.getByText('Val Acc.')).toBeInTheDocument()
  })

  it('calculates ETA from epoch duration', () => {
    // Add some epoch summaries with durations
    for (let i = 0; i < 3; i++) {
      useDashboardStore.getState().addEpochSummary({
        epoch: i,
        train_loss: 0.5 - i * 0.1,
        learning_rate: 0.001,
        duration: 100, // 100 seconds per epoch
        timestamp: Date.now(),
      })
    }

    useDashboardStore.getState().setTrainingStatus({
      is_training: true,
      current_epoch: 2,
      total_epochs: 10,
      current_step: 500,
    })

    render(<TrainingStats />)

    // ETA should be displayed (7 remaining epochs * 100s = 700s ≈ 11m 40s)
    expect(screen.getByText('ETA')).toBeInTheDocument()
    const etaElement = screen.getByText(/m/s)
    expect(etaElement).toBeInTheDocument()
  })
})
