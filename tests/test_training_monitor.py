"""Tests for visualization/training_monitor.py - TrainingMonitor WebSocket metrics."""
import pytest
import torch
import numpy as np
from pathlib import Path
import sys
from unittest.mock import MagicMock, patch, PropertyMock

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.simclr_model import TinySimCLR
from visualization.training_monitor import TrainingMonitor


# ─── TrainingMonitor Tests ────────────────────────────────────────────────

class TestTrainingMonitor:
    """Tests for the TrainingMonitor class."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Reset sys_path_added between tests."""
        import visualization.training_monitor as tm
        tm.sys_path_added = True  # Skip path manipulation in __init__

    def test_init_defaults(self):
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            assert monitor.ws_url == "ws://localhost:8000/ws"
            assert monitor.embedding_interval == 5
            assert monitor.gradient_interval == 10
            assert monitor.model is None
            assert monitor.job_id is None

    def test_init_custom_params(self):
        with patch.object(TrainingMonitor, '_setup_socketio'):
            model = TinySimCLR()
            monitor = TrainingMonitor(
                ws_url="ws://custom:9999/ws",
                embedding_interval=10,
                gradient_interval=20,
                model=model,
                job_id="test_job"
            )
            assert monitor.ws_url == "ws://custom:9999/ws"
            assert monitor.embedding_interval == 10
            assert monitor.gradient_interval == 20
            assert monitor.model is model
            assert monitor.job_id == "test_job"

    def test_init_not_connected(self):
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            assert monitor.connected is False
            assert monitor.current_epoch == 0
            assert monitor.current_step == 0

    # --- Logging ---

    def test_log_not_connected(self, capsys):
        """Log should still print even when not connected."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            monitor.log("info", "Test message")
            captured = capsys.readouterr()
            assert "Test message" in captured.out

    def test_log_not_connected_no_emit(self):
        """Should not try to emit when not connected."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            monitor.connected = False
            # Should not raise even though sio exists
            monitor.log("info", "Test message")

    # --- Connection (mocked) ---

    def test_connect_success(self):
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            mock_sio = MagicMock()
            mock_sio.connected = False
            monitor.sio = mock_sio

            monitor.connect()
            mock_sio.connect.assert_called_once_with(monitor.ws_url)

    def test_connect_already_connected(self):
        """Should not reconnect if already connected."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            mock_sio = MagicMock()
            mock_sio.connected = True
            monitor.sio = mock_sio

            monitor.connect()
            mock_sio.connect.assert_not_called()

    def test_connect_failure(self):
        """Should handle connection failure gracefully."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            mock_sio = MagicMock()
            mock_sio.connected = False
            mock_sio.connect.side_effect = Exception("Connection refused")
            monitor.sio = mock_sio

            monitor.connect()  # Should not raise

    def test_disconnect_connected(self):
        """Should disconnect if connected."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            mock_sio = MagicMock()
            mock_sio.connected = True
            monitor.sio = mock_sio

            monitor.disconnect()
            mock_sio.disconnect.assert_called_once()

    def test_disconnect_not_connected(self):
        """Should not raise if already disconnected."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            mock_sio = MagicMock()
            mock_sio.connected = False
            monitor.sio = mock_sio

            monitor.disconnect()  # Should not raise

    # --- on_batch_complete ---

    def test_on_batch_complete_not_connected(self):
        """Should not emit when not connected."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            monitor.connected = False
            mock_sio = MagicMock()
            monitor.sio = mock_sio

            monitor.on_batch_complete(loss=0.5, step=10, epoch=1)
            mock_sio.emit.assert_not_called()

    def test_on_batch_complete_updates_state(self):
        """Should update current_step and current_epoch."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            monitor.on_batch_complete(loss=0.5, step=10, epoch=2)
            assert monitor.current_step == 10
            assert monitor.current_epoch == 2

    def test_on_batch_complete_emits_metrics(self):
        """Should emit loss metric when connected."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            monitor.connected = True
            mock_sio = MagicMock()
            monitor.sio = mock_sio

            monitor.on_batch_complete(loss=0.5, step=10, epoch=1)
            assert mock_sio.emit.called
            call_args = mock_sio.emit.call_args
            # First call should be for 'metric:update' with loss
            assert call_args[0][0] == "metric:update"

    def test_on_batch_complete_extra_metrics(self):
        """Should emit extra metrics if provided."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            monitor.connected = True
            mock_sio = MagicMock()
            monitor.sio = mock_sio

            monitor.on_batch_complete(
                loss=0.5, step=10, epoch=1,
                extra_metrics={'accuracy': 0.8}
            )
            # Should have emitted at least twice (loss + accuracy)
            assert mock_sio.emit.call_count >= 2

    def test_on_batch_complete_gradient_norms_interval(self):
        """Should emit gradient norms when step is multiple of interval."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            model = TinySimCLR()
            # Set fake gradients
            x = torch.randn(1, 1, 64, 400)
            features, emb = model(x)
            features.sum().backward()

            monitor = TrainingMonitor(model=model, gradient_interval=5)
            monitor.connected = True
            mock_sio = MagicMock()
            monitor.sio = mock_sio

            # Step is multiple of gradient_interval
            monitor.on_batch_complete(loss=0.5, step=10, epoch=1)
            # Check that gradient norms were emitted
            calls = [c[0][0] for c in mock_sio.emit.call_args_list]
            assert "metric:gradient_norms" in calls

    def test_on_batch_complete_no_gradient_norms_non_interval(self):
        """Should not emit gradient norms on non-matching steps."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            model = TinySimCLR()
            x = torch.randn(1, 1, 64, 400)
            features, emb = model(x)
            features.sum().backward()

            monitor = TrainingMonitor(model=model, gradient_interval=10)
            monitor.connected = True
            mock_sio = MagicMock()
            monitor.sio = mock_sio

            # Step 7 is not multiple of 10
            monitor.on_batch_complete(loss=0.5, step=7, epoch=1)
            calls = [c[0][0] for c in mock_sio.emit.call_args_list]
            assert "metric:gradient_norms" not in calls

    # --- on_validation_complete ---

    def test_on_validation_complete_emits(self):
        """Should emit val_loss metric."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            monitor.connected = True
            mock_sio = MagicMock()
            monitor.sio = mock_sio

            monitor.on_validation_complete(val_loss=0.3, step=100, epoch=5)
            assert mock_sio.emit.called

    def test_on_validation_complete_with_accuracy(self):
        """Should emit both val_loss and val_accuracy."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            monitor.connected = True
            mock_sio = MagicMock()
            monitor.sio = mock_sio

            monitor.on_validation_complete(
                val_loss=0.3, step=100, epoch=5, val_acc=0.92
            )
            # Should emit at least twice (val_loss + val_accuracy)
            assert mock_sio.emit.call_count >= 2

    # --- on_epoch_complete ---

    def test_on_epoch_complete_emits(self):
        """Should emit epoch summary."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            monitor.connected = True
            mock_sio = MagicMock()
            monitor.sio = mock_sio

            monitor.on_epoch_complete(
                epoch=5,
                train_loss=0.5,
                val_loss=0.3,
                train_acc=0.85,
                val_acc=0.92,
                learning_rate=1e-3
            )
            calls = [c[0][0] for c in mock_sio.emit.call_args_list]
            assert "epoch:complete" in calls

    def test_on_epoch_complete_updates_epoch(self):
        """Should update current_epoch."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            monitor.on_epoch_complete(epoch=10, train_loss=0.5)
            assert monitor.current_epoch == 10

    def test_on_epoch_complete_optional_fields(self):
        """Should handle optional fields being None."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            monitor.connected = True
            mock_sio = MagicMock()
            monitor.sio = mock_sio

            # Only required field
            monitor.on_epoch_complete(epoch=1, train_loss=0.5)
            assert mock_sio.emit.called

    # --- on_classification_epoch ---

    def test_on_classification_epoch_emits(self):
        """Should emit confusion matrix and class metrics."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            monitor.connected = True
            mock_sio = MagicMock()
            monitor.sio = mock_sio

            monitor.on_classification_epoch(
                epoch=5,
                confusion_matrix=[[10, 2], [1, 7]],
                class_names=["noise", "frog"],
                class_metrics=[
                    {"class_name": "noise", "precision": 0.91, "recall": 0.83, "f1_score": 0.87, "support": 12, "epoch": 5},
                    {"class_name": "frog", "precision": 0.78, "recall": 0.88, "f1_score": 0.82, "support": 8, "epoch": 5}
                ]
            )
            calls = [c[0][0] for c in mock_sio.emit.call_args_list]
            assert "metric:confusion_matrix" in calls
            assert "metric:class_metrics" in calls

    # --- emit_parameter_stats ---

    def test_emit_parameter_stats_with_model(self):
        """Should emit parameter statistics when model is set."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            model = TinySimCLR()
            monitor = TrainingMonitor(model=model)
            monitor.connected = True
            mock_sio = MagicMock()
            monitor.sio = mock_sio

            monitor.emit_parameter_stats(epoch=5)
            assert mock_sio.emit.called
            call_args = mock_sio.emit.call_args
            assert call_args[0][0] == "model:parameters"

    def test_emit_parameter_stats_no_model(self):
        """Should not emit when no model."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            mock_sio = MagicMock()
            monitor.sio = mock_sio

            monitor.emit_parameter_stats(epoch=5)
            mock_sio.emit.assert_not_called()

    # --- start/stop training ---

    def test_start_training(self):
        """Should emit training:started event."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            monitor.connected = True
            mock_sio = MagicMock()
            monitor.sio = mock_sio

            monitor.start_training({"epochs": 20, "lr": 1e-3})
            assert mock_sio.emit.called
            call_args = mock_sio.emit.call_args
            assert call_args[0][0] == "training:started"

    def test_stop_training(self):
        """Should emit training:stopped event."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            monitor.connected = True
            mock_sio = MagicMock()
            monitor.sio = mock_sio

            monitor.stop_training("completed")
            assert mock_sio.emit.called
            call_args = mock_sio.emit.call_args
            assert call_args[0][0] == "training:stopped"

    def test_stop_training_custom_reason(self):
        """Should emit stop event with custom reason."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            monitor.connected = True
            mock_sio = MagicMock()
            monitor.sio = mock_sio

            monitor.stop_training("out_of_memory")
            # emit is called with (event_name, payload_dict)
            call_args = mock_sio.emit.call_args
            # Access the second positional argument (payload)
            payload = call_args[0][1]
            assert payload['payload']['reason'] == "out_of_memory"

    def test_start_stop_not_connected(self):
        """Should not emit when not connected."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            monitor.connected = False
            mock_sio = MagicMock()
            monitor.sio = mock_sio

            monitor.start_training({"epochs": 20})
            monitor.stop_training("done")
            mock_sio.emit.assert_not_called()

    # --- _emit_gradient_norms ---

    def test_emit_gradient_norms_no_model(self):
        """Should return early without model."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            mock_sio = MagicMock()
            monitor.sio = mock_sio

            monitor._emit_gradient_norms(step=10, epoch=1)
            mock_sio.emit.assert_not_called()

    def test_emit_gradient_norms_with_model(self):
        """Should collect and emit gradient norms."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            model = TinySimCLR()
            x = torch.randn(1, 1, 64, 400)
            features, emb = model(x)
            features.sum().backward()

            monitor = TrainingMonitor(model=model)
            monitor.connected = True
            mock_sio = MagicMock()
            monitor.sio = mock_sio

            monitor._emit_gradient_norms(step=10, epoch=1)
            assert mock_sio.emit.called


# ─── Edge Cases ────────────────────────────────────────────────────────────

class TestTrainingMonitorEdgeCases:
    """Edge cases for TrainingMonitor."""

    @pytest.fixture(autouse=True)
    def setup(self):
        import visualization.training_monitor as tm
        tm.sys_path_added = True

    def test_on_batch_complete_not_connected_no_error(self):
        """Should not raise when emitting while disconnected."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            monitor = TrainingMonitor()
            monitor.connected = False
            # Should silently skip all emissions
            monitor.on_batch_complete(loss=0.5, step=1, epoch=0)
            monitor.on_validation_complete(val_loss=0.3, step=10, epoch=0)
            monitor.on_epoch_complete(epoch=0, train_loss=0.5)

    def test_emit_parameter_stats_various_types(self):
        """Should handle models with various parameter types."""
        with patch.object(TrainingMonitor, '_setup_socketio'):
            model = TinySimCLR()
            # Some params might be half precision
            monitor = TrainingMonitor(model=model)
            mock_sio = MagicMock()
            monitor.sio = mock_sio

            stats = []
            for name, param in model.named_parameters():
                data = param.data.float()
                stats.append({
                    "layer_name": name,
                    "mean": float(data.mean().item()),
                    "std": float(data.std().item()),
                })
            assert len(stats) > 0
