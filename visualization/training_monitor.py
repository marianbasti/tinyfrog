import sys
import socketio
import numpy as np
import torch
from typing import Dict, List, Optional, Any
import time
from pathlib import Path

sys_path_added = False


def ensure_sys_path():
    global sys_path_added
    if not sys_path_added:
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent))
        sys_path_added = True


class TrainingMonitor:
    def __init__(
        self,
        ws_url: str = "ws://localhost:8000/ws",
        embedding_interval: int = 5,
        gradient_interval: int = 10,
        model: Optional[torch.nn.Module] = None,
        job_id: str = None
    ):
        ensure_sys_path()
        
        self.ws_url = ws_url
        self.embedding_interval = embedding_interval
        self.gradient_interval = gradient_interval
        self.model = model
        self.job_id = job_id
        self.sio = socketio.Client()
        self.connected = False
        self.current_epoch = 0
        self.current_step = 0
        
        self._setup_socketio()
    
    def _setup_socketio(self):
        @self.sio.on("connect")
        def on_connect():
            self.connected = True
            self.log("info", "[TrainingMonitor] Connected to dashboard")
        
        @self.sio.on("disconnect")
        def on_disconnect():
            self.connected = False
            self.log("info", "[TrainingMonitor] Disconnected from dashboard")
        
        @self.sio.on("training:stop")
        def on_stop(payload):
            reason = payload.get('reason', 'unknown')
            self.log("info", f"[TrainingMonitor] Stop requested: {reason}")
            raise InterruptedError(f"Training stopped: {reason}")
    
    def log(self, level: str, message: str):
        if self.connected and self.job_id:
            self.sio.emit("training:log", {
                "event": "training:log",
                "payload": {
                    "job_id": self.job_id,
                    "message": message,
                    "level": level,
                    "timestamp": time.time()
                }
            })
        print(message)
    
    def connect(self):
        try:
            if not self.sio.connected:
                self.sio.connect(self.ws_url)
                print(f"[TrainingMonitor] Connected to {self.ws_url}")
        except Exception as e:
            print(f"[TrainingMonitor] Failed to connect: {e}")
    
    def disconnect(self):
        if self.sio.connected:
            self.sio.disconnect()
            print("[TrainingMonitor] Disconnected")
    
    def on_batch_complete(
        self,
        loss: float,
        step: int,
        epoch: int,
        extra_metrics: Optional[Dict[str, float]] = None
    ):
        self.current_step = step
        self.current_epoch = epoch
        
        if self.connected:
            self.sio.emit("metric:update", {
                "event": "metric:update",
                "payload": {
                    "metric": "loss",
                    "value": float(loss),
                    "step": step,
                    "epoch": epoch,
                    "timestamp": time.time()
                }
            })
            
            if extra_metrics:
                for metric_name, metric_value in extra_metrics.items():
                    self.sio.emit("metric:update", {
                        "event": "metric:update",
                        "payload": {
                            "metric": metric_name,
                            "value": float(metric_value),
                            "step": step,
                            "epoch": epoch,
                            "timestamp": time.time()
                        }
                    })
            
            if self.gradient_interval and step % self.gradient_interval == 0 and self.model:
                self._emit_gradient_norms(step, epoch)
    
    def on_validation_complete(
        self,
        val_loss: float,
        step: int,
        epoch: int,
        val_acc: Optional[float] = None
    ):
        if self.connected:
            self.sio.emit("metric:update", {
                "event": "metric:update",
                "payload": {
                    "metric": "val_loss",
                    "value": float(val_loss),
                    "step": step,
                    "epoch": epoch,
                    "timestamp": time.time()
                }
            })
            
            if val_acc is not None:
                self.sio.emit("metric:update", {
                    "event": "metric:update",
                    "payload": {
                        "metric": "val_accuracy",
                        "value": float(val_acc),
                        "step": step,
                        "epoch": epoch,
                        "timestamp": time.time()
                    }
                })
    
    def on_epoch_complete(
        self,
        epoch: int,
        train_loss: float,
        val_loss: Optional[float] = None,
        train_acc: Optional[float] = None,
        val_acc: Optional[float] = None,
        learning_rate: float = 0.0,
        duration: float = 0.0,
        extra_metrics: Optional[Dict[str, float]] = None
    ):
        self.current_epoch = epoch
        
        if self.connected:
            summary = {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_loss": float(val_loss) if val_loss is not None else None,
                "train_acc": float(train_acc) if train_acc is not None else None,
                "val_acc": float(val_acc) if val_acc is not None else None,
                "learning_rate": float(learning_rate),
                "duration": float(duration),
                "timestamp": time.time()
            }
            
            self.sio.emit("epoch:complete", {
                "event": "epoch:complete",
                "payload": summary
            })
            
            self.sio.emit("metric:update", {
                "event": "metric:update",
                "payload": {
                    "metric": "learning_rate",
                    "value": float(learning_rate),
                    "step": self.current_step,
                    "epoch": epoch,
                    "timestamp": time.time()
                }
            })
    
    def on_classification_epoch(
        self,
        epoch: int,
        confusion_matrix: List[List[int]],
        class_names: List[str],
        class_metrics: List[Dict[str, Any]]
    ):
        if self.connected:
            self.sio.emit("metric:confusion_matrix", {
                "event": "metric:confusion_matrix",
                "payload": {
                    "matrix": confusion_matrix,
                    "classNames": class_names,
                    "epoch": epoch
                }
            })
            
            self.sio.emit("metric:class_metrics", {
                "event": "metric:class_metrics",
                "payload": class_metrics
            })
    
    def _emit_gradient_norms(self, step: int, epoch: int):
        if not self.model:
            return
        
        layer_names = []
        norms = []
        
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                layer_names.append(name)
                norms.append(float(param.grad.data.norm().item()))
        
        if layer_names:
            self.sio.emit("metric:gradient_norms", {
                "event": "metric:gradient_norms",
                "payload": {
                    "layer_names": layer_names,
                    "norms": norms,
                    "step": step,
                    "epoch": epoch
                }
            })
    
    def emit_parameter_stats(self, epoch: int):
        if not self.model:
            return
        
        stats = []
        
        for name, param in self.model.named_parameters():
            data = param.data.float()
            stats.append({
                "layer_name": name,
                "mean": float(data.mean().item()),
                "std": float(data.std().item()),
                "min": float(data.min().item()),
                "max": float(data.max().item()),
                "sparsity": float((data == 0).sum().item() / data.numel())
            })
        
        if self.connected:
            self.sio.emit("model:parameters", {
                "event": "model:parameters",
                "payload": stats
            })
    
    def start_training(self, config: Dict[str, Any]):
        if self.connected:
            self.sio.emit("training:started", {
                "event": "training:started",
                "payload": {"config": config}
            })
    
    def stop_training(self, reason: str = "completed"):
        if self.connected:
            self.sio.emit("training:stopped", {
                "event": "training:stopped",
                "payload": {"reason": reason}
            })
    
    def __del__(self):
        self.disconnect()
