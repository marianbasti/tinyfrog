from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
import socketio
import asyncio
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Optional
import json
import time
import subprocess
import uuid
import glob

from config import SERVER_HOST, SERVER_PORT, WS_PORT, METRIC_HISTORY_SIZE
from models.metrics import (
    TrainingMetric, GradientNorms, EmbeddingData, EpochSummary,
    ConfusionMatrixData, ClassMetrics, ParameterStats, TrainingStatus
)
from websocket_handler import WebSocketManager
from embedding_service import EmbeddingService
from visualization_service import VisualizationService
from db import init_db, create_job, get_job, get_all_jobs, update_job_status, delete_job, cleanup_old_jobs, create_preset, get_all_presets, update_preset, delete_preset

app = FastAPI(title="TinyFrog Dashboard API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ws_manager = WebSocketManager(max_connections=10)
embedding_service = EmbeddingService()
viz_service = VisualizationService()

init_db()

metric_history: Dict[str, List[dict]] = {
    "loss": [],
    "val_loss": [],
    "learning_rate": [],
    "accuracy": [],
    "val_accuracy": [],
}

training_status = TrainingStatus(
    is_training=False,
    current_epoch=0,
    total_epochs=0,
    current_step=0
)

active_training_processes: Dict[str, subprocess.Popen] = {}
training_jobs: Dict[str, dict] = {}
MAX_CONCURRENT_JOBS = 3


@app.get("/")
async def root():
    return {"message": "TinyFrog Dashboard API", "version": "1.0.0"}


@app.get("/api/status")
async def get_status():
    return {
        "training": training_status.model_dump(),
        "websocket_connections": ws_manager.active_connections,
        "metric_history_sizes": {k: len(v) for k, v in metric_history.items()}
    }


@app.get("/api/metrics/history")
async def get_metrics_history(metric: Optional[str] = None, limit: int = 1000):
    if metric:
        return {"metric": metric, "data": metric_history.get(metric, [])[-limit:]}
    return {k: v[-limit:] for k, v in metric_history.items()}


@app.get("/api/embeddings")
async def get_embeddings(epoch: Optional[int] = None):
    return {"message": "Use WebSocket for real-time embeddings"}


@app.post("/api/embeddings/cluster")
async def cluster_embeddings(method: str = "kmeans", n_clusters: int = 2):
    return {"message": "Use WebSocket for clustering"}


@app.get("/api/model/parameters")
async def get_parameters():
    return {"message": "Use WebSocket for parameter stats"}


@app.post("/api/visualization/loss_curve")
async def generate_loss_curve(smoothing: Optional[float] = None):
    data = {
        "train_loss": metric_history.get("loss", []),
        "val_loss": metric_history.get("val_loss", []),
        "smoothing": smoothing
    }
    return viz_service.generate_loss_curve(data)


@app.post("/api/visualization/confusion_matrix")
async def generate_confusion_matrix(normalize: Optional[str] = None):
    return {"message": "Use WebSocket for confusion matrix"}


@app.post("/api/training/start")
async def start_training(config: dict):
    global training_status
    training_status.is_training = True
    training_status.total_epochs = config.get("epochs", 100)
    training_status.config = config
    ws_manager.broadcast_event("training:started", {"config": config})
    return {"status": "training_started", "config": config}


@app.post("/api/training/submit")
async def submit_training(config: dict):
    global training_status, active_training_processes, training_jobs
    
    if len(active_training_processes) >= MAX_CONCURRENT_JOBS:
        return {"error": f"Maximum concurrent jobs ({MAX_CONCURRENT_JOBS}) reached"}
    
    job_id = str(uuid.uuid4())
    script = config.get("script", "finetune")
    
    cmd = ["python3", f"training/{script}.py"]
    
    if config.get("epochs"):
        cmd.extend(["--epochs", str(config["epochs"])])
    if config.get("batch_size"):
        cmd.extend(["--batch_size", str(config["batch_size"])])
    if config.get("learning_rate"):
        cmd.extend(["--lr", str(config["learning_rate"])])
    if config.get("frog_dir"):
        cmd.extend(["--frog_dir", config["frog_dir"]])
    if config.get("noise_dir"):
        cmd.extend(["--noise_dir", config["noise_dir"]])
    if config.get("pretrained_path"):
        cmd.extend(["--pretrained_path", config["pretrained_path"]])
    if config.get("output_path"):
        cmd.extend(["--output_path", config["output_path"]])
    if config.get("embedding_dim"):
        cmd.extend(["--embedding_dim", str(config["embedding_dim"])])
    if config.get("use_attention"):
        cmd.append("--use_attention")
    if config.get("chunk_duration"):
        cmd.extend(["--chunk_duration", str(config["chunk_duration"])])
    if config.get("sample_rate"):
        cmd.extend(["--sample_rate", str(config["sample_rate"])])
    if config.get("n_mels"):
        cmd.extend(["--n_mels", str(config["n_mels"])])
    if config.get("val_split"):
        cmd.extend(["--val_split", str(config["val_split"])])
    
    cmd.extend(["--dashboard", "--ws_url", "ws://localhost:8000/ws", "--job_id", job_id])
    
    training_jobs[job_id] = {
        "id": job_id,
        "status": "running",
        "config": config,
        "started_at": time.time(),
        "command": " ".join(cmd)
    }
    
    create_job(job_id, "running", config)
    
    try:
        active_training_processes[job_id] = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(Path(__file__).parent.parent.parent)
        )
        training_status.is_training = True
        training_status.total_epochs = config.get("epochs", 100)
        ws_manager.broadcast_event("training:started", {"config": config, "job_id": job_id})
        return {"status": "training_started", "job_id": job_id, "command": " ".join(cmd)}
    except Exception as e:
        training_jobs[job_id]["status"] = "failed"
        training_jobs[job_id]["error"] = str(e)
        update_job_status(job_id, "failed", error=str(e))
        return {"error": f"Failed to start training: {str(e)}"}


@app.post("/api/training/stop")
async def stop_training(job_id: Optional[str] = None, reason: str = "user_requested"):
    global training_status, active_training_processes, training_jobs
    
    if job_id:
        if job_id in active_training_processes:
            active_training_processes[job_id].terminate()
            del active_training_processes[job_id]
        
        if job_id in training_jobs:
            training_jobs[job_id]["status"] = "completed"
            training_jobs[job_id]["completed_at"] = time.time()
            update_job_status(job_id, "completed")
        
        ws_manager.broadcast_event("training:stopped", {"job_id": job_id, "reason": reason})
        return {"status": "training_stopped", "job_id": job_id, "reason": reason}
    else:
        for pid in list(active_training_processes.keys()):
            active_training_processes[pid].terminate()
        active_training_processes.clear()
        
        for jid in list(training_jobs.keys()):
            if training_jobs[jid]["status"] == "running":
                training_jobs[jid]["status"] = "completed"
                training_jobs[jid]["completed_at"] = time.time()
                update_job_status(jid, "completed")
        
        training_status.is_training = False
        ws_manager.broadcast_event("training:stopped", {"reason": reason})
        return {"status": "training_stopped", "reason": reason}


@app.get("/api/training/status")
async def get_training_status():
    jobs = get_all_jobs(limit=50)
    return {
        "is_training": training_status.is_training,
        "current_epoch": training_status.current_epoch,
        "total_epochs": training_status.total_epochs,
        "current_step": training_status.current_step,
        "jobs": jobs,
        "active_jobs": len(active_training_processes)
    }


@app.get("/api/training/jobs")
async def list_training_jobs(limit: int = 50):
    jobs = get_all_jobs(limit=limit)
    return {"jobs": jobs}


@app.delete("/api/training/jobs/{job_id}")
async def remove_training_job(job_id: str):
    if job_id in active_training_processes:
        return {"error": "Cannot delete active job"}, 400
    
    delete_job(job_id)
    if job_id in training_jobs:
        del training_jobs[job_id]
    return {"status": "deleted", "job_id": job_id}


@app.get("/api/models/list")
async def list_models():
    models_dir = Path(__file__).parent.parent.parent / "models"
    if not models_dir.exists():
        return {"models": []}
    
    models = []
    for pth_file in glob.glob(str(models_dir / "*.pth")):
        path = Path(pth_file)
        stat = path.stat()
        models.append({
            "name": path.name,
            "path": str(path),
            "size": stat.st_size,
            "modified": stat.st_mtime
        })
    
    # Also scan common deployment directories
    for subdir in ["deployment", "checkpoints", "outputs"]:
        sub_dir = Path(__file__).parent.parent.parent / subdir
        if sub_dir.exists():
            for pth_file in glob.glob(str(sub_dir / "*.pth")):
                path = Path(pth_file)
                stat = path.stat()
                # Avoid duplicates
                if not any(m["path"] == str(path) for m in models):
                    models.append({
                        "name": path.name,
                        "path": str(path),
                        "size": stat.st_size,
                        "modified": stat.st_mtime
                    })
            for pt_file in glob.glob(str(sub_dir / "*.pt")):
                path = Path(pt_file)
                stat = path.stat()
                if not any(m["path"] == str(path) for m in models):
                    models.append({
                        "name": path.name,
                        "path": str(path),
                        "size": stat.st_size,
                        "modified": stat.st_mtime
                    })
    
    return {"models": sorted(models, key=lambda m: m["modified"], reverse=True)}


@app.post("/api/inference/load-model")
async def load_inference_model(model_path: str):
    """Load a model for inference."""
    result = embedding_service.load_model(model_path)
    return result


@app.post("/api/inference/run")
async def run_inference(payload: dict):
    """Run inference (embedding extraction or classification) on audio files."""
    paths = payload.get("paths", [])
    mode = payload.get("mode", "embedding")
    batch_size = payload.get("batch_size", 32)
    max_samples = payload.get("max_samples", 500)
    
    # Progress callback that broadcasts via WebSocket
    async def progress_callback(processed: int, total: int, mode: str):
        pct = round((processed / total) * 100, 1) if total > 0 else 0
        ws_manager.broadcast_event("inference:progress", {
            "processed": processed,
            "total": total,
            "percent": pct,
            "mode": mode,
        })
    
    result = await embedding_service.run_inference(
        paths=paths,
        mode=mode,
        batch_size=batch_size,
        max_samples=max_samples,
        progress_callback=progress_callback,
    )
    
    # Broadcast completion
    ws_manager.broadcast_event("inference:complete", {
        "mode": mode,
        "total_processed": result.get("total_processed", 0),
        "total_errors": result.get("total_errors", 0),
    })
    
    return result


@app.post("/api/inference/reduce")
async def reduce_embeddings(payload: dict):
    """Reduce dimensionality of current embeddings."""
    embeddings = np.array(payload.get("embeddings", []))
    method = payload.get("method", "umap")
    n_components = payload.get("n_components", 2)
    
    reduced = await embedding_service.reduce_dimensions(
        embeddings, method=method, n_components=n_components
    )
    return {"embeddings": reduced.tolist()}


@app.post("/api/inference/cluster")
async def cluster_inference_embeddings(payload: dict):
    """Run clustering on current embeddings."""
    method = payload.get("method", "kmeans")
    n_clusters = payload.get("n_clusters", 2)
    result = await embedding_service.cluster_embeddings(method, n_clusters)
    return result.model_dump()


@app.post("/api/inference/classify-file")
async def classify_single_file(payload: dict):
    """Classify a single uploaded audio file."""
    if not embedding_service.model:
        return {"error": "No model loaded"}, 400
    
    audio_path = payload.get("audio_path", "")
    if not audio_path or not Path(audio_path).exists():
        return {"error": "File not found"}, 400
    
    try:
        spec = embedding_service._preprocess_audio(audio_path)
        classifier = torch.nn.Linear(128, embedding_service.num_classes).to(embedding_service.device)
        if embedding_service._classifier_state is not None:
            classifier.load_state_dict(embedding_service._classifier_state)
        classifier.eval()
        
        with torch.no_grad():
            features = embedding_service.model.get_features(spec.to(embedding_service.device))
            logits = classifier(features)
            probs = torch.softmax(logits, dim=1)
            pred_class = torch.argmax(probs, dim=1).item()
            confidence = probs[0][pred_class].item()
        
        return {
            "file": audio_path,
            "predicted_class": pred_class,
            "predicted_label": embedding_service.class_names[pred_class] if pred_class < len(embedding_service.class_names) else f"class_{pred_class}",
            "confidence": confidence,
            "probabilities": probs[0].tolist(),
            "class_names": embedding_service.class_names,
        }
    except Exception as e:
        return {"error": str(e)}, 500


@app.get("/api/inference/model-info")
async def get_model_info():
    """Get info about the currently loaded model."""
    if not embedding_service.model:
        return {"loaded": False}
    
    return {
        "loaded": True,
        "model_type": embedding_service.model_type,
        "num_classes": embedding_service.num_classes,
        "class_names": embedding_service.class_names,
        "path": embedding_service.model_path,
    }


@app.get("/api/presets")
async def list_presets():
    presets = get_all_presets()
    for preset in presets:
        preset["config"] = json.loads(preset["config"])
    return {"presets": presets}


@app.post("/api/presets")
async def create_new_preset(name: str, config: dict, is_default: bool = False):
    preset_id = create_preset(name, config, is_default)
    return {"status": "created", "preset_id": preset_id}


@app.put("/api/presets/{preset_id}")
async def update_preset_endpoint(preset_id: int, name: Optional[str] = None, config: Optional[dict] = None, is_default: Optional[bool] = None):
    update_preset(preset_id, name, config, is_default)
    return {"status": "updated", "preset_id": preset_id}


@app.delete("/api/presets/{preset_id}")
async def remove_preset(preset_id: int):
    delete_preset(preset_id)
    return {"status": "deleted", "preset_id": preset_id}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await ws_manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            message = json.loads(data)
            await handle_ws_message(message, websocket)
    except WebSocketDisconnect:
        await ws_manager.disconnect(websocket)
    except Exception as e:
        print(f"WebSocket error: {e}")
        await ws_manager.disconnect(websocket)


async def handle_ws_message(message: dict, websocket: WebSocket):
    global training_jobs
    event = message.get("event")
    payload = message.get("payload", {})
    
    if event == "subscribe":
        metric = payload.get("metric")
        if metric and metric in metric_history:
            await websocket.send_json({
                "event": "metric:history",
                "payload": {"metric": metric, "data": metric_history[metric]}
            })
    
    elif event == "training:log":
        job_id = payload.get("job_id")
        message_text = payload.get("message", "")
        level = payload.get("level", "info")
        if job_id and job_id in training_jobs:
            ws_manager.broadcast_event("training:log", {
                "job_id": job_id,
                "message": message_text,
                "level": level,
                "timestamp": payload.get("timestamp", time.time())
            })
    
    elif event == "extract_embeddings":
        paths = payload.get("paths", [])
        batch_size = payload.get("batch_size", 32)
        result = await embedding_service.extract_embeddings(paths, batch_size)
        await websocket.send_json({
            "event": "embedding:update",
            "payload": result.model_dump()
        })
    
    elif event == "cluster_embeddings":
        method = payload.get("method", "kmeans")
        n_clusters = payload.get("n_clusters", 2)
        result = await embedding_service.cluster_embeddings(method, n_clusters)
        await websocket.send_json({
            "event": "cluster:results",
            "payload": result.model_dump()
        })
    
    elif event == "get_visualization":
        viz_type = payload.get("type")
        params = payload.get("params", {})
        result = viz_service.generate_visualization(viz_type, params)
        await websocket.send_json({
            "event": "visualization:ready",
            "payload": result
        })
    
    elif event == "inference:start":
        # Proxy inference start request to the REST handler
        paths = payload.get("paths", [])
        mode = payload.get("mode", "embedding")
        batch_size = payload.get("batch_size", 32)
        max_samples = payload.get("max_samples", 500)
        
        async def progress_callback(processed, total, mode):
            pct = round((processed / total) * 100, 1) if total > 0 else 0
            ws_manager.broadcast_event("inference:progress", {
                "processed": processed, "total": total, "percent": pct, "mode": mode
            })
        
        result = await embedding_service.run_inference(
            paths=paths, mode=mode, batch_size=batch_size,
            max_samples=max_samples, progress_callback=progress_callback,
        )
        
        # Send partial results via WS for real-time visualization
        if mode == "embedding" and result.get("embeddings"):
            await websocket.send_json({
                "event": "inference:embeddings",
                "payload": {
                    "embeddings": result["embeddings"],
                    "labels": result.get("labels", []),
                    "sample_paths": result.get("sample_paths", []),
                    "total_processed": result.get("total_processed", 0),
                    "total_errors": result.get("total_errors", 0),
                }
            })
        elif mode == "classification" and result.get("predictions"):
            await websocket.send_json({
                "event": "inference:predictions",
                "payload": {
                    "predictions": result["predictions"],
                    "class_names": result.get("class_names", []),
                    "total_processed": result.get("total_processed", 0),
                    "total_errors": result.get("total_errors", 0),
                }
            })
        
        ws_manager.broadcast_event("inference:complete", {
            "mode": mode,
            "total_processed": result.get("total_processed", 0),
            "total_errors": result.get("total_errors", 0),
        })


def emit_metric(metric: str, value: float, step: int, epoch: Optional[int] = None):
    import time
    data = {
        "metric": metric,
        "value": value,
        "step": step,
        "epoch": epoch,
        "timestamp": time.time()
    }
    if len(metric_history.get(metric, [])) >= METRIC_HISTORY_SIZE:
        metric_history[metric].pop(0)
    metric_history.setdefault(metric, []).append(data)
    ws_manager.broadcast_event("metric:update", data)


def emit_gradient_norms(layer_names: List[str], norms: List[float], step: int, epoch: int):
    data = {
        "layer_names": layer_names,
        "norms": norms,
        "step": step,
        "epoch": epoch
    }
    ws_manager.broadcast_event("metric:gradient_norms", data)


def emit_epoch_summary(summary: EpochSummary):
    ws_manager.broadcast_event("epoch:complete", summary.model_dump())


def emit_confusion_matrix(matrix: ConfusionMatrixData):
    ws_manager.broadcast_event("metric:confusion_matrix", matrix.model_dump())


def emit_class_metrics(metrics: List[ClassMetrics]):
    ws_manager.broadcast_event("metric:class_metrics", [m.model_dump() for m in metrics])


def emit_parameter_stats(stats: List[ParameterStats]):
    ws_manager.broadcast_event("model:parameters", [s.model_dump() for s in stats])


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=SERVER_HOST, port=SERVER_PORT)
