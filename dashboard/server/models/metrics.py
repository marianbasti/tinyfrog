from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from datetime import datetime


class MetricPoint(BaseModel):
    step: int
    value: float
    timestamp: float


class TrainingMetric(BaseModel):
    metric: str
    value: float
    step: int
    epoch: Optional[int] = None
    timestamp: float


class GradientNorms(BaseModel):
    layer_names: List[str]
    norms: List[float]
    step: int
    epoch: int


class EmbeddingData(BaseModel):
    embeddings: List[List[float]]
    labels: Optional[List[int]] = None
    sample_paths: Optional[List[str]] = None
    epoch: int
    reduction_method: str = "umap"


class ClusterResult(BaseModel):
    labels: List[int]
    n_clusters: int
    method: str
    silhouette_score: Optional[float] = None
    inertia: Optional[float] = None


class ConfusionMatrixData(BaseModel):
    matrix: List[List[int]]
    classNames: List[str]
    epoch: int


class ClassMetrics(BaseModel):
    class_name: str
    precision: float
    recall: float
    f1_score: float
    support: int
    epoch: int


class EpochSummary(BaseModel):
    epoch: int
    train_loss: float
    val_loss: Optional[float] = None
    train_acc: Optional[float] = None
    val_acc: Optional[float] = None
    learning_rate: float
    duration: float
    timestamp: float


class ParameterStats(BaseModel):
    layer_name: str
    mean: float
    std: float
    min: float
    max: float
    sparsity: Optional[float] = None


class TrainingStatus(BaseModel):
    is_training: bool
    current_epoch: int
    total_epochs: int
    current_step: int
    started_at: Optional[datetime] = None
    config: Dict[str, Any] = {}


class VisualizationRequest(BaseModel):
    type: str
    params: Dict[str, Any]


class EmbeddingExtractionRequest(BaseModel):
    paths: List[str]
    batch_size: int = 32


class ClusteringRequest(BaseModel):
    method: str = "kmeans"
    n_clusters: int = 2
