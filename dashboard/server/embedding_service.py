import torch
import numpy as np
from typing import List, Optional
from pathlib import Path
import sys

# Add server directory first for local models import
server_dir = str(Path(__file__).parent)
if server_dir not in sys.path:
    sys.path.insert(0, server_dir)

# Add project root for simclr_model import (dashboard/server -> tinyfrog)
project_root = str(Path(__file__).parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
import umap

# Import from local models.metrics first (takes precedence due to sys.path order)
from models.metrics import EmbeddingData, ClusterResult

# Import simclr_model via project root models package (extended by __init__.py)
from models.simclr_model import TinySimCLR

# Import visualization module after path is set
from visualization.embedding_extractor import extract_embeddings as legacy_extract


class EmbeddingService:
    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.current_embeddings: Optional[np.ndarray] = None
        self.current_labels: Optional[np.ndarray] = None
    
    def load_model(self, model_path: Optional[str] = None):
        if model_path is None:
            model_path = self.model_path
        
        if model_path and Path(model_path).exists():
            self.model = TinySimCLR(embedding_dim=64, use_attention=False)
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict, strict=False)
            self.model.to(self.device)
            self.model.eval()
            print(f"Model loaded from {model_path}")
            return True
        return False
    
    async def extract_embeddings(
        self,
        paths: List[str],
        batch_size: int = 32,
        model_path: Optional[str] = None
    ) -> EmbeddingData:
        if not self.model:
            if not self.load_model(model_path):
                return EmbeddingData(
                    embeddings=[],
                    epoch=0,
                    reduction_method="none"
                )
        
        embeddings_list = []
        
        for path_str in paths:
            path = Path(path_str)
            if path.is_dir():
                audio_files = list(path.glob("*.wav")) + list(path.glob("*.mp3"))
            elif path.is_file():
                audio_files = [path]
            else:
                continue
            
            for audio_file in audio_files[:100]:
                try:
                    embedding = self._extract_single_embedding(str(audio_file))
                    if embedding is not None:
                        embeddings_list.append(embedding.tolist())
                except Exception as e:
                    print(f"Error extracting embedding for {audio_file}: {e}")
                    continue
        
        if embeddings_list:
            self.current_embeddings = np.array(embeddings_list)
        
        return EmbeddingData(
            embeddings=embeddings_list,
            epoch=0,
            reduction_method="none"
        )
    
    def _extract_single_embedding(self, audio_path: str) -> Optional[torch.Tensor]:
        import torchaudio
        
        try:
            waveform, sample_rate = torchaudio.load(audio_path)
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            
            if sample_rate != 16000:
                resampler = torchaudio.transforms.Resample(sample_rate, 16000)
                waveform = resampler(waveform)
            
            spectrogram = torchaudio.transforms.MelSpectrogram(
                sample_rate=16000,
                n_mels=64,
                n_fft=400,
                hop_length=160
            )(waveform)
            
            spectrogram = torch.log(spectrogram + 1e-8)
            spectrogram = spectrogram.unsqueeze(0)
            
            with torch.no_grad():
                embedding = self.model.get_features(spectrogram.to(self.device))
            
            return embedding.squeeze()
        
        except Exception as e:
            print(f"Error processing {audio_path}: {e}")
            return None
    
    async def reduce_dimensions(
        self,
        embeddings: np.ndarray,
        method: str = "umap",
        n_components: int = 2
    ) -> np.ndarray:
        if embeddings is None or len(embeddings) == 0:
            return np.array([])
        
        if method == "pca":
            pca = PCA(n_components=n_components)
            return pca.fit_transform(embeddings)
        
        elif method == "tsne":
            tsne = TSNE(n_components=n_components, random_state=42, perplexity=min(30, len(embeddings) - 1))
            return tsne.fit_transform(embeddings)
        
        elif method == "umap":
            reducer = umap.UMAP(n_components=n_components, random_state=42)
            return reducer.fit_transform(embeddings)
        
        return embeddings[:, :n_components] if embeddings.shape[1] >= n_components else embeddings
    
    async def cluster_embeddings(
        self,
        method: str = "kmeans",
        n_clusters: int = 2
    ) -> ClusterResult:
        if self.current_embeddings is None or len(self.current_embeddings) == 0:
            return ClusterResult(
                labels=[],
                n_clusters=0,
                method=method
            )
        
        embeddings = self.current_embeddings
        
        if method == "kmeans":
            clusterer = KMeans(n_clusters=n_clusters, random_state=42)
            labels = clusterer.fit_predict(embeddings)
            inertia = clusterer.inertia_
            silhouette = silhouette_score(embeddings, labels) if len(np.unique(labels)) > 1 else 0.0
        
        elif method == "dbscan":
            clusterer = DBSCAN(eps=0.5, min_samples=5)
            labels = clusterer.fit_predict(embeddings)
            inertia = None
            silhouette = silhouette_score(embeddings, labels) if len(np.unique(labels)) > 1 else 0.0
            n_clusters = len(np.unique(labels))
        
        else:
            labels = np.zeros(len(embeddings), dtype=int)
            inertia = None
            silhouette = 0.0
        
        return ClusterResult(
            labels=labels.tolist(),
            n_clusters=n_clusters,
            method=method,
            silhouette_score=float(silhouette),
            inertia=float(inertia) if inertia is not None else None
        )
