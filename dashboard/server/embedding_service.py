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
        self.model_type: Optional[str] = None  # 'backbone', 'classifier', or 'unknown'
        self.classifier_head: Optional[torch.nn.Module] = None
        self.num_classes: int = 2
        self.class_names: List[str] = ["noise", "frog"]
    
    def _inspect_checkpoint(self, model_path: str) -> dict:
        """Inspect a checkpoint file and return metadata about the model."""
        state_dict = torch.load(model_path, map_location=self.device)
        keys = list(state_dict.keys())
        
        info = {
            "keys": keys[:10],
            "total_params": len(keys),
            "model_type": "unknown",
            "embedding_dim": 64,
            "use_attention": False,
            "has_classifier": False,
            "num_classes": 2,
        }
        
        # Detect model type by key patterns
        has_projection = any('projection' in k for k in keys)
        has_backbone_stem = any('backbone.0' in k for k in keys)
        has_classifier = any('classifier' in k for k in keys)
        
        if has_backbone_stem and has_projection:
            info["model_type"] = "backbone"
            # Check for SE blocks (attention)
            info["use_attention"] = any('se' in k for k in keys)
        elif has_classifier:
            info["model_type"] = "classifier"
            info["has_classifier"] = True
            # Try to determine num_classes from classifier weight shape
            for k in keys:
                if 'classifier.weight' in k:
                    w = state_dict[k]
                    info["num_classes"] = w.shape[0] if w.dim() >= 2 else 2
                    break
        elif has_backbone_stem:
            info["model_type"] = "backbone"
        
        return info
    
    def load_model(self, model_path: Optional[str] = None) -> dict:
        """Load a model and return metadata."""
        if model_path is None:
            model_path = self.model_path
        
        if model_path and Path(model_path).exists():
            # First inspect the checkpoint
            info = self._inspect_checkpoint(model_path)
            
            state_dict = torch.load(model_path, map_location=self.device)
            use_attention = info["use_attention"]
            
            self.model = TinySimCLR(embedding_dim=64, use_attention=use_attention)
            self.model.load_state_dict(state_dict, strict=False)
            self.model.to(self.device)
            self.model.eval()
            
            self.model_type = info["model_type"]
            self.num_classes = info["num_classes"]
            
            # Update class names based on num_classes
            if self.num_classes == 2:
                self.class_names = ["noise", "frog"]
            else:
                self.class_names = [f"class_{i}" for i in range(self.num_classes)]
            
            print(f"Model loaded from {model_path} (type: {self.model_type})")
            return {
                **info,
                "path": model_path,
                "name": Path(model_path).name,
                "status": "loaded",
            }
        return {"status": "error", "error": f"Model not found: {model_path}"}
    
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
    
    def _preprocess_audio(self, audio_path: str):
        """Load and preprocess a single audio file into a spectrogram tensor."""
        import torchaudio
        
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
        return spectrogram.unsqueeze(0)
    
    def _discover_audio_files(self, paths: List[str], max_samples: int = 500) -> List[tuple]:
        """Discover audio files from paths, returning list of (path, inferred_label)."""
        audio_files = []
        for path_str in paths:
            path = Path(path_str)
            if path.is_dir():
                # Recursively find audio files
                for ext in ["*.wav", "*.mp3", "*.flac"]:
                    for f in sorted(path.rglob(ext)):
                        if len(audio_files) >= max_samples:
                            break
                        # Infer label from immediate parent folder name
                        parent_name = f.parent.name.lower()
                        inferred_label = self._infer_label(parent_name)
                        audio_files.append((str(f), inferred_label))
            elif path.is_file():
                parent_name = path.parent.name.lower()
                inferred_label = self._infer_label(parent_name)
                audio_files.append((str(path), inferred_label))
        return audio_files[:max_samples]
    
    def _infer_label(self, folder_name: str) -> int:
        """Infer a class label from a folder/file name."""
        # If we have frog/noise binary setup
        if self.num_classes == 2:
            frog_keywords = ["frog", "batrach", "anur", "rana", "call", "vocal", "chorus"]
            noise_keywords = ["noise", "bg", "background", "ambient", "wind", "rain"]
            for kw in frog_keywords:
                if kw in folder_name:
                    return 1
            for kw in noise_keywords:
                if kw in folder_name:
                    return 0
            return -1  # unknown
        return -1
    
    async def run_inference(
        self,
        paths: List[str],
        mode: str = "embedding",  # 'embedding' or 'classification'
        batch_size: int = 32,
        max_samples: int = 500,
        progress_callback=None,
    ) -> dict:
        """Run inference on audio files using the loaded model."""
        if not self.model:
            return {"error": "No model loaded. Load a model first."}
        
        self.model.eval()
        audio_files = self._discover_audio_files(paths, max_samples)
        
        if not audio_files:
            return {"error": "No audio files found in the specified paths."}
        
        if mode == "classification":
            return await self._run_classification(
                audio_files, batch_size, progress_callback
            )
        else:
            return await self._run_embedding_extraction(
                audio_files, batch_size, progress_callback
            )
    
    async def _run_embedding_extraction(
        self,
        audio_files: List[tuple],
        batch_size: int,
        progress_callback=None,
    ) -> dict:
        """Extract embeddings from audio files in batches."""
        all_embeddings = []
        all_labels = []
        all_paths = []
        errors = []
        
        total = len(audio_files)
        
        for i in range(0, total, batch_size):
            batch = audio_files[i:i + batch_size]
            batch_embeddings = []
            batch_labels = []
            batch_paths = []
            
            for audio_path, label in batch:
                try:
                    spec = self._preprocess_audio(audio_path)
                    with torch.no_grad():
                        features = self.model.get_features(spec.to(self.device))
                    batch_embeddings.append(features.cpu().numpy()[0])
                    batch_labels.append(label)
                    batch_paths.append(audio_path)
                except Exception as e:
                    errors.append({"file": audio_path, "error": str(e)})
            
            all_embeddings.extend(batch_embeddings)
            all_labels.extend(batch_labels)
            all_paths.extend(batch_paths)
            
            if progress_callback:
                processed = min(i + batch_size, total)
                await progress_callback(processed, total, "embedding")
        
        if all_embeddings:
            self.current_embeddings = np.array(all_embeddings)
            self.current_labels = np.array(all_labels) if all_labels else None
        
        return {
            "mode": "embedding",
            "embeddings": [e.tolist() for e in all_embeddings],
            "labels": all_labels,
            "sample_paths": all_paths,
            "total_processed": len(all_embeddings),
            "total_errors": len(errors),
            "errors": errors[:10],  # Limit error reporting
            "reduction_method": "none",
            "epoch": 0,
        }
    
    async def _run_classification(
        self,
        audio_files: List[tuple],
        batch_size: int,
        progress_callback=None,
    ) -> dict:
        """Run classification on audio files in batches."""
        # Build classifier head from backbone features
        classifier = torch.nn.Linear(128, self.num_classes).to(self.device)
        
        # If we have a classifier-type model, try to load its weights
        if self.model_type == "classifier":
            # The state dict should have classifier weights
            if self._classifier_state is not None:
                classifier.load_state_dict(self._classifier_state)
        
        classifier.eval()
        predictions = []
        errors = []
        total = len(audio_files)
        
        for i in range(0, total, batch_size):
            batch = audio_files[i:i + batch_size]
            
            for audio_path, true_label in batch:
                try:
                    spec = self._preprocess_audio(audio_path)
                    with torch.no_grad():
                        features = self.model.get_features(spec.to(self.device))
                        logits = classifier(features)
                        probs = torch.softmax(logits, dim=1)
                        pred_class = torch.argmax(probs, dim=1).item()
                        confidence = probs[0][pred_class].item()
                    
                    predictions.append({
                        "file": audio_path,
                        "filename": Path(audio_path).name,
                        "predicted_class": pred_class,
                        "predicted_label": self.class_names[pred_class] if pred_class < len(self.class_names) else f"class_{pred_class}",
                        "confidence": confidence,
                        "probabilities": probs[0].tolist(),
                        "true_label": true_label,
                        "correct": pred_class == true_label if true_label >= 0 else None,
                    })
                except Exception as e:
                    errors.append({"file": audio_path, "error": str(e)})
            
            if progress_callback:
                processed = min(i + batch_size, total)
                await progress_callback(processed, total, "classification")
        
        return {
            "mode": "classification",
            "predictions": predictions,
            "class_names": self.class_names,
            "num_classes": self.num_classes,
            "total_processed": len(predictions),
            "total_errors": len(errors),
            "errors": errors[:10],
        }
    
    # Store classifier state separately
    _classifier_state: Optional[dict] = None
    
    async def load_classifier_head(self, classifier_path: str) -> dict:
        """Load a separate classifier head weights file."""
        try:
            state_dict = torch.load(classifier_path, map_location=self.device)
            # If it's a sequential model (backbone + flatten + classifier),
            # extract just the classifier part
            keys = list(state_dict.keys())
            classifier_keys = {k: v for k, v in state_dict.items() if 'classifier' in k}
            if classifier_keys:
                self._classifier_state = classifier_keys
            else:
                # Assume it's a Linear layer state dict directly
                self._classifier_state = state_dict
            
            # Detect num_classes
            for k, v in self._classifier_state.items():
                if 'weight' in k and v.dim() >= 2:
                    self.num_classes = v.shape[0]
                    self.class_names = [f"class_{i}" for i in range(self.num_classes)]
                    break
            
            return {"status": "loaded", "path": classifier_path, "num_classes": self.num_classes}
        except Exception as e:
            return {"status": "error", "error": str(e)}
