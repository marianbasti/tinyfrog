import numpy as np
from typing import Dict, Any, List, Optional
from sklearn.metrics import confusion_matrix, classification_report


class VisualizationService:
    def __init__(self):
        pass
    
    def generate_loss_curve(
        self,
        data: Dict[str, List[dict]],
        smoothing: Optional[float] = None
    ) -> Dict[str, Any]:
        train_loss = data.get("train_loss", [])
        val_loss = data.get("val_loss", [])
        
        train_steps = [p["step"] for p in train_loss]
        train_values = [p["value"] for p in train_loss]
        val_steps = [p["step"] for p in val_loss]
        val_values = [p["value"] for p in val_loss]
        
        if smoothing and smoothing > 0:
            train_values = self._moving_average(train_values, smoothing)
            val_values = self._moving_average(val_values, smoothing)
        
        return {
            "type": "scatter",
            "data": [
                {
                    "x": train_steps,
                    "y": train_values,
                    "mode": "lines",
                    "name": "Training Loss",
                    "line": {"color": "#1f77b4"}
                },
                {
                    "x": val_steps,
                    "y": val_values,
                    "mode": "lines",
                    "name": "Validation Loss",
                    "line": {"color": "#ff7f0e"}
                }
            ],
            "layout": {
                "title": "Training Loss Curve",
                "xaxis": {"title": "Step"},
                "yaxis": {"title": "Loss"},
                "showlegend": True
            }
        }
    
    def generate_confusion_matrix(
        self,
        matrix: List[List[int]],
        class_names: List[str],
        normalize: Optional[str] = None
    ) -> Dict[str, Any]:
        data = np.array(matrix)
        
        if normalize == "row":
            row_sums = data.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1
            data = data / row_sums
        
        elif normalize == "col":
            col_sums = data.sum(axis=0, keepdims=True)
            col_sums[col_sums == 0] = 1
            data = data / col_sums
        
        return {
            "type": "heatmap",
            "data": [
                {
                    "z": data.tolist(),
                    "x": class_names,
                    "y": class_names,
                    "colorscale": "Blues"
                }
            ],
            "layout": {
                "title": "Confusion Matrix",
                "xaxis": {"title": "Predicted"},
                "yaxis": {"title": "Actual"}
            }
        }
    
    def generate_roc_curve(
        self,
        y_true: List[int],
        y_scores: List[float],
        classes: List[str]
    ) -> Dict[str, Any]:
        from sklearn.metrics import roc_curve, auc
        
        fpr_data = {}
        tpr_data = {}
        roc_auc = {}
        
        n_classes = len(classes)
        
        if n_classes == 2:
            fpr, tpr, _ = roc_curve(y_true, y_scores)
            return {
                "type": "scatter",
                "data": [
                    {
                        "x": fpr,
                        "y": tpr,
                        "mode": "lines",
                        "name": f"ROC Curve (AUC = {auc(fpr, tpr):.3f})",
                        "line": {"color": "#1f77b4"}
                    },
                    {
                        "x": [0, 1],
                        "y": [0, 1],
                        "mode": "lines",
                        "name": "Random",
                        "line": {"color": "gray", "dash": "dash"}
                    }
                ],
                "layout": {
                    "title": "ROC Curve",
                    "xaxis": {"title": "False Positive Rate"},
                    "yaxis": {"title": "True Positive Rate"}
                }
            }
        
        else:
            y_true_onehot = self._one_hot_encode(y_true, n_classes)
            
            for i, class_name in enumerate(classes):
                fpr, tpr, _ = roc_curve(y_true_onehot[:, i], y_scores)
                fpr_data[class_name] = fpr
                tpr_data[class_name] = tpr
                roc_auc[class_name] = auc(fpr, tpr)
            
            traces = []
            colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
            
            for i, class_name in enumerate(classes):
                traces.append({
                    "x": fpr_data[class_name],
                    "y": tpr_data[class_name],
                    "mode": "lines",
                    "name": f"{class_name} (AUC = {roc_auc[class_name]:.3f})",
                    "line": {"color": colors[i % len(colors)]}
                })
            
            traces.append({
                "x": [0, 1],
                "y": [0, 1],
                "mode": "lines",
                "name": "Random",
                "line": {"color": "gray", "dash": "dash"}
            })
            
            return {
                "type": "scatter",
                "data": traces,
                "layout": {
                    "title": "ROC Curve (Multi-class)",
                    "xaxis": {"title": "False Positive Rate"},
                    "yaxis": {"title": "True Positive Rate"}
                }
            }
    
    def generate_embedding_2d(
        self,
        embeddings_2d: List[List[float]],
        labels: Optional[List[int]] = None,
        class_names: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        x = [e[0] for e in embeddings_2d]
        y = [e[1] for e in embeddings_2d]
        
        if labels:
            unique_labels = sorted(set(labels))
            colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                     "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
            
            traces = []
            for i, label in enumerate(unique_labels):
                mask = [l == label for l in labels]
                label_name = class_names[label] if class_names and label < len(class_names) else f"Class {label}"
                
                traces.append({
                    "x": [x[j] for j in range(len(x)) if mask[j]],
                    "y": [y[j] for j in range(len(y)) if mask[j]],
                    "mode": "markers",
                    "name": label_name,
                    "marker": {"color": colors[i % len(colors)], "size": 8},
                    "type": "scatter"
                })
            
            data = traces
        else:
            data = [{
                "x": x,
                "y": y,
                "mode": "markers",
                "marker": {"color": "#1f77b4", "size": 8},
                "type": "scatter"
            }]
        
        return {
            "data": data,
            "layout": {
                "title": "2D Embedding Projection",
                "xaxis": {"title": "Dimension 1"},
                "yaxis": {"title": "Dimension 2"},
                "showlegend": True
            }
        }
    
    def generate_embedding_3d(
        self,
        embeddings_3d: List[List[float]],
        labels: Optional[List[int]] = None,
        class_names: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        x = [e[0] for e in embeddings_3d]
        y = [e[1] for e in embeddings_3d]
        z = [e[2] for e in embeddings_3d]
        
        if labels:
            unique_labels = sorted(set(labels))
            colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                     "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
            
            traces = []
            for i, label in enumerate(unique_labels):
                mask = [l == label for l in labels]
                label_name = class_names[label] if class_names and label < len(class_names) else f"Class {label}"
                
                traces.append({
                    "x": [x[j] for j in range(len(x)) if mask[j]],
                    "y": [y[j] for j in range(len(y)) if mask[j]],
                    "z": [z[j] for j in range(len(z)) if mask[j]],
                    "mode": "markers",
                    "name": label_name,
                    "marker": {"color": colors[i % len(colors)], "size": 5},
                    "type": "scatter3d"
                })
            
            data = traces
        else:
            data = [{
                "x": x,
                "y": y,
                "z": z,
                "mode": "markers",
                "marker": {"color": "#1f77b4", "size": 5},
                "type": "scatter3d"
            }]
        
        return {
            "data": data,
            "layout": {
                "title": "3D Embedding Projection",
                "scene": {
                    "xaxis": {"title": "Dimension 1"},
                    "yaxis": {"title": "Dimension 2"},
                    "zaxis": {"title": "Dimension 3"}
                }
            }
        }
    
    def generate_parameter_histogram(
        self,
        stats: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        traces = []
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
        
        for i, stat in enumerate(stats[:10]):
            traces.append({
                "x": [stat["mean"]],
                "y": [stat["layer_name"]],
                "mode": "markers",
                "name": stat["layer_name"],
                "marker": {
                    "color": colors[i % len(colors)],
                    "size": 10,
                    "line": {
                        "width": 2,
                        "color": "black"
                    }
                },
                "error_x": {
                    "type": "data",
                    "array": [stat["std"]],
                    "arrayminus": [stat["std"]],
                    "color": "black"
                },
                "type": "scatter"
            })
        
        return {
            "data": traces,
            "layout": {
                "title": "Parameter Statistics by Layer",
                "xaxis": {"title": "Mean Value"},
                "yaxis": {"title": "Layer", "type": "category"},
                "orientation": "h"
            }
        }
    
    def _moving_average(self, data: List[float], window: int) -> List[float]:
        if len(data) < window:
            return data
        
        result = []
        for i in range(len(data)):
            start = max(0, i - window + 1)
            result.append(np.mean(data[start:i + 1]))
        
        return result
    
    def _one_hot_encode(self, labels: List[int], n_classes: int) -> np.ndarray:
        result = np.zeros((len(labels), n_classes))
        for i, label in enumerate(labels):
            result[i, label] = 1
        return result
    
    def generate_visualization(
        self,
        viz_type: str,
        params: Dict[str, Any]
    ) -> Dict[str, Any]:
        if viz_type == "loss_curve":
            return self.generate_loss_curve(params.get("data", {}), params.get("smoothing"))
        
        elif viz_type == "confusion_matrix":
            return self.generate_confusion_matrix(
                params.get("matrix", []),
                params.get("class_names", []),
                params.get("normalize")
            )
        
        elif viz_type == "roc_curve":
            return self.generate_roc_curve(
                params.get("y_true", []),
                params.get("y_scores", []),
                params.get("classes", [])
            )
        
        elif viz_type == "embedding_2d":
            return self.generate_embedding_2d(
                params.get("embeddings", []),
                params.get("labels"),
                params.get("class_names")
            )
        
        elif viz_type == "embedding_3d":
            return self.generate_embedding_3d(
                params.get("embeddings", []),
                params.get("labels"),
                params.get("class_names")
            )
        
        elif viz_type == "parameter_histogram":
            return self.generate_parameter_histogram(params.get("stats", []))
        
        return {"error": f"Unknown visualization type: {viz_type}"}
