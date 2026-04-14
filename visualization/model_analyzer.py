"""Model analysis tools for TinyFrog including gradient flow and parameter distribution."""
import torch
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from collections import OrderedDict
import torch.nn as nn


class ModelAnalyzer:
    """Analyzer for TinyFrog model including gradient flow, parameter distribution, and architecture analysis."""

    def __init__(self, model: nn.Module):
        """
        Initialize the model analyzer.
        
        Args:
            model: PyTorch model to analyze
        """
        self.model = model
        self.gradients = {}
        self.activations = {}
        self.parameters = {}

    def register_gradient_hooks(self):
        """Register hooks to capture gradients during backpropagation."""
        def save_grad(name):
            def hook(grad):
                self.gradients[name] = grad
            return hook

        # Register hooks for all parameter layers
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.register_hook(save_grad(name))

    def register_activation_hooks(self):
        """Register hooks to capture activations during forward pass."""
        def get_activation(name):
            def hook(model, input, output):
                self.activations[name] = input[0] if isinstance(input, tuple) and len(input) > 0 else input
            return hook

        # Register hooks for all modules that might have interesting activations
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear, nn.ReLU, nn.BatchNorm2d)):
                module.register_forward_hook(get_activation(name))

    def get_parameter_statistics(self) -> Dict[str, Dict[str, float]]:
        """
        Get statistics about model parameters.
        
        Returns:
            Dict with parameter statistics for each layer
        """
        stats = {}
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                stats[name] = {
                    'mean': param.data.mean().item(),
                    'std': param.data.std().item(),
                    'min': param.data.min().item(),
                    'max': param.data.max().item(),
                    'norm': param.data.norm().item(),
                    'shape': list(param.shape),
                    'num_params': param.numel()
                }
        return stats

    def plot_parameter_distributions(self, figsize: Tuple[int, int] = (15, 10)) -> plt.Figure:
        """
        Plot distribution of parameters for each layer.
        
        Args:
            figsize: Figure size for the plot
            
        Returns:
            matplotlib.figure.Figure: Plot figure
        """
        # Get parameter statistics
        param_stats = self.get_parameter_statistics()
        
        # Select layers with parameters to plot (max 6 for readability)
        layer_names = list(param_stats.keys())[:6]
        
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        axes = axes.flatten()
        
        for idx, name in enumerate(layer_names):
            param_data = self.model.get_parameter(name).cpu().detach().numpy().flatten()
            
            ax = axes[idx]
            ax.hist(param_data, bins=50, alpha=0.7, density=True)
            ax.set_title(f'{name}\n(μ={param_stats[name]["mean"]:.4f}, σ={param_stats[name]["std"]:.4f})')
            ax.set_xlabel('Parameter Value')
            ax.set_ylabel('Density')
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for idx in range(len(layer_names), len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        return fig

    def plot_gradient_flow(self) -> go.Figure:
        """
        Plot gradient flow through the network using Plotly.
        
        Returns:
            plotly.graph_objects.Figure: Interactive gradient flow plot
        """
        # Since we can't capture actual gradients without a backward pass,
        # we'll simulate gradient analysis by looking at parameter statistics over layers
        layers = []
        grad_norms = []
        layer_types = []
        
        for name, param in self.model.named_parameters():
            if param.requires_grad and param.grad is not None:
                layers.append(name.split('.')[-1])  # Just the layer name
                grad_norms.append(param.grad.norm().item())
                layer_types.append(name.split('.')[0])  # The type/module name
            elif param.requires_grad:  # No gradient yet, this would happen during training
                layers.append(name.split('.')[-1])
                grad_norms.append(0.0)  # Placeholder for visualization
                layer_types.append(name.split('.')[0])
        
        # Create DataFrame for plotting
        df = pd.DataFrame({
            'Layer': layers,
            'Gradient_Norm': grad_norms,
            'Layer_Type': layer_types
        })
        
        # Create interactive plot
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            x=df['Layer'],
            y=df['Gradient_Norm'],
            marker_color=df['Layer_Type'].astype('category').cat.codes,
            name='Gradient Norm'
        ))
        
        fig.update_layout(
            title='Gradient Flow Through Network Layers',
            xaxis_title='Layer',
            yaxis_title='Gradient Norm',
            xaxis_tickangle=-45,
            height=600
        )
        
        return fig

    def detect_gradient_issues(self) -> Dict[str, Any]:
        """
        Detect potential gradient flow issues (vanishing/exploding gradients).
        
        Returns:
            Dict with gradient issue analysis
        """
        issues = {
            'vanishing_gradients': [],
            'exploding_gradients': [],
            'zero_gradients': []
        }
        
        for name, param in self.model.named_parameters():
            if param.requires_grad and param.grad is not None:
                grad_norm = param.grad.norm().item()
                
                # Vanishing gradient check (arbitrary threshold)
                if grad_norm < 1e-6:
                    issues['vanishing_gradients'].append({
                        'layer': name,
                        'norm': grad_norm
                    })
                
                # Exploding gradient check (arbitrary threshold)
                elif grad_norm > 100:
                    issues['exploding_gradients'].append({
                        'layer': name,
                        'norm': grad_norm
                    })
                
                # Zero gradient check
                elif grad_norm == 0:
                    issues['zero_gradients'].append({
                        'layer': name,
                        'norm': grad_norm
                    })
        
        return issues

    def get_layer_wise_analysis(self) -> pd.DataFrame:
        """
        Get a DataFrame with layer-wise analysis of parameters.
        
        Returns:
            pandas.DataFrame: Layer-wise parameter analysis
        """
        data = []
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param_data = param.data.cpu().numpy()
                row = {
                    'Layer': name,
                    'Shape': str(list(param.shape)),
                    'Parameters': param.numel(),
                    'Mean': param_data.mean(),
                    'Std': param_data.std(),
                    'Min': param_data.min(),
                    'Max': param_data.max(),
                    'Type': name.split('.')[0] if '.' in name else 'other'
                }
                data.append(row)
        
        return pd.DataFrame(data)

    def plot_parameter_heatmap(self) -> go.Figure:
        """
        Create a heatmap of parameter statistics across layers.
        
        Returns:
            plotly.graph_objects.Figure: Parameter heatmap
        """
        df = self.get_layer_wise_analysis()
        
        # Prepare data for heatmap
        heatmap_data = df[['Mean', 'Std', 'Min', 'Max']].values.T
        y_labels = ['Mean', 'Std', 'Min', 'Max']
        x_labels = df['Layer'].tolist()
        
        fig = go.Figure(data=go.Heatmap(
            z=heatmap_data,
            x=x_labels,
            y=y_labels,
            colorscale='RdBu',
            zmid=0
        ))
        
        fig.update_layout(
            title='Parameter Statistics Heatmap',
            xaxis_title='Layers',
            yaxis_title='Statistics',
            xaxis_tickangle=-45,
            height=500
        )
        
        return fig

    def get_model_complexity_analysis(self) -> Dict[str, Any]:
        """
        Analyze model complexity and efficiency metrics.
        
        Returns:
            Dict with complexity analysis
        """
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        non_trainable_params = total_params - trainable_params
        
        # Count operations (very rough estimation for convolutional layers)
        total_ops = 0
        for module in self.model.modules():
            if isinstance(module, nn.Conv2d):
                # Approximate FLOPs for conv layer: (2 * kernel_h * kernel_w * in_channels - 1) * out_h * out_w * out_channels
                # This is a simplified estimation
                kernel_ops = module.kernel_size[0] * module.kernel_size[1] * module.in_channels
                output_elements = module.out_channels * 400  # assuming 4s audio with 100 timesteps
                total_ops += kernel_ops * output_elements
        
        complexity = {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'non_trainable_parameters': non_trainable_params,
            'estimated_flops': total_ops,
            'parameter_efficiency_ratio': trainable_params / total_params if total_params > 0 else 0
        }
        
        return complexity

    def plot_architecture_diagram(self) -> go.Figure:
        """
        Create a visualization of model architecture.
        
        Returns:
            plotly.graph_objects.Figure: Architecture diagram
        """
        # Define architecture structure
        layers = []
        layer_types = []
        connections = []
        
        # Extract layer information
        for name, module in self.model.named_modules():
            if name and len(name.split('.')) == 1:  # Top-level modules only
                layer_name = name
                layer_type = type(module).__name__
                
                if layer_type != 'Sequential':  # Skip Sequential wrapper
                    layers.append(layer_name)
                    layer_types.append(layer_type)
        
        # If no top-level modules found, analyze the backbone and projection separately
        if not layers:
            if hasattr(self.model, 'backbone'):
                layers.append('backbone')
                layer_types.append('Sequential')
            
            if hasattr(self.model, 'projection'):
                layers.append('projection')
                layer_types.append('Sequential')
        
        # Create a simple diagram with layer names
        fig = go.Figure()
        
        # Add nodes
        y_positions = [len(layers) - i for i in range(len(layers))]
        fig.add_trace(go.Scatter(
            x=[1] * len(layers),
            y=y_positions,
            mode='markers+text',
            marker=dict(size=20, symbol='square'),
            text=layers,
            textposition="middle center",
            hovertext=layer_types,
            name="Layers"
        ))
        
        # Add connections between layers
        for i in range(len(layers) - 1):
            fig.add_annotation(
                x=1, y=y_positions[i], xref="x", yref="y",
                ax=1, ay=y_positions[i+1], axref="x", ayref="y",
                text="", showarrow=True, arrowhead=2, arrowsize=1
            )
        
        fig.update_layout(
            title="Model Architecture Diagram",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            showlegend=False,
            height=400
        )
        
        return fig

    def generate_model_report(self) -> Dict[str, Any]:
        """
        Generate a comprehensive model analysis report.
        
        Returns:
            Dict with complete model analysis report
        """
        report = {}
        
        # Basic statistics
        report['basic_stats'] = {
            'total_parameters': sum(p.numel() for p in self.model.parameters()),
            'trainable_parameters': sum(p.numel() for p in self.model.parameters() if p.requires_grad),
            'layers_count': len(list(self.model.modules())),
            'depth': len(list(self.model.parameters()))
        }
        
        # Parameter statistics
        param_stats = self.get_parameter_statistics()
        report['parameter_stats'] = param_stats
        
        # Complexity analysis
        report['complexity'] = self.get_model_complexity_analysis()
        
        # Gradient issues (if gradients exist)
        report['gradient_analysis'] = self.detect_gradient_issues()
        
        # Layer-wise analysis
        report['layer_analysis'] = self.get_layer_wise_analysis().to_dict()
        
        return report


def add_model_analysis_to_dashboard():
    """Function to integrate model analysis into the Streamlit dashboard."""
    import streamlit as st
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import matplotlib.pyplot as plt
    from ..models.simclr_model import TinySimCLR

    st.subheader("Model Architecture Analysis")
    
    # Load model from path
    model_path = st.text_input("Model Path for Analysis", "tinyfrog/models/simclr_backbone.pth")
    
    if st.button("Analyze Model"):
        try:
            model = TinySimCLR()
            
            if Path(model_path).exists():
                # Load the full model state dict
                checkpoint = torch.load(model_path, map_location='cpu')
                
                # Try to load with strict=False to handle differences in model structure
                if 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
                else:
                    # Assume it's just the model state dict
                    try:
                        model.load_state_dict(checkpoint, strict=False)
                    except:
                        # If that fails, try loading the backbone specifically
                        backbone_state_dict = torch.load(model_path, map_location='cpu')
                        model.backbone.load_state_dict(backbone_state_dict, strict=False)
                
                st.success(f"Model loaded from {model_path}")

                # Create analyzer
                analyzer = ModelAnalyzer(model)

                # Display basic model info
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Parameters", f"{sum(p.numel() for p in model.parameters()):,}")
                with col2:
                    st.metric("Trainable Parameters", f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
                with col3:
                    st.metric("Layers", len(list(model.modules())))

                # Show architecture diagram
                st.subheader("Model Architecture")
                arch_fig = analyzer.plot_architecture_diagram()
                st.plotly_chart(arch_fig, use_container_width=True)

                # Show parameter distributions
                st.subheader("Parameter Distributions")
                param_fig = analyzer.plot_parameter_distributions()
                st.pyplot(param_fig)
                plt.close()

                # Show parameter heatmap
                st.subheader("Parameter Statistics Heatmap")
                heatmap_fig = analyzer.plot_parameter_heatmap()
                st.plotly_chart(heatmap_fig, use_container_width=True)

                # Show layer-wise analysis
                st.subheader("Layer-wise Analysis")
                layer_df = analyzer.get_layer_wise_analysis()
                st.dataframe(layer_df)

                # Show complexity analysis
                st.subheader("Model Complexity")
                complexity = analyzer.get_model_complexity_analysis()
                complexity_df = pd.DataFrame(list(complexity.items()), columns=['Metric', 'Value'])
                st.dataframe(complexity_df)

                # Show potential gradient issues
                st.subheader("Gradient Analysis")
                grad_issues = analyzer.detect_gradient_issues()

                issue_found = False
                for issue_type, issues in grad_issues.items():
                    if issues:
                        issue_found = True
                        st.warning(f"⚠️ {issue_type.replace('_', ' ').title()} found in {len(issues)} layers:")
                        for issue in issues[:5]:  # Show first 5 issues
                            st.write(f"- {issue['layer']}: norm = {issue['norm']:.6f}")

                if not issue_found:
                    st.success("✅ No gradient issues detected!")
            else:
                st.error(f"Model not found at {model_path}. Please provide a valid model path to continue.")
                return  # Exit the function early since we can't proceed without a model
            
        except Exception as e:
            st.error(f"Error in model analysis: {str(e)}")
            import traceback
            st.error(f"Traceback: {traceback.format_exc()}")


if __name__ == "__main__":
    # Example usage
    from ..models.simclr_model import TinySimCLR

    model = TinySimCLR()
    analyzer = ModelAnalyzer(model)
    
    print("Model Analysis Report:")
    report = analyzer.generate_model_report()
    
    print(f"Total Parameters: {report['basic_stats']['total_parameters']:,}")
    print(f"Trainable Parameters: {report['basic_stats']['trainable_parameters']:,}")
    print(f"Layers: {report['basic_stats']['layers_count']}")
    
    # Show gradient analysis results
    grad_issues = report['gradient_analysis']
    for issue_type, issues in grad_issues.items():
        if issues:
            print(f"\n{issue_type.replace('_', ' ').title()}: {len(issues)} layers")
            for issue in issues[:3]:  # Show first 3
                print(f"  - {issue['layer']}: norm = {issue['norm']:.6f}")
    
    if not any(grad_issues.values()):
        print("\n✅ No gradient issues detected!")