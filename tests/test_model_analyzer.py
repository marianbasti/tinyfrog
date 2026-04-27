"""Tests for visualization/model_analyzer.py - Model analysis tools."""
import pytest
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.simclr_model import TinySimCLR
from visualization.model_analyzer import ModelAnalyzer


# ─── ModelAnalyzer Tests ──────────────────────────────────────────────────

class TestModelAnalyzer:
    """Tests for the model analysis tools."""

    def test_init(self):
        model = TinySimCLR()
        analyzer = ModelAnalyzer(model)
        assert analyzer.model is model

    # --- Parameter Statistics ---

    def test_get_parameter_statistics(self):
        model = TinySimCLR()
        analyzer = ModelAnalyzer(model)
        stats = analyzer.get_parameter_statistics()

        assert isinstance(stats, dict)
        assert len(stats) > 0

        for name, stat in stats.items():
            assert 'mean' in stat
            assert 'std' in stat
            assert 'min' in stat
            assert 'max' in stat
            assert 'norm' in stat
            assert 'shape' in stat
            assert 'num_params' in stat
            assert isinstance(stat['mean'], float)
            assert isinstance(stat['std'], float)

    def test_get_parameter_statistics_shape_matches(self):
        model = TinySimCLR()
        analyzer = ModelAnalyzer(model)
        stats = analyzer.get_parameter_statistics()

        for name, param in model.named_parameters():
            if param.requires_grad and name in stats:
                assert stats[name]['shape'] == list(param.shape)
                assert stats[name]['num_params'] == param.numel()

    def test_get_parameter_statistics_frozen_params_excluded(self):
        """Frozen parameters should not appear in statistics."""
        model = TinySimCLR()
        # Freeze backbone
        for p in model.backbone.parameters():
            p.requires_grad = False
        analyzer = ModelAnalyzer(model)
        stats = analyzer.get_parameter_statistics()

        # Only projection head params should be present
        for name in stats:
            assert 'projection' in name, f"Found unfrozen param: {name}"

    # --- Gradient Detection ---

    def test_detect_gradient_issues_no_grads(self):
        """Fresh model (no forward/backward) should have no gradient issues."""
        model = TinySimCLR()
        analyzer = ModelAnalyzer(model)
        issues = analyzer.detect_gradient_issues()

        assert 'vanishing_gradients' in issues
        assert 'exploding_gradients' in issues
        assert 'zero_gradients' in issues
        # No gradients yet, so no issues
        assert len(issues['vanishing_gradients']) == 0
        assert len(issues['exploding_gradients']) == 0

    def test_detect_gradient_issues_after_backward(self):
        """After a backward pass, should detect gradient info."""
        model = TinySimCLR()
        analyzer = ModelAnalyzer(model)
        x = torch.randn(2, 1, 64, 400)
        features, embeddings = model(x)
        loss = features.sum() + embeddings.sum()
        loss.backward()

        issues = analyzer.detect_gradient_issues()
        # Should have processed all params (no NaN/Inf means no exploding)
        assert isinstance(issues['vanishing_gradients'], list)
        assert isinstance(issues['exploding_gradients'], list)

    def test_detect_vanishing_gradients(self):
        """Test vanishing gradient detection with near-zero grads."""
        model = TinySimCLR()
        # Artificially set very small but non-zero gradients
        for param in model.parameters():
            param.grad = torch.ones_like(param) * 1e-8

        analyzer = ModelAnalyzer(model)
        issues = analyzer.detect_gradient_issues()
        assert len(issues['vanishing_gradients']) > 0

    def test_detect_exploding_gradients(self):
        """Test exploding gradient detection."""
        model = TinySimCLR()
        # Artificially set very large gradients
        for param in model.parameters():
            param.grad = torch.randn_like(param) * 200

        analyzer = ModelAnalyzer(model)
        issues = analyzer.detect_gradient_issues()
        assert len(issues['exploding_gradients']) > 0

    def test_detect_zero_gradients(self):
        """Test zero gradient detection."""
        model = TinySimCLR()
        # Set all gradients to exactly zero
        for param in model.parameters():
            param.grad = torch.zeros_like(param)

        analyzer = ModelAnalyzer(model)
        issues = analyzer.detect_gradient_issues()
        assert len(issues['zero_gradients']) > 0

    # --- Layer-wise Analysis ---

    def test_get_layer_wise_analysis(self):
        model = TinySimCLR()
        analyzer = ModelAnalyzer(model)
        df = analyzer.get_layer_wise_analysis()

        import pandas as pd
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
        expected_cols = ['Layer', 'Shape', 'Parameters', 'Mean', 'Std', 'Min', 'Max', 'Type']
        for col in expected_cols:
            assert col in df.columns

    def test_get_layer_wise_analysis_all_trainable(self):
        """With all params trainable, should return all layers."""
        model = TinySimCLR()
        analyzer = ModelAnalyzer(model)
        df = analyzer.get_layer_wise_analysis()

        total_params_in_df = df['Parameters'].sum()
        total_model_params = sum(p.numel() for p in model.parameters())
        assert total_params_in_df == total_model_params

    # --- Complexity Analysis ---

    def test_get_model_complexity_analysis(self):
        model = TinySimCLR()
        analyzer = ModelAnalyzer(model)
        complexity = analyzer.get_model_complexity_analysis()

        assert 'total_parameters' in complexity
        assert 'trainable_parameters' in complexity
        assert 'non_trainable_parameters' in complexity
        assert 'estimated_flops' in complexity
        assert 'parameter_efficiency_ratio' in complexity

        assert complexity['total_parameters'] > 0
        assert complexity['trainable_parameters'] <= complexity['total_parameters']

    def test_complexity_all_trainable(self):
        """When all params are trainable, ratio should be 1.0."""
        model = TinySimCLR()
        analyzer = ModelAnalyzer(model)
        complexity = analyzer.get_model_complexity_analysis()
        assert complexity['parameter_efficiency_ratio'] == 1.0

    def test_complexity_half_frozen(self):
        """When half the params are frozen, ratio should be ~0.5."""
        model = TinySimCLR()
        # Freeze projection head
        for p in model.projection.parameters():
            p.requires_grad = False
        analyzer = ModelAnalyzer(model)
        complexity = analyzer.get_model_complexity_analysis()

        assert 0 < complexity['parameter_efficiency_ratio'] < 1.0
        assert complexity['non_trainable_parameters'] > 0

    # --- Gradient Hooks ---

    def test_register_gradient_hooks(self):
        model = TinySimCLR()
        analyzer = ModelAnalyzer(model)
        analyzer.register_gradient_hooks()

        # Run forward + backward
        x = torch.randn(2, 1, 64, 400)
        features, embeddings = model(x)
        loss = features.sum()
        loss.backward()

        # Gradients should have been captured by hooks
        assert len(analyzer.gradients) > 0

    def test_register_activation_hooks(self):
        model = TinySimCLR()
        analyzer = ModelAnalyzer(model)
        analyzer.register_activation_hooks()

        x = torch.randn(2, 1, 64, 400)
        with torch.no_grad():
            features, embeddings = model(x)

        # Activations should have been captured
        assert len(analyzer.activations) > 0

    # --- Model Report ---

    def test_generate_model_report(self):
        model = TinySimCLR()
        analyzer = ModelAnalyzer(model)
        report = analyzer.generate_model_report()

        assert 'basic_stats' in report
        assert 'parameter_stats' in report
        assert 'complexity' in report
        assert 'gradient_analysis' in report
        assert 'layer_analysis' in report

    def test_model_report_basic_stats(self):
        model = TinySimCLR()
        analyzer = ModelAnalyzer(model)
        report = analyzer.generate_model_report()

        basic = report['basic_stats']
        assert basic['total_parameters'] > 0
        assert basic['trainable_parameters'] > 0
        assert basic['layers_count'] > 0
        assert basic['depth'] > 0

    # --- Gradient Flow Visualization (structural) ---

    def test_plot_gradient_flow_no_grads(self):
        """Should produce a figure even without gradients."""
        model = TinySimCLR()
        analyzer = ModelAnalyzer(model)
        fig = analyzer.plot_gradient_flow()
        assert fig is not None

    def test_plot_gradient_flow_with_grads(self):
        """After backward pass, gradient flow plot should have real data."""
        model = TinySimCLR()
        analyzer = ModelAnalyzer(model)

        x = torch.randn(2, 1, 64, 400)
        features, embeddings = model(x)
        loss = features.sum() + embeddings.sum()
        loss.backward()

        fig = analyzer.plot_gradient_flow()
        assert fig is not None

    # --- Parameter Heatmap ---

    def test_plot_parameter_heatmap(self):
        model = TinySimCLR()
        analyzer = ModelAnalyzer(model)
        fig = analyzer.plot_parameter_heatmap()
        assert fig is not None

    # --- Architecture Diagram ---

    def test_plot_architecture_diagram(self):
        model = TinySimCLR()
        analyzer = ModelAnalyzer(model)
        fig = analyzer.plot_architecture_diagram()
        assert fig is not None


# ─── Edge Cases ────────────────────────────────────────────────────────────

class TestModelAnalyzerEdgeCases:
    """Edge cases and boundary conditions."""

    def test_analyzer_with_simple_model(self):
        """Test with a very simple non-conv model."""
        simple = nn.Linear(10, 5)
        analyzer = ModelAnalyzer(simple)
        stats = analyzer.get_parameter_statistics()
        assert len(stats) > 0

    def test_analyzer_all_params_frozen(self):
        """Model with all parameters frozen."""
        model = TinySimCLR()
        for p in model.parameters():
            p.requires_grad = False
        analyzer = ModelAnalyzer(model)

        stats = analyzer.get_parameter_statistics()
        assert len(stats) == 0

    def test_layer_wise_analysis_all_frozen(self):
        """Layer-wise analysis with all params frozen."""
        model = TinySimCLR()
        for p in model.parameters():
            p.requires_grad = False
        analyzer = ModelAnalyzer(model)
        df = analyzer.get_layer_wise_analysis()
        assert len(df) == 0
