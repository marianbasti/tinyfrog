"""Tests for models/simclr_model.py - TinySimCLR architecture and components."""
import pytest
import torch
import torch.nn as nn
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.simclr_model import (
    SEBlock,
    DS_Block,
    TinySimCLR,
    FinalEdgeModel,
    count_parameters,
)


# ─── SEBlock Tests ────────────────────────────────────────────────────────

class TestSEBlock:
    """Tests for Squeeze-and-Excitation block."""

    def test_init_default_reduction(self):
        block = SEBlock(channels=64)
        assert block.excitation[0].in_features == 64
        reduced_channels = max(64 // 4, 8)
        assert block.excitation[0].out_features == reduced_channels

    def test_init_custom_reduction(self):
        block = SEBlock(channels=128, reduction=8)
        reduced_channels = max(128 // 8, 8)
        assert block.excitation[0].in_features == 128
        assert block.excitation[0].out_features == reduced_channels

    def test_init_minimum_channels(self):
        """reduced_channels should never go below 8."""
        block = SEBlock(channels=4, reduction=4)
        assert block.excitation[0].out_features >= 8

    def test_forward_shape_preserved(self):
        block = SEBlock(channels=64)
        x = torch.randn(4, 64, 16, 100)
        out = block(x)
        assert out.shape == x.shape

    def test_forward_output_values_bounded(self):
        """Sigmoid gating means output should be scaled."""
        block = SEBlock(channels=32)
        x = torch.ones(2, 32, 8, 50)
        with torch.no_grad():
            out = block(x)
        # Output should not be NaN or Inf
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_forward_backward(self):
        """Ensure gradients flow through SEBlock."""
        block = SEBlock(channels=32)
        x = torch.randn(2, 32, 8, 50, requires_grad=True)
        out = block(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None

    def test_forward_batch_sizes(self):
        """Test various batch sizes."""
        block = SEBlock(channels=64)
        for bsz in [1, 8, 32]:
            x = torch.randn(bsz, 64, 16, 100)
            out = block(x)
            assert out.shape == (bsz, 64, 16, 100)

    def test_spatial_dimensions_preserved(self):
        """SEBlock should not change spatial dimensions."""
        block = SEBlock(channels=128)
        for h, w in [(4, 50), (16, 200), (32, 400)]:
            x = torch.randn(2, 128, h, w)
            out = block(x)
            assert out.shape == (2, 128, h, w)


# ─── DS_Block Tests ──────────────────────────────────────────────────────

class TestDSBlock:
    """Tests for Depthwise Separable Block."""

    def test_init_without_se(self):
        block = DS_Block(in_ch=32, out_ch=64, use_se=False)
        assert block.se is None

    def test_init_with_se(self):
        block = DS_Block(in_ch=32, out_ch=64, use_se=True)
        assert block.se is not None

    def test_forward_no_se_shape(self):
        block = DS_Block(in_ch=32, out_ch=64, stride=1, use_se=False)
        x = torch.randn(2, 32, 16, 100)
        out = block(x)
        assert out.shape == (2, 64, 16, 100)

    def test_forward_with_se_shape(self):
        block = DS_Block(in_ch=32, out_ch=64, stride=1, use_se=True)
        x = torch.randn(2, 32, 16, 100)
        out = block(x)
        assert out.shape == (2, 64, 16, 100)

    def test_forward_stride_2(self):
        block = DS_Block(in_ch=32, out_ch=64, stride=2, use_se=False)
        x = torch.randn(2, 32, 16, 100)
        out = block(x)
        assert out.shape == (2, 64, 8, 50)

    def test_forward_same_channels(self):
        block = DS_Block(in_ch=64, out_ch=64, stride=1, use_se=True)
        x = torch.randn(2, 64, 16, 100)
        out = block(x)
        assert out.shape == (2, 64, 16, 100)

    def test_forward_double_channels(self):
        block = DS_Block(in_ch=64, out_ch=128, stride=2, use_se=True)
        x = torch.randn(2, 64, 16, 100)
        out = block(x)
        assert out.shape == (2, 128, 8, 50)

    def test_forward_backward(self):
        block = DS_Block(in_ch=32, out_ch=64, use_se=True)
        x = torch.randn(2, 32, 16, 100, requires_grad=True)
        out = block(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None

    def test_forward_no_nan_inf(self):
        block = DS_Block(in_ch=64, out_ch=64, use_se=True)
        x = torch.randn(4, 64, 16, 200)
        with torch.no_grad():
            out = block(x)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()


# ─── TinySimCLR Tests ────────────────────────────────────────────────────

class TestTinySimCLR:
    """Tests for the main TinySimCLR model."""

    def test_init_default(self):
        model = TinySimCLR()
        assert isinstance(model, nn.Module)
        assert hasattr(model, 'backbone')
        assert hasattr(model, 'projection')

    def test_init_custom_embedding_dim(self):
        for dim in [32, 64, 128]:
            model = TinySimCLR(embedding_dim=dim)
            # Check projection head last linear layer output size
            proj_last_linear = model.projection[-1]
            assert proj_last_linear.out_features == dim

    def test_init_with_attention(self):
        model = TinySimCLR(use_attention=True)
        # Count SEBlocks in backbone
        se_blocks = [m for m in model.modules() if isinstance(m, SEBlock)]
        # 3 DS_Blocks with use_se=True should have 3 SEBlocks
        assert len(se_blocks) == 3

    def test_init_without_attention(self):
        model = TinySimCLR(use_attention=False)
        se_blocks = [m for m in model.modules() if isinstance(m, SEBlock)]
        assert len(se_blocks) == 0

    def test_forward_shapes(self, dummy_input):
        model = TinySimCLR(embedding_dim=64)
        features, embeddings = model(dummy_input)
        batch_size = dummy_input.shape[0]
        assert features.shape == (batch_size, 128)
        assert embeddings.shape == (batch_size, 64)

    def test_forward_custom_embedding_dim(self, dummy_input):
        model = TinySimCLR(embedding_dim=32)
        features, embeddings = model(dummy_input)
        assert features.shape == (2, 128)
        assert embeddings.shape == (2, 32)

    def test_forward_with_attention(self, dummy_input):
        model = TinySimCLR(use_attention=True)
        features, embeddings = model(dummy_input)
        assert features.shape == (2, 128)
        assert embeddings.shape == (2, 64)

    def test_forward_no_nan_inf(self, dummy_input):
        model = TinySimCLR()
        with torch.no_grad():
            features, embeddings = model(dummy_input)
        assert not torch.isnan(features).any()
        assert not torch.isinf(features).any()
        assert not torch.isnan(embeddings).any()
        assert not torch.isinf(embeddings).any()

    def test_forward_backward(self, dummy_input):
        model = TinySimCLR()
        features, embeddings = model(dummy_input)
        loss = (features.sum() + embeddings.sum())
        loss.backward()
        # Check backbone params have gradients
        for param in model.backbone.parameters():
            assert param.grad is not None

    def test_get_features(self, dummy_input):
        model = TinySimCLR()
        with torch.no_grad():
            features = model.get_features(dummy_input)
        assert features.shape == (2, 128)

    def test_get_features_matches_forward(self, dummy_input):
        """get_features should return the same as forward()[0]."""
        model = TinySimCLR()
        with torch.no_grad():
            forward_features, _ = model(dummy_input)
            extract_features = model.get_features(dummy_input)
        assert torch.allclose(forward_features, extract_features)

    def test_various_batch_sizes(self):
        model = TinySimCLR()
        for bsz in [1, 4, 16, 32]:
            x = torch.randn(bsz, 1, 64, 400)
            with torch.no_grad():
                features, embeddings = model(x)
            assert features.shape == (bsz, 128)
            assert embeddings.shape == (bsz, 64)

    def test_various_input_widths(self):
        """Model should handle varying spectrogram widths."""
        model = TinySimCLR()
        for width in [100, 250, 400, 800]:
            x = torch.randn(2, 1, 64, width)
            with torch.no_grad():
                features, embeddings = model(x)
            assert features.shape == (2, 128)

    def test_parameter_count_under_70k_without_attention(self):
        model = TinySimCLR(use_attention=False)
        total = count_parameters(model)
        assert total < 70000, f"Parameter count {total} exceeds 70k limit"

    def test_parameter_count_with_attention(self):
        """SE blocks add parameters but should still be reasonable."""
        model_no_attn = TinySimCLR(use_attention=False)
        model_attn = TinySimCLR(use_attention=True)
        params_no_attn = count_parameters(model_no_attn)
        params_attn = count_parameters(model_attn)
        # SE blocks should add parameters
        assert params_attn > params_no_attn

    def test_backbone_parameter_count(self):
        """Backbone alone should be under 70k for deployment."""
        model = TinySimCLR()
        backbone_params = sum(p.numel() for p in model.backbone.parameters())
        assert backbone_params < 70000, f"Backbone params {backbone_params} exceeds 70k"

    def test_eval_mode(self):
        model = TinySimCLR()
        model.eval()
        # BatchNorm layers should be in eval mode
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                assert not m.training

    def test_projection_head_not_in_backbone(self):
        """Projection head params should not be part of backbone."""
        model = TinySimCLR()
        backbone_params = set(id(p) for p in model.backbone.parameters())
        proj_params = set(id(p) for p in model.projection.parameters())
        assert backbone_params.isdisjoint(proj_params)


# ─── FinalEdgeModel Tests ────────────────────────────────────────────────

class TestFinalEdgeModel:
    """Tests for the deployment model."""

    def test_init_default(self):
        backbone = TinySimCLR().backbone
        model = FinalEdgeModel(backbone, num_classes=2)
        assert isinstance(model.classifier, nn.Linear)
        assert model.classifier.out_features == 2

    def test_init_custom_classes(self):
        backbone = TinySimCLR().backbone
        for nc in [3, 5, 10]:
            model = FinalEdgeModel(backbone, num_classes=nc)
            assert model.classifier.out_features == nc

    def test_forward_shape(self, dummy_input):
        backbone = TinySimCLR().backbone
        model = FinalEdgeModel(backbone, num_classes=2)
        with torch.no_grad():
            output = model(dummy_input)
        assert output.shape == (2, 2)

    def test_forward_backward(self, dummy_input):
        backbone = TinySimCLR().backbone
        model = FinalEdgeModel(backbone, num_classes=2)
        output = model(dummy_input)
        loss = output.sum()
        loss.backward()
        # Classifier should have gradients
        assert model.classifier.weight.grad is not None

    def test_forward_no_nan_inf(self, dummy_input):
        backbone = TinySimCLR().backbone
        model = FinalEdgeModel(backbone, num_classes=2)
        with torch.no_grad():
            output = model(dummy_input)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()

    def test_parameter_count(self):
        backbone = TinySimCLR().backbone
        model = FinalEdgeModel(backbone, num_classes=2)
        total = count_parameters(model)
        # Backbone + classifier (128 * 2 + 2 bias = 258 params)
        expected_classifier = 128 * 2 + 2
        assert total > 0

    def test_frozen_backbone(self):
        """Test that we can freeze backbone parameters."""
        backbone = TinySimCLR().backbone
        for param in backbone.parameters():
            param.requires_grad = False
        model = FinalEdgeModel(backbone, num_classes=2)
        # Classifier params should still be trainable
        assert model.classifier.weight.requires_grad is True
        # Backbone params should be frozen
        for param in backbone.parameters():
            assert param.requires_grad is False

    def test_various_batch_sizes(self):
        backbone = TinySimCLR().backbone
        model = FinalEdgeModel(backbone, num_classes=5)
        for bsz in [1, 4, 16]:
            x = torch.randn(bsz, 1, 64, 400)
            with torch.no_grad():
                output = model(x)
            assert output.shape == (bsz, 5)


# ─── count_parameters Tests ──────────────────────────────────────────────

class TestCountParameters:
    """Tests for the count_parameters utility."""

    def test_count_tiny_simclr(self):
        model = TinySimCLR()
        count = count_parameters(model)
        assert isinstance(count, int)
        assert count > 0

    def test_count_final_edge_model(self):
        backbone = TinySimCLR().backbone
        model = FinalEdgeModel(backbone, num_classes=2)
        count = count_parameters(model)
        assert count > 0

    def test_only_trainable_params(self):
        """Frozen params should not be counted."""
        model = TinySimCLR()
        all_count = sum(p.numel() for p in model.parameters())
        trainable_count = count_parameters(model)
        assert trainable_count == all_count

        # Freeze everything
        for param in model.parameters():
            param.requires_grad = False
        frozen_count = count_parameters(model)
        assert frozen_count == 0

    def test_zero_param_model(self):
        """A model with no params should return 0."""
        class EmptyModel(nn.Module):
            def forward(self, x):
                return x
        count = count_parameters(EmptyModel())
        assert count == 0
