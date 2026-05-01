"""TinySimCLR model implementation for amphibian detection.

This is the SINGLE source of truth for the model architecture.
Both pretrain and finetune scripts import from here.
"""
import torch
import torch.nn as nn


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel attention.
    
    Uses bottleneck FC layers with ReLU activation and sigmoid gating.
    """

    def __init__(self, channels, reduction=4):
        super().__init__()
        reduced_channels = max(channels // reduction, 8)
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, reduced_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class DSBlock(nn.Module):
    """Depthwise Separable Convolution Block with optional SE attention.
    
    Combines depthwise convolution, pointwise convolution, batch norm,
    ReLU activation, and optional SE attention for efficient feature extraction.
    """

    def __init__(self, in_ch, out_ch, stride=1, use_se=False):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False
        )
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.se = SEBlock(out_ch) if use_se else None

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        if self.se is not None:
            x = self.se(x)
        return x


class TinySimCLR(nn.Module):
    """Tiny SimCLR model with DS-CNN backbone and projection head.
    
    Architecture (input [B, 1, 64, ~400]):
        Stem Conv [32, 32, ~200] ->
        DS-Block [64, 16, ~100] ->
        DS-Block [64, 16, ~100] ->
        DS-Block [128, 8, ~50] ->
        Global Avg Pool [128, 1, 1]
    
    Args:
        embedding_dim: Output dimension of projection head (default: 64)
        use_attention: Whether to add SE attention blocks (default: False)
        n_channels: Number of input channels (default: 1 for mono spectrograms)
    """

    def __init__(self, embedding_dim=64, use_attention=False, n_channels=1):
        super().__init__()

        # --- BACKBONE (deployed part) ---
        self.backbone = nn.Sequential(
            # Stem: [1, 64, ~400] -> [32, 32, ~200]
            nn.Conv2d(n_channels, 32, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            # Layer 1: [32, 32, ~200] -> [64, 16, ~100]
            DSBlock(32, 64, stride=2, use_se=use_attention),
            # Layer 2: [64, 16, ~100] -> [64, 16, ~100] (residual depth)
            DSBlock(64, 64, stride=1, use_se=use_attention),
            # Layer 3: [64, 16, ~100] -> [128, 8, ~50]
            DSBlock(64, 128, stride=2, use_se=use_attention),
            # Global pooling: [128, 8, ~50] -> [128, 1, 1]
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        # --- PROJECTION HEAD (training only, for SimCLR) ---
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, embedding_dim),
        )

    def forward(self, x):
        """Forward pass returning both backbone features and projected embeddings.
        
        Args:
            x: Input spectrogram [batch, channels, freq, time]
            
        Returns:
            features: Backbone features [batch, 128]
            embeddings: Projected embeddings [batch, embedding_dim]
        """
        h = self.backbone(x)  # [batch, 128, 1, 1]
        z = self.projection(h)  # [batch, embedding_dim]
        return h.flatten(1), z

    def get_features(self, x):
        """Extract features using only the backbone (for deployment / fine-tuning)."""
        return self.backbone(x).flatten(1)  # [batch, 128]


class FrogDetector(nn.Module):
    """Final deployment model: frozen backbone + lightweight classifier head.
    
    Args:
        backbone: Pretrained backbone from TinySimCLR
        num_classes: Number of output classes (default: 2 for frog/noise)
    """

    def __init__(self, backbone, num_classes=2):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        features = self.backbone(x).flatten(1)
        return self.classifier(features)

    def predict_proba(self, x):
        """Return softmax probabilities."""
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)


def count_parameters(model):
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def freeze_backbone(model):
    """Freeze all backbone parameters for fine-tuning."""
    for param in model.backbone.parameters():
        param.requires_grad = False


# ── Backward-compatible aliases ───────────────────────────────────────────
DS_Block = DSBlock  # Legacy name
FinalEdgeModel = FrogDetector  # Legacy name


if __name__ == "__main__":
    # Test without attention
    print("=" * 60)
    print("Model WITHOUT SE attention")
    print("=" * 60)
    model = TinySimCLR(embedding_dim=64, use_attention=False)
    print(f"Total parameters: {count_parameters(model):,}")
    backbone_params = count_parameters(model.backbone)
    proj_params = count_parameters(model.projection)
    print(f"  Backbone: {backbone_params:,}")
    print(f"  Projection head: {proj_params:,}")

    dummy = torch.randn(2, 1, 64, 400)
    features, embeddings = model(dummy)
    print(f"  Input: {dummy.shape}")
    print(f"  Features: {features.shape}")
    print(f"  Embeddings: {embeddings.shape}")
    print(f"  Under 70k: {count_parameters(model) < 70000}")

    # Test with attention
    print("\n" + "=" * 60)
    print("Model WITH SE attention")
    print("=" * 60)
    model_se = TinySimCLR(embedding_dim=64, use_attention=True)
    print(f"Total parameters: {count_parameters(model_se):,}")
    backbone_se = count_parameters(model_se.backbone)
    proj_se = count_parameters(model_se.projection)
    print(f"  Backbone: {backbone_se:,}")
    print(f"  Projection head: {proj_se:,}")
    print(f"  Extra from SE: {backbone_se - backbone_params:,}")
    features_se, embeddings_se = model_se(dummy)
    print(f"  Under 70k: {count_parameters(model_se) < 70000}")

    # Test FrogDetector
    print("\n" + "=" * 60)
    print("FrogDetector (deployment model)")
    print("=" * 60)
    detector = FrogDetector(model_se.backbone, num_classes=2)
    print(f"Parameters: {count_parameters(detector):,}")
    logits = detector(dummy)
    print(f"  Logits shape: {logits.shape}")
    probs = detector.predict_proba(dummy)
    print(f"  Probabilities shape: {probs.shape}")
