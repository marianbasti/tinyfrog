"""TinySimCLR model implementation for amphibian detection."""
import torch
import torch.nn as nn


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel attention."""
    
    def __init__(self, channels, reduction=4):
        super().__init__()
        reduced_channels = max(channels // reduction, 8)  # Minimum 8 channels
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, reduced_channels, bias=False),
            nn.ReLU(),
            nn.Linear(reduced_channels, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _, _ = x.size()
        # Squeeze: global spatial information
        y = self.squeeze(x).view(b, c)
        # Excitation: channel-wise attention
        y = self.excitation(y).view(b, c, 1, 1)
        # Scale input by attention weights
        return x * y.expand_as(x)


class DS_Block(nn.Module):
    """Depthwise Separable Block for Edge Efficiency."""
    
    def __init__(self, in_ch, out_ch, stride=1, use_se=False):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False
        )
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU()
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
    """Tiny SimCLR model with backbone and projection head."""
    
    def __init__(self, embedding_dim=64, use_attention=False):
        super().__init__()
        
        # --- BACKBONE (The part we deploy) ---
        # Input: [Batch, 1, 64, ~400] (64 Mels, ~4s of audio at 16kHz)
        self.backbone = nn.Sequential(
            # Stem: 64x400 -> 32x200
            nn.Conv2d(1, 32, 3, stride=2, padding=1), 
            nn.ReLU(),
            
            # Layer 1: 32x200 -> 16x100
            DS_Block(32, 64, stride=2, use_se=use_attention),
            
            # Layer 2: 16x100 -> 16x100 (Deep features) - SE block most effective here
            DS_Block(64, 64, stride=1, use_se=use_attention),
            
            # Layer 3: 16x100 -> 8x50 - SE block for final features
            DS_Block(64, 128, stride=2, use_se=use_attention),
            
            # Global Average Pooling: Output [Batch, 128, 1, 1]
            nn.AdaptiveAvgPool2d((1, 1)) 
        )
        
        # --- PROJECTION HEAD (Training only) ---
        # Maps 128 -> 128 -> 64
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, embedding_dim)
        )

    def forward(self, x):
        """
        Forward pass through the model.
        
        Args:
            x: Input spectrogram of shape [batch, channels, height, width]
            
        Returns:
            h: Flattened features from backbone [batch, 128]
            z: Projected embeddings [batch, embedding_dim]
        """
        h = self.backbone(x)  # [batch, 128, 1, 1]
        z = self.projection(h)  # [batch, embedding_dim]
        return h.flatten(1), z  # [batch, 128], [batch, embedding_dim]

    def get_features(self, x):
        """Extract features using only the backbone (for deployment)."""
        h = self.backbone(x)
        return h.flatten(1)  # [batch, 128]


class FinalEdgeModel(nn.Module):
    """Final model for deployment with classifier head."""
    
    def __init__(self, pretrained_backbone, num_classes=2):
        super().__init__()
        # Freeze the backbone if it's pretrained
        self.backbone = pretrained_backbone
        self.classifier = nn.Linear(128, num_classes)
        
    def forward(self, x):
        x = self.backbone(x).flatten(1)  # Get features from backbone
        return self.classifier(x)


def count_parameters(model):
    """Count the number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test the model without attention
    print("Testing model WITHOUT attention:")
    model = TinySimCLR(embedding_dim=64, use_attention=False)
    print(f"Total parameters: {count_parameters(model)}")
    
    # Test forward pass
    dummy_input = torch.randn(2, 1, 64, 400)  # Batch of 2 spectrograms
    features, embeddings = model(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Features shape: {features.shape}")
    print(f"Embeddings shape: {embeddings.shape}")
    
    # Verify parameter count is under 70k
    backbone_params = count_parameters(model.backbone)
    total_params = count_parameters(model)
    print(f"Backbone parameters: {backbone_params}")
    print(f"Total parameters: {total_params}")
    print(f"Under 70k limit: {total_params < 70000}")
    
    # Test the model WITH attention
    print("\nTesting model WITH attention (SE blocks):")
    model_se = TinySimCLR(embedding_dim=64, use_attention=True)
    print(f"Total parameters: {count_parameters(model_se)}")
    features_se, embeddings_se = model_se(dummy_input)
    
    backbone_params_se = count_parameters(model_se.backbone)
    total_params_se = count_parameters(model_se)
    print(f"Backbone parameters: {backbone_params_se}")
    print(f"Total parameters: {total_params_se}")
    print(f"Under 70k limit: {total_params_se < 70000}")
    print(f"Additional parameters from SE blocks: {total_params_se - total_params}")