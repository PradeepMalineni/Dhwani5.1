"""
Modern transformer-based sign recognition models
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
from .attention_mechanisms import PositionalEncoding, MultiHeadAttention, TemporalAttention, SpatialAttention


class SignTransformer(nn.Module):
    """Modern transformer-based sign recognition model"""
    
    def __init__(self, 
                 input_dim: int = 1629,  # MediaPipe landmarks
                 d_model: int = 512,
                 nhead: int = 8,
                 num_layers: int = 6,
                 vocab_size: int = 1000,
                 max_seq_len: int = 60,
                 dropout: float = 0.1):
        super().__init__()
        
        self.d_model = d_model
        self.vocab_size = vocab_size
        
        # Input projection
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout)
        )
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len)
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=2048,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # Attention mechanisms
        self.temporal_attention = TemporalAttention(d_model, dropout)
        self.spatial_attention = SpatialAttention(d_model)
        
        # Classification heads
        self.word_classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, vocab_size)
        )
        
        # Multi-task heads
        self.gesture_classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, 50)  # Gesture types
        )
        
        self.confidence_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
            nn.Sigmoid()
        )
        
        # Feature extraction head
        self.feature_extractor = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model)
        )
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: Input landmarks [batch_size, seq_len, input_dim]
            mask: Optional padding mask [batch_size, seq_len]
        Returns:
            Dictionary containing predictions and features
        """
        batch_size, seq_len, _ = x.shape
        
        # Input projection
        x = self.input_projection(x)  # [batch_size, seq_len, d_model]
        
        # Add positional encoding
        x = x.transpose(0, 1)  # [seq_len, batch_size, d_model]
        x = self.pos_encoding(x)
        x = x.transpose(0, 1)  # [batch_size, seq_len, d_model]
        
        # Transformer encoding
        encoded = self.transformer(x, src_key_padding_mask=mask)
        
        # Apply attention mechanisms
        temporal_features = self.temporal_attention(encoded, mask)
        spatial_features = self.spatial_attention(temporal_features)
        
        # Global pooling
        if mask is not None:
            # Masked average pooling
            mask_expanded = mask.unsqueeze(-1).expand_as(spatial_features)
            spatial_features = spatial_features.masked_fill(mask_expanded, 0)
            pooled = spatial_features.sum(dim=1) / (~mask).sum(dim=1, keepdim=True)
        else:
            pooled = spatial_features.mean(dim=1)
        
        # Extract features
        features = self.feature_extractor(pooled)
        
        # Multi-task predictions
        word_pred = self.word_classifier(features)
        gesture_pred = self.gesture_classifier(features)
        confidence = self.confidence_head(features)
        
        return {
            'word_prediction': word_pred,
            'gesture_prediction': gesture_pred,
            'confidence': confidence,
            'features': features,
            'attention_weights': spatial_features  # For visualization
        }
