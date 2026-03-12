"""
Transformer model implementation for time series forecasting.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Optional, Tuple
import math

from .base_model import BaseModel


class PositionalEncoding(nn.Module):
    """
    Positional encoding for Transformer models.
    """
    
    def __init__(self, d_model: int, max_len: int = 5000):
        """
        Initialize positional encoding.
        
        Args:
            d_model: Dimension of the model
            max_len: Maximum sequence length
        """
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input.
        
        Args:
            x: Input tensor of shape (sequence_length, batch_size, d_model)
            
        Returns:
            Tensor with positional encoding added
        """
        x = x + self.pe[:x.size(0), :]
        return x


class TransformerModel(BaseModel, nn.Module):
    """
    Transformer model for time series forecasting.
    
    This model implements a Transformer encoder for sequence-to-sequence
    time series forecasting with multi-head attention.
    """
    
    def __init__(self, input_size: int, d_model: int = 64, nhead: int = 4,
                 num_encoder_layers: int = 3, dim_feedforward: int = 128,
                 dropout: float = 0.1, output_size: int = 1,
                 max_sequence_length: int = 100, **kwargs):
        """
        Initialize Transformer model.
        
        Args:
            input_size: Number of input features
            d_model: Dimension of the model
            nhead: Number of attention heads
            num_encoder_layers: Number of encoder layers
            dim_feedforward: Dimension of feedforward network
            dropout: Dropout probability
            output_size: Number of output features
            max_sequence_length: Maximum sequence length
        """
        super().__init__(**kwargs)
        nn.Module.__init__(self)
        
        self.input_size = input_size
        self.d_model = d_model
        self.nhead = nhead
        self.num_encoder_layers = num_encoder_layers
        self.dim_feedforward = dim_feedforward
        self.dropout_rate = dropout
        self.output_size = output_size
        self.max_sequence_length = max_sequence_length
        
        # Input projection layer
        self.input_projection = nn.Linear(input_size, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, max_sequence_length)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False,
            activation='relu'
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers
        )
        
        # Output layer
        self.output_layer = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, output_size)
        )
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
        self._init_weights()
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.to(self.device)
    
    def _init_weights(self):
        """
        Initialize model weights.
        """
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the Transformer model.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size)
            
        Returns:
            Output tensor of shape (batch_size, output_size)
        """
        batch_size, seq_len, _ = x.size()
        
        # Project input to d_model
        x = self.input_projection(x)  # (batch_size, seq_len, d_model)
        x = self.dropout(x)
        
        # Reshape for transformer (seq_len, batch_size, d_model)
        x = x.transpose(0, 1)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Create mask (optional, for variable length sequences)
        mask = None  # We can add masking if needed
        
        # Transformer encoder
        encoded = self.transformer_encoder(x, mask=mask)
        
        # Use last time step for prediction
        last_step = encoded[-1, :, :]  # (batch_size, d_model)
        
        # Output layer
        output = self.output_layer(last_step)
        
        return output
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using the model.
        
        Args:
            X: Input features array of shape (n_samples, sequence_length, n_features)
            
        Returns:
            Predictions array of shape (n_samples, output_size)
        """
        self.eval()
        
        with torch.no_grad():
            # Convert to tensor
            X_tensor = torch.FloatTensor(X).to(self.device)
            
            # Make prediction
            predictions = self(X_tensor)
            
            # Convert to numpy
            predictions = predictions.cpu().numpy()
        
        return predictions
    
    def train_model(self, X_train: np.ndarray, y_train: np.ndarray,
                   X_val: np.ndarray = None, y_val: np.ndarray = None,
                   **kwargs) -> Dict[str, Any]:
        """
        Train the Transformer model.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features (optional)
            y_val: Validation targets (optional)
            **kwargs: Additional training parameters
            
        Returns:
            Training history dictionary
        """
        # This method should be implemented in training script
        import warnings
        warnings.warn(
            "Transformer training should be done through the training script. "
            "Returning untrained model."
        )
        
        return {
            "model": self,
            "training_loss": None,
            "validation_loss": None
        }
    
    def save(self, path: str):
        """
        Save model to file.
        
        Args:
            path: Path to save the model
        """
        torch.save({
            'model_state_dict': self.state_dict(),
            'model_params': {
                'input_size': self.input_size,
                'd_model': self.d_model,
                'nhead': self.nhead,
                'num_encoder_layers': self.num_encoder_layers,
                'dim_feedforward': self.dim_feedforward,
                'dropout': self.dropout_rate,
                'output_size': self.output_size,
                'max_sequence_length': self.max_sequence_length
            }
        }, path)
    
    @classmethod
    def load(cls, path: str, **kwargs):
        """
        Load model from file.
        
        Args:
            path: Path to the saved model
            **kwargs: Additional parameters
            
        Returns:
            Loaded model instance
        """
        checkpoint = torch.load(path, map_location='cpu')
        model_params = checkpoint['model_params']
        
        # Create model instance
        model = cls(**model_params, **kwargs)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        return model
    
    def get_config(self) -> Dict[str, Any]:
        """
        Get model configuration.
        
        Returns:
            Model configuration dictionary
        """
        return {
            'model_type': 'Transformer',
            'input_size': self.input_size,
            'd_model': self.d_model,
            'nhead': self.nhead,
            'num_encoder_layers': self.num_encoder_layers,
            'dim_feedforward': self.dim_feedforward,
            'dropout': self.dropout_rate,
            'output_size': self.output_size,
            'max_sequence_length': self.max_sequence_length
        }
