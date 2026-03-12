"""
LSTM model implementation for time series forecasting.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, Dict, Any
import warnings

from .base_model import BaseModel


class LSTMModel(BaseModel, nn.Module):
    """
    LSTM model for time series forecasting.
    
    This model implements a multi-layer LSTM architecture with optional
    attention mechanism for sequence-to-sequence forecasting.
    """
    
    def __init__(self, input_size: int, hidden_size: int = 64, 
                 num_layers: int = 2, output_size: int = 1,
                 dropout: float = 0.2, bidirectional: bool = False,
                 attention: bool = True, sequence_length: int = 10,
                 **kwargs):
        """
        Initialize LSTM model.
        
        Args:
            input_size: Number of input features
            hidden_size: LSTM hidden state size
            num_layers: Number of LSTM layers
            output_size: Number of output features (forecast horizon)
            dropout: Dropout probability
            bidirectional: Whether to use bidirectional LSTM
            attention: Whether to use attention mechanism
            sequence_length: Length of input sequences
        """
        super().__init__(**kwargs)
        nn.Module.__init__(self)
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        self.dropout_rate = dropout
        self.bidirectional = bidirectional
        self.attention = attention
        self.sequence_length = sequence_length
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        # Attention mechanism
        if attention:
            self.attention_layer = nn.Linear(
                hidden_size * (2 if bidirectional else 1), 1
            )
        
        # Output layer
        lstm_output_size = hidden_size * (2 if bidirectional else 1)
        self.fc = nn.Linear(lstm_output_size, output_size)
        
        # Batch normalization
        self.batch_norm = nn.BatchNorm1d(lstm_output_size)
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.to(self.device)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the LSTM model.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size)
            
        Returns:
            Output tensor of shape (batch_size, output_size)
        """
        batch_size = x.size(0)
        
        # Initialize hidden state
        hidden = self._init_hidden(batch_size)
        
        # LSTM forward pass
        lstm_out, hidden = self.lstm(x, hidden)
        
        # Apply attention if enabled
        if self.attention:
            attention_weights = F.softmax(
                self.attention_layer(lstm_out), dim=1
            )
            context_vector = torch.sum(attention_weights * lstm_out, dim=1)
        else:
            # Use last time step output
            context_vector = lstm_out[:, -1, :]
        
        # Apply batch normalization and dropout
        context_vector = self.batch_norm(context_vector)
        context_vector = self.dropout(context_vector)
        
        # Final output layer
        output = self.fc(context_vector)
        
        return output
    
    def _init_hidden(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Initialize hidden states for LSTM.
        
        Args:
            batch_size: Batch size
            
        Returns:
            Tuple of (hidden_state, cell_state)
        """
        num_directions = 2 if self.bidirectional else 1
        
        hidden_state = torch.zeros(
            self.num_layers * num_directions,
            batch_size,
            self.hidden_size
        ).to(self.device)
        
        cell_state = torch.zeros(
            self.num_layers * num_directions,
            batch_size,
            self.hidden_size
        ).to(self.device)
        
        return hidden_state, cell_state
    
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
        Train the LSTM model.
        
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
        # as it requires optimization and loss functions
        warnings.warn(
            "LSTM training should be done through the training script. "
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
                'hidden_size': self.hidden_size,
                'num_layers': self.num_layers,
                'output_size': self.output_size,
                'dropout': self.dropout_rate,
                'bidirectional': self.bidirectional,
                'attention': self.attention,
                'sequence_length': self.sequence_length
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
            'model_type': 'LSTM',
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'num_layers': self.num_layers,
            'output_size': self.output_size,
            'dropout': self.dropout_rate,
            'bidirectional': self.bidirectional,
            'attention': self.attention,
            'sequence_length': self.sequence_length
        }
