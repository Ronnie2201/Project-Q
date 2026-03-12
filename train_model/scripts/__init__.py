"""
Scripts package for model training pipeline.
"""

__version__ = '1.0.0'
__author__ = 'ML Pipeline Team'

from .download_data import download_data
from .preprocess_data import preprocess_data
from .train_model import train_model
from .evaluate_model import evaluate_model
from .deploy_model import deploy_model

__all__ = [
    'download_data',
    'preprocess_data',
    'train_model',
    'evaluate_model',
    'deploy_model'
]
