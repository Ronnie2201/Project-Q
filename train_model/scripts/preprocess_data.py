"""
Script for preprocessing raw data.
"""

import os
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, List, Tuple
import yaml
from datetime import datetime
import logging

from config import Config
from data_pipeline import DataPipeline
from utils import setup_logging, create_directory

logger = logging.getLogger(__name__)


def preprocess_data(input_path: Optional[str] = None,
                    config_path: Optional[str] = None,
                    output_dir: Optional[str] = None,
                    **kwargs) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Preprocess raw data.
    
    Args:
        input_path: Path to raw data file
        config_path: Path to configuration file
        output_dir: Output directory for processed data
        **kwargs: Additional parameters
        
    Returns:
        Tuple of (processed DataFrame, preprocessing metadata)
    """
    setup_logging()
    logger.info("Starting data preprocessing")
    
    # Load configuration
    if config_path:
        config = Config(config_path)
    else:
        config = Config()
    
    # Set output directory
    if output_dir is None:
        output_dir = config.PROCESSED_DATA_DIR
    create_directory(output_dir)
    
    # Load data
    if input_path is None:
        # Find latest raw data file
        raw_data_dir = config.RAW_DATA_DIR
        raw_files = [f for f in os.listdir(raw_data_dir) 
                    if f.startswith('raw_data') and f.endswith('.csv')]
        
        if not raw_files:
            raise FileNotFoundError(f"No raw data files found in {raw_data_dir}")
        
        raw_files.sort(reverse=True)
        input_path = os.path.join(raw_data_dir, raw_files[0])
    
    logger.info(f"Loading data from: {input_path}")
    data = pd.read_csv(input_path)
    
    # Initialize data pipeline
    pipeline = DataPipeline(config)
    
    # Apply preprocessing steps
    logger.info("Applying preprocessing steps...")
    
    # 1. Clean data
    data_cleaned = pipeline.clean_data(data)
    logger.info(f"After cleaning: {data_cleaned.shape}")
    
    # 2. Handle missing values
    data_filled = pipeline.handle_missing_values(data_cleaned)
    logger.info(f"After handling missing values: {data_filled.shape}")
    
    # 3. Remove outliers
    data_no_outliers = pipeline.remove_outliers(data_filled)
    logger.info(f"After outlier removal: {data_no_outliers.shape}")
    
    # 4. Encode categorical variables
    data_encoded = pipeline.encode_categorical(data_no_outliers)
    logger.info(f"After encoding: {data_encoded.shape}")
    
    # 5. Scale features
    data_scaled = pipeline.scale_features(data_encoded)
    logger.info(f"After scaling: {data_scaled.shape}")
    
    # 6. Feature engineering (basic)
    data_engineered = pipeline.basic_feature_engineering(data_scaled)
    logger.info(f"After feature engineering: {data_engineered.shape}")
    
    # Get preprocessing metadata
    metadata = pipeline.get_preprocessing_metadata()
    
    # Save processed data
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_path = os.path.join(output_dir, f'processed_data_{timestamp}.csv')
    data_engineered.to_csv(output_path, index=False)
    
    # Save metadata
    metadata_path = os.path.join(output_dir, f'preprocessing_metadata_{timestamp}.yaml')
    with open(metadata_path, 'w') as f:
        yaml.dump(metadata, f, default_flow_style=False)
    
    logger.info(f"Processed data saved to: {output_path}")
    logger.info(f"Preprocessing metadata saved to: {metadata_path}")
    logger.info(f"Final data shape: {data_engineered.shape}")
    
    return data_engineered, metadata


def validate_data(data: pd.DataFrame, config: Config) -> Dict[str, Any]:
    """
    Validate processed data.
    
    Args:
        data: Processed DataFrame
        config: Configuration object
        
    Returns:
        Validation results dictionary
    """
    validation_results = {
        'is_valid': True,
        'issues': [],
        'warnings': []
    }
    
    # Check for NaN values
    nan_count = data.isna().sum().sum()
    if nan_count > 0:
        validation_results['issues'].append(f"Data contains {nan_count} NaN values")
        validation_results['is_valid'] = False
    
    # Check for infinite values
    inf_count = np.isinf(data.select_dtypes(include=[np.number])).sum().sum()
    if inf_count > 0:
        validation_results['issues'].append(f"Data contains {inf_count} infinite values")
        validation_results['is_valid'] = False
    
    # Check data types
    for col in data.columns:
        if data[col].dtype == 'object':
            validation_results['warnings'].append(
                f"Column '{col}' has object dtype, consider encoding"
            )
    
    # Check feature ranges (if specified in config)
    if hasattr(config, 'FEATURE_RANGES'):
        for feature, (min_val, max_val) in config.FEATURE_RANGES.items():
            if feature in data.columns:
                actual_min = data[feature].min()
                actual_max = data[feature].max()
                
                if actual_min < min_val or actual_max > max_val:
                    validation_results['warnings'].append(
                        f"Feature '{feature}' outside expected range: "
                        f"({actual_min:.2f}, {actual_max:.2f}) vs "
                        f"({min_val:.2f}, {max_val:.2f})"
                    )
    
    # Check correlation with target
    if 'target' in data.columns:
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        correlations = data[numeric_cols].corr()['target'].abs().sort_values(ascending=False)
        
        low_corr_features = correlations[correlations < 0.1].index.tolist()
        if low_corr_features:
            validation_results['warnings'].append(
                f"{len(low_corr_features)} features have low correlation (<0.1) with target"
            )
    
    return validation_results


def explore_data(data: pd.DataFrame, output_dir: str):
    """
    Generate data exploration reports.
    
    Args:
        data: Processed DataFrame
        output_dir: Output directory for reports
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    create_directory(output_dir)
    
    # Set style
    plt.style.use('seaborn-v0_8')
    sns.set_palette("husl")
    
    # 1. Basic statistics
    stats_path = os.path.join(output_dir, 'basic_statistics.txt')
    with open(stats_path, 'w') as f:
        f.write("=" * 50 + "\n")
        f.write("BASIC STATISTICS\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"Data Shape: {data.shape}\n\n")
        
        f.write("Column Information:\n")
        for col in data.columns:
            f.write(f"  {col}: {data[col].dtype}, "
                   f"NaN: {data[col].isna().sum()}\n")
        f.write("\n")
        
        f.write("Descriptive Statistics:\n")
        f.write(data.describe().to_string())
        f.write("\n\n")
    
    # 2. Correlation matrix plot
    if len(data.select_dtypes(include=[np.number]).columns) > 1:
        plt.figure(figsize=(12, 10))
        numeric_data = data.select_dtypes(include=[np.number])
        correlation_matrix = numeric_data.corr()
        
        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
        sns.heatmap(correlation_matrix, mask=mask, annot=True, fmt='.2f',
                   cmap='coolwarm', center=0, square=True)
        plt.title('Correlation Matrix')
        plt.tight_layout()
        
        corr_path = os.path.join(output_dir, 'correlation_matrix.png')
        plt.savefig(corr_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    # 3. Distribution plots for numeric columns
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    
    for i, col in enumerate(numeric_cols[:10]):  # Limit to first 10 columns
        plt.figure(figsize=(10, 6))
        
        # Histogram with KDE
        plt.subplot(2, 1, 1)
        sns.histplot(data[col], kde=True, bins=30)
        plt.title(f'Distribution of {col}')
        plt.xlabel(col)
        plt.ylabel('Frequency')
        
        # Box plot
        plt.subplot(2, 1, 2)
        sns.boxplot(x=data[col])
        plt.title(f'Box Plot of {col}')
        plt.xlabel(col)
        
        plt.tight_layout()
        
        dist_path = os.path.join(output_dir, f'distribution_{col}.png')
        plt.savefig(dist_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    # 4. Target variable analysis (if exists)
    if 'target' in data.columns:
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        sns.histplot(data['target'], kde=True, bins=30)
        plt.title('Target Distribution')
        
        plt.subplot(1, 2, 2)
        if 'timestamp' in data.columns:
            # Time series plot
            time_data = data.copy()
            if time_data['timestamp'].dtype == 'object':
                time_data['timestamp'] = pd.to_datetime(time_data['timestamp'])
            time_data = time_data.sort_values('timestamp')
            plt.plot(time_data['timestamp'], time_data['target'])
            plt.title('Target Over Time')
            plt.xlabel('Timestamp')
            plt.ylabel('Target')
            plt.xticks(rotation=45)
        
        plt.tight_layout()
        
        target_path = os.path.join(output_dir, 'target_analysis.png')
        plt.savefig(target_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    logger.info(f"Data exploration reports saved to: {output_dir}")


def main():
    """Main function for standalone script execution."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Preprocess data for ML pipeline')
    parser.add_argument('--input', type=str, default=None,
                       help='Path to input raw data file')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to configuration file')
    parser.add_argument('--output', type=str, default=None,
                       help='Output directory for processed data')
    parser.add_argument('--explore', action='store_true',
                       help='Generate data exploration reports')
    
    args = parser.parse_args()
    
    try:
        # Preprocess data
        data, metadata = preprocess_data(
            input_path=args.input,
            config_path=args.config,
            output_dir=args.output
        )
        
        # Validate data
        config = Config(args.config) if args.config else Config()
        validation_results = validate_data(data, config)
        
        print(f"\nPreprocessing Results:")
        print(f"Input shape: Original")
        print(f"Output shape: {data.shape}")
        print(f"Validation: {'PASS' if validation_results['is_valid'] else 'FAIL'}")
        
        if validation_results['issues']:
            print("\nIssues found:")
            for issue in validation_results['issues']:
                print(f"  - {issue}")
        
        if validation_results['warnings']:
            print("\nWarnings:")
            for warning in validation_results['warnings']:
                print(f"  - {warning}")
        
        # Generate exploration reports if requested
        if args.explore:
            explore_dir = args.output if args.output else config.PROCESSED_DATA_DIR
            explore_dir = os.path.join(explore_dir, 'exploration_reports')
            explore_data(data, explore_dir)
            print(f"\nExploration reports saved to: {explore_dir}")
        
        print(f"\nFirst 5 rows of processed data:")
        print(data.head())
        
    except Exception as e:
        logger.error(f"Data preprocessing failed: {e}")
        raise


if __name__ == '__main__':
    main()
