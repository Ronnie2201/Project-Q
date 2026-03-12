"""
Script for downloading data from various sources.
"""

import os
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, List, Tuple
import requests
import zipfile
import tarfile
import gzip
import shutil
import yaml
from datetime import datetime, timedelta
import logging

from config import Config
from utils import setup_logging, create_directory

logger = logging.getLogger(__name__)


def download_data(source: str = 'local', 
                  config_path: Optional[str] = None,
                  **kwargs) -> pd.DataFrame:
    """
    Download data from specified source.
    
    Args:
        source: Data source ('local', 'api', 'database', 's3', 'simulate')
        config_path: Path to configuration file
        **kwargs: Additional parameters
        
    Returns:
        Downloaded data as DataFrame
    """
    setup_logging()
    logger.info(f"Starting data download from source: {source}")
    
    # Load configuration
    if config_path:
        config = Config(config_path)
    else:
        config = Config()
    
    # Create data directory
    raw_data_dir = config.RAW_DATA_DIR
    create_directory(raw_data_dir)
    
    # Download based on source
    if source == 'local':
        data = _download_from_local(config, **kwargs)
    elif source == 'api':
        data = _download_from_api(config, **kwargs)
    elif source == 'database':
        data = _download_from_database(config, **kwargs)
    elif source == 's3':
        data = _download_from_s3(config, **kwargs)
    elif source == 'simulate':
        data = _simulate_data(config, **kwargs)
    else:
        raise ValueError(f"Unknown data source: {source}")
    
    # Save raw data
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_path = os.path.join(raw_data_dir, f'raw_data_{timestamp}.csv')
    data.to_csv(output_path, index=False)
    
    logger.info(f"Data downloaded successfully. Shape: {data.shape}")
    logger.info(f"Raw data saved to: {output_path}")
    
    return data


def _download_from_local(config: Config, **kwargs) -> pd.DataFrame:
    """
    Download data from local file.
    
    Args:
        config: Configuration object
        **kwargs: Additional parameters
        
    Returns:
        Data as DataFrame
    """
    file_path = kwargs.get('file_path', config.DATA_SOURCES['local']['file_path'])
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    # Determine file type and read accordingly
    if file_path.endswith('.csv'):
        data = pd.read_csv(file_path)
    elif file_path.endswith('.parquet'):
        data = pd.read_parquet(file_path)
    elif file_path.endswith('.json'):
        data = pd.read_json(file_path)
    elif file_path.endswith('.xlsx') or file_path.endswith('.xls'):
        data = pd.read_excel(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_path}")
    
    logger.info(f"Loaded data from local file: {file_path}")
    
    return data


def _download_from_api(config: Config, **kwargs) -> pd.DataFrame:
    """
    Download data from API.
    
    Args:
        config: Configuration object
        **kwargs: Additional parameters
        
    Returns:
        Data as DataFrame
    """
    api_config = config.DATA_SOURCES['api']
    
    url = kwargs.get('url', api_config['url'])
    params = kwargs.get('params', api_config.get('params', {}))
    headers = kwargs.get('headers', api_config.get('headers', {}))
    
    logger.info(f"Downloading data from API: {url}")
    
    try:
        response = requests.get(url, params=params, headers=headers)
        response.raise_for_status()
        
        # Parse response based on content type
        content_type = response.headers.get('content-type', '')
        
        if 'application/json' in content_type:
            data_json = response.json()
            
            # Handle different JSON structures
            if isinstance(data_json, dict):
                if 'data' in data_json:
                    data = pd.DataFrame(data_json['data'])
                elif 'results' in data_json:
                    data = pd.DataFrame(data_json['results'])
                else:
                    # Try to convert dict to DataFrame
                    data = pd.DataFrame([data_json])
            elif isinstance(data_json, list):
                data = pd.DataFrame(data_json)
            else:
                raise ValueError(f"Unexpected JSON structure: {type(data_json)}")
                
        elif 'text/csv' in content_type or 'application/csv' in content_type:
            data = pd.read_csv(pd.io.common.StringIO(response.text))
        else:
            # Try to parse as CSV by default
            data = pd.read_csv(pd.io.common.StringIO(response.text))
            
    except requests.exceptions.RequestException as e:
        logger.error(f"API request failed: {e}")
        raise
    except ValueError as e:
        logger.error(f"Failed to parse API response: {e}")
        raise
    
    logger.info(f"Successfully downloaded {len(data)} records from API")
    
    return data


def _download_from_database(config: Config, **kwargs) -> pd.DataFrame:
    """
    Download data from database.
    
    Args:
        config: Configuration object
        **kwargs: Additional parameters
        
    Returns:
        Data as DataFrame
    """
    db_config = config.DATA_SOURCES['database']
    
    # Database connection parameters
    db_type = kwargs.get('db_type', db_config.get('type', 'postgresql'))
    host = kwargs.get('host', db_config.get('host', 'localhost'))
    port = kwargs.get('port', db_config.get('port', 5432))
    database = kwargs.get('database', db_config.get('database', ''))
    user = kwargs.get('user', db_config.get('user', ''))
    password = kwargs.get('password', db_config.get('password', ''))
    query = kwargs.get('query', db_config.get('query', ''))
    table = kwargs.get('table', db_config.get('table', ''))
    
    logger.info(f"Connecting to {db_type} database: {database}")
    
    try:
        if db_type == 'postgresql':
            import psycopg2
            from psycopg2 import sql
            
            conn = psycopg2.connect(
                host=host,
                port=port,
                database=database,
                user=user,
                password=password
            )
            
            # Build query
            if query:
                sql_query = query
            elif table:
                sql_query = f"SELECT * FROM {table} LIMIT 10000"  # Limit for safety
            else:
                raise ValueError("Either query or table must be specified")
            
            data = pd.read_sql_query(sql_query, conn)
            conn.close()
            
        elif db_type == 'mysql':
            import pymysql
            
            conn = pymysql.connect(
                host=host,
                port=port,
                database=database,
                user=user,
                password=password
            )
            
            if query:
                sql_query = query
            elif table:
                sql_query = f"SELECT * FROM {table} LIMIT 10000"
            else:
                raise ValueError("Either query or table must be specified")
            
            data = pd.read_sql_query(sql_query, conn)
            conn.close()
            
        elif db_type == 'sqlite':
            import sqlite3
            
            conn = sqlite3.connect(database)
            
            if query:
                sql_query = query
            elif table:
                sql_query = f"SELECT * FROM {table}"
            else:
                raise ValueError("Either query or table must be specified")
            
            data = pd.read_sql_query(sql_query, conn)
            conn.close()
            
        else:
            raise ValueError(f"Unsupported database type: {db_type}")
            
    except ImportError as e:
        logger.error(f"Database driver not installed: {e}")
        raise
    except Exception as e:
        logger.error(f"Database connection failed: {e}")
        raise
    
    logger.info(f"Successfully downloaded {len(data)} records from database")
    
    return data


def _download_from_s3(config: Config, **kwargs) -> pd.DataFrame:
    """
    Download data from AWS S3.
    
    Args:
        config: Configuration object
        **kwargs: Additional parameters
        
    Returns:
        Data as DataFrame
    """
    s3_config = config.DATA_SOURCES['s3']
    
    bucket = kwargs.get('bucket', s3_config.get('bucket', ''))
    key = kwargs.get('key', s3_config.get('key', ''))
    aws_access_key = kwargs.get('aws_access_key', s3_config.get('aws_access_key'))
    aws_secret_key = kwargs.get('aws_secret_key', s3_config.get('aws_secret_key'))
    region = kwargs.get('region', s3_config.get('region', 'us-east-1'))
    
    logger.info(f"Downloading data from S3: s3://{bucket}/{key}")
    
    try:
        import boto3
        
        # Create S3 client
        if aws_access_key and aws_secret_key:
            s3_client = boto3.client(
                's3',
                aws_access_key_id=aws_access_key,
                aws_secret_access_key=aws_secret_key,
                region_name=region
            )
        else:
            # Use default credentials
            s3_client = boto3.client('s3', region_name=region)
        
        # Download file
        temp_file = '/tmp/s3_download.tmp'
        s3_client.download_file(bucket, key, temp_file)
        
        # Read file based on extension
        if key.endswith('.csv'):
            data = pd.read_csv(temp_file)
        elif key.endswith('.parquet'):
            data = pd.read_parquet(temp_file)
        elif key.endswith('.json'):
            data = pd.read_json(temp_file)
        else:
            # Try to read as CSV
            data = pd.read_csv(temp_file)
        
        # Clean up temp file
        os.remove(temp_file)
        
    except ImportError:
        logger.error("boto3 not installed. Install with: pip install boto3")
        raise
    except Exception as e:
        logger.error(f"S3 download failed: {e}")
        raise
    
    logger.info(f"Successfully downloaded {len(data)} records from S3")
    
    return data


def _simulate_data(config: Config, **kwargs) -> pd.DataFrame:
    """
    Simulate synthetic data for testing.
    
    Args:
        config: Configuration object
        **kwargs: Additional parameters
        
    Returns:
        Simulated data as DataFrame
    """
    n_samples = kwargs.get('n_samples', 1000)
    n_features = kwargs.get('n_features', 10)
    start_date = kwargs.get('start_date', '2023-01-01')
    freq = kwargs.get('freq', 'D')
    
    logger.info(f"Simulating {n_samples} samples with {n_features} features")
    
    # Generate timestamps
    dates = pd.date_range(start=start_date, periods=n_samples, freq=freq)
    
    # Generate features
    np.random.seed(config.RANDOM_SEED)
    data_dict = {'timestamp': dates}
    
    for i in range(n_features):
        if i == 0:
            # First feature: trend + seasonality + noise
            trend = np.linspace(0, 10, n_samples)
            seasonality = 5 * np.sin(2 * np.pi * np.arange(n_samples) / 30)
            noise = np.random.normal(0, 1, n_samples)
            data_dict[f'feature_{i+1}'] = trend + seasonality + noise
        elif i == 1:
            # Second feature: correlated with first feature
            data_dict[f'feature_{i+1}'] = 0.7 * data_dict['feature_1'] + \
                                         np.random.normal(0, 2, n_samples)
        else:
            # Other features: random
            data_dict[f'feature_{i+1}'] = np.random.normal(0, 5, n_samples)
    
    # Generate target variable
    # Target depends on first few features with some noise
    target = (0.5 * data_dict['feature_1'] + 
              0.3 * data_dict['feature_2'] + 
              0.2 * data_dict['feature_3'] +
              np.random.normal(0, 1, n_samples))
    
    data_dict['target'] = target
    
    data = pd.DataFrame(data_dict)
    
    logger.info("Data simulation completed")
    
    return data


def main():
    """Main function for standalone script execution."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Download data for ML pipeline')
    parser.add_argument('--source', type=str, default='local',
                       choices=['local', 'api', 'database', 's3', 'simulate'],
                       help='Data source')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to configuration file')
    parser.add_argument('--output', type=str, default=None,
                       help='Output file path (optional)')
    parser.add_argument('--n_samples', type=int, default=1000,
                       help='Number of samples for simulated data')
    
    args = parser.parse_args()
    
    try:
        # Download data
        data = download_data(
            source=args.source,
            config_path=args.config,
            n_samples=args.n_samples
        )
        
        # Save to specified output if provided
        if args.output:
            data.to_csv(args.output, index=False)
            logger.info(f"Data saved to: {args.output}")
        
        # Print summary
        print(f"\nData Summary:")
        print(f"Shape: {data.shape}")
        print(f"Columns: {list(data.columns)}")
        print(f"\nFirst 5 rows:")
        print(data.head())
        
    except Exception as e:
        logger.error(f"Data download failed: {e}")
        raise


if __name__ == '__main__':
    main()
