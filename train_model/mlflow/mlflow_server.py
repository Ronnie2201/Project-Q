"""
MLflow Tracking Server with enhanced features.
"""

import os
import sys
import logging
import argparse
from datetime import datetime
import mlflow
from mlflow.server import app
from mlflow.store.db.utils import create_sqlalchemy_engine
from mlflow.tracking import MlflowClient
import sqlalchemy
from sqlalchemy import create_engine, text
import socket

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('/mlflow/logs/mlflow_server.log')
    ]
)
logger = logging.getLogger(__name__)


def check_database_connection(db_uri: str) -> bool:
    """
    Check database connection.
    
    Args:
        db_uri: Database URI
        
    Returns:
        True if connection successful, False otherwise
    """
    try:
        engine = create_engine(db_uri)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info("Database connection successful")
        return True
    except Exception as e:
        logger.error(f"Database connection failed: {e}")
        return False


def initialize_database(db_uri: str):
    """
    Initialize MLflow database schema.
    
    Args:
        db_uri: Database URI
    """
    try:
        # Create database if it doesn't exist
        from urllib.parse import urlparse
        parsed = urlparse(db_uri)
        
        if parsed.scheme.startswith('postgresql'):
            # For PostgreSQL, connect to default database first
            db_name = parsed.path[1:] if parsed.path else 'mlflow'
            base_uri = db_uri.replace(f'/{db_name}', '/postgres')
            
            engine = create_engine(base_uri)
            with engine.connect() as conn:
                conn.execute(text(f"CREATE DATABASE IF NOT EXISTS {db_name}"))
                conn.execute(text("COMMIT"))
            
            logger.info(f"PostgreSQL database '{db_name}' created/verified")
        
        # Initialize MLflow database schema
        mlflow.db.utils._verify_schema(db_uri)
        logger.info("MLflow database schema initialized")
        
    except Exception as e:
        logger.warning(f"Database initialization may have failed: {e}")


def create_default_experiments(client: MlflowClient):
    """
    Create default experiments if they don't exist.
    
    Args:
        client: MLflow client
    """
    default_experiments = {
        'Default': 'Default experiment',
        'Production': 'Production models',
        'Staging': 'Staging models',
        'Development': 'Development and testing',
        'Hyperparameter-Tuning': 'Hyperparameter tuning experiments',
        'A-B-Testing': 'A/B testing experiments'
    }
    
    for exp_name, exp_desc in default_experiments.items():
        try:
            exp = client.get_experiment_by_name(exp_name)
            if exp is None:
                exp_id = client.create_experiment(exp_name, tags={"description": exp_desc})
                logger.info(f"Created experiment: {exp_name} (ID: {exp_id})")
            else:
                logger.info(f"Experiment already exists: {exp_name} (ID: {exp.experiment_id})")
        except Exception as e:
            logger.error(f"Failed to create experiment {exp_name}: {e}")


def setup_artifacts_store(artifacts_location: str):
    """
    Setup artifacts store directory.
    
    Args:
        artifacts_location: Path to artifacts store
    """
    try:
        os.makedirs(artifacts_location, exist_ok=True)
        logger.info(f"Artifacts store ready: {artifacts_location}")
        
        # Create subdirectories
        subdirs = ['models', 'plots', 'metrics', 'data', 'configs']
        for subdir in subdirs:
            os.makedirs(os.path.join(artifacts_location, subdir), exist_ok=True)
            
    except Exception as e:
        logger.error(f"Failed to setup artifacts store: {e}")


def get_available_port(start_port: int = 5000, max_attempts: int = 10) -> int:
    """
    Get an available port starting from start_port.
    
    Args:
        start_port: Starting port number
        max_attempts: Maximum number of attempts
        
    Returns:
        Available port number
    """
    for port in range(start_port, start_port + max_attempts):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(('', port))
                return port
        except OSError:
            continue
    raise RuntimeError(f"No available ports found in range {start_port}-{start_port + max_attempts - 1}")


def start_mlflow_server(host: str = '0.0.0.0', port: int = 5000,
                       backend_store_uri: str = None,
                       artifacts_destination: str = None,
                       workers: int = 1,
                       enable_mlflow_ui: bool = True):
    """
    Start MLflow tracking server.
    
    Args:
        host: Server host
        port: Server port
        backend_store_uri: Database URI for backend store
        artifacts_destination: Artifacts storage location
        workers: Number of workers (for gunicorn)
        enable_mlflow_ui: Whether to enable MLflow UI
    """
    # Build command arguments
    cmd_args = [
        'mlflow', 'server',
        '--host', host,
        '--port', str(port),
        '--workers', str(workers)
    ]
    
    if backend_store_uri:
        cmd_args.extend(['--backend-store-uri', backend_store_uri])
    
    if artifacts_destination:
        cmd_args.extend(['--default-artifact-root', artifacts_destination])
    
    if not enable_mlflow_ui:
        cmd_args.append('--no-serve-ui')
    
    logger.info(f"Starting MLflow server with command: {' '.join(cmd_args)}")
    
    # Set environment variables for MLflow
    os.environ['MLFLOW_TRACKING_URI'] = f'http://{host}:{port}'
    
    # Execute command
    os.execvp('mlflow', cmd_args)


def main():
    """Main function to start MLflow server with enhanced features."""
    parser = argparse.ArgumentParser(description='MLflow Tracking Server')
    
    parser.add_argument('--host', type=str, default='0.0.0.0',
                       help='Host to bind to (default: 0.0.0.0)')
    parser.add_argument('--port', type=int, default=None,
                       help='Port to bind to (default: find available port)')
    parser.add_argument('--backend-store-uri', type=str,
                       default='sqlite:///mlflow.db',
                       help='Database URI for backend store (default: sqlite:///mlflow.db)')
    parser.add_argument('--artifact-destination', type=str,
                       default='file:///mlflow/artifacts',
                       help='Artifacts storage location (default: file:///mlflow/artifacts)')
    parser.add_argument('--workers', type=int, default=1,
                       help='Number of workers (default: 1)')
    parser.add_argument('--no-ui', action='store_true',
                       help='Disable MLflow UI')
    parser.add_argument('--initialize-db', action='store_true',
                       help='Initialize database schema')
    parser.add_argument('--create-default-exps', action='store_true',
                       help='Create default experiments')
    
    args = parser.parse_args()
    
    # Determine port
    if args.port is None:
        args.port = get_available_port()
        logger.info(f"Using available port: {args.port}")
    
    # Check database connection
    if not check_database_connection(args.backend_store_uri):
        logger.warning("Database connection check failed. Server may not start properly.")
    
    # Initialize database if requested
    if args.initialize_db:
        initialize_database(args.backend_store_uri)
    
    # Setup artifacts store
    if args.artifact_destination.startswith('file://'):
        artifacts_path = args.artifact_destination[7:]  # Remove 'file://' prefix
        setup_artifacts_store(artifacts_path)
    
    # Create default experiments if requested
    if args.create_default_exps:
        try:
            client = MlflowClient(f'http://{args.host}:{args.port}')
            create_default_experiments(client)
        except Exception as e:
            logger.warning(f"Could not create default experiments: {e}")
    
    # Log startup information
    logger.info("=" * 60)
    logger.info("MLflow Tracking Server Configuration:")
    logger.info(f"  Host: {args.host}")
    logger.info(f"  Port: {args.port}")
    logger.info(f"  Backend Store: {args.backend_store_uri}")
    logger.info(f"  Artifacts Destination: {args.artifact_destination}")
    logger.info(f"  Workers: {args.workers}")
    logger.info(f"  UI Enabled: {not args.no_ui}")
    logger.info("=" * 60)
    
    # Start MLflow server
    try:
        start_mlflow_server(
            host=args.host,
            port=args.port,
            backend_store_uri=args.backend_store_uri,
            artifacts_destination=args.artifact_destination,
            workers=args.workers,
            enable_mlflow_ui=not args.no_ui
        )
    except KeyboardInterrupt:
        logger.info("MLflow server stopped by user")
    except Exception as e:
        logger.error(f"Failed to start MLflow server: {e}")
        sys.exit(1)


def health_check():
    """Health check endpoint for Docker."""
    try:
        # Try to connect to the MLflow server
        import requests
        
        # Get the tracking URI from environment or use default
        tracking_uri = os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000')
        
        response = requests.get(f'{tracking_uri}/health', timeout=5)
        
        if response.status_code == 200:
            logger.info("MLflow server is healthy")
            return True
        else:
            logger.error(f"MLflow server health check failed: {response.status_code}")
            return False
            
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return False


if __name__ == '__main__':
    main()
