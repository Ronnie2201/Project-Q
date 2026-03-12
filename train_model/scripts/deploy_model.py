"""
Script for deploying trained models.
"""

import os
import json
import yaml
import pickle
from typing import Optional, Dict, Any, List
import logging
from datetime import datetime
import shutil

from config import Config
from model_serving import ModelServer
from utils import setup_logging, create_directory, load_model

logger = logging.getLogger(__name__)


def deploy_model(model_path: str,
                 config_path: Optional[str] = None,
                 deployment_type: str = 'api',
                 output_dir: Optional[str] = None,
                 **kwargs) -> Dict[str, Any]:
    """
    Deploy a trained model.
    
    Args:
        model_path: Path to trained model file
        config_path: Path to configuration file
        deployment_type: Type of deployment ('api', 'batch', 'streaming', 'embedded')
        output_dir: Output directory for deployment artifacts
        **kwargs: Additional parameters
        
    Returns:
        Dictionary containing deployment results
    """
    setup_logging()
    logger.info(f"Starting model deployment for: {model_path}")
    
    # Load configuration
    if config_path:
        config = Config(config_path)
    else:
        config = Config()
    
    # Set output directory
    if output_dir is None:
        # Create deployment directory next to model
        model_dir = os.path.dirname(model_path)
        output_dir = os.path.join(model_dir, 'deployment')
    create_directory(output_dir)
    
    # Load model
    logger.info(f"Loading model from: {model_path}")
    model = load_model(model_path)
    
    # Initialize model server
    server = ModelServer(config)
    
    deployment_results = {}
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    if deployment_type == 'api':
        # Deploy as REST API
        logger.info("Deploying as REST API...")
        
        api_results = server.deploy_as_api(
            model=model,
            model_path=model_path,
            output_dir=output_dir,
            port=kwargs.get('port', 5000),
            host=kwargs.get('host', '0.0.0.0')
        )
        
        deployment_results.update(api_results)
        
        # Create API documentation
        api_docs = _create_api_documentation(model, output_dir)
        deployment_results['api_documentation'] = api_docs
        
    elif deployment_type == 'batch':
        # Deploy for batch processing
        logger.info("Deploying for batch processing...")
        
        batch_results = server.deploy_for_batch(
            model=model,
            model_path=model_path,
            output_dir=output_dir,
            batch_size=kwargs.get('batch_size', 1000)
        )
        
        deployment_results.update(batch_results)
        
    elif deployment_type == 'streaming':
        # Deploy for streaming
        logger.info("Deploying for streaming...")
        
        stream_results = server.deploy_for_streaming(
            model=model,
            model_path=model_path,
            output_dir=output_dir,
            kafka_config=kwargs.get('kafka_config', {})
        )
        
        deployment_results.update(stream_results)
        
    elif deployment_type == 'embedded':
        # Deploy for embedded systems
        logger.info("Deploying for embedded systems...")
        
        embedded_results = server.deploy_for_embedded(
            model=model,
            model_path=model_path,
            output_dir=output_dir,
            target_device=kwargs.get('target_device', 'cpu')
        )
        
        deployment_results.update(embedded_results)
        
    else:
        raise ValueError(f"Unknown deployment type: {deployment_type}")
    
    # Save deployment configuration
    deployment_config = {
        'deployment_type': deployment_type,
        'model_path': model_path,
        'deployment_time': timestamp,
        'deployment_parameters': kwargs,
        'results': deployment_results
    }
    
    config_path = os.path.join(output_dir, 'deployment_config.yaml')
    with open(config_path, 'w') as f:
        yaml.dump(deployment_config, f, default_flow_style=False)
    
    # Create deployment summary
    summary = _create_deployment_summary(deployment_type, deployment_results, output_dir)
    deployment_results['summary'] = summary
    
    logger.info(f"Model deployment completed. Artifacts saved to: {output_dir}")
    
    return deployment_results


def _create_api_documentation(model: Any, output_dir: str) -> Dict[str, Any]:
    """
    Create API documentation for the deployed model.
    
    Args:
        model: Trained model
        output_dir: Output directory
        
    Returns:
        API documentation dictionary
    """
    api_docs = {
        'endpoints': {
            '/predict': {
                'method': 'POST',
                'description': 'Make predictions using the model',
                'request_body': {
                    'type': 'application/json',
                    'schema': {
                        'type': 'object',
                        'properties': {
                            'features': {
                                'type': 'array',
                                'items': {'type': 'number'},
                                'description': 'Feature values for prediction'
                            }
                        },
                        'required': ['features']
                    }
                },
                'response': {
                    'type': 'application/json',
                    'schema': {
                        'type': 'object',
                        'properties': {
                            'prediction': {
                                'type': 'number',
                                'description': 'Model prediction'
                            },
                            'status': {
                                'type': 'string',
                                'description': 'Request status'
                            },
                            'timestamp': {
                                'type': 'string',
                                'description': 'Prediction timestamp'
                            }
                        }
                    }
                }
            },
            '/health': {
                'method': 'GET',
                'description': 'Check API health status',
                'response': {
                    'type': 'application/json',
                    'schema': {
                        'type': 'object',
                        'properties': {
                            'status': {'type': 'string'},
                            'timestamp': {'type': 'string'},
                            'model_loaded': {'type': 'boolean'}
                        }
                    }
                }
            },
            '/model_info': {
                'method': 'GET',
                'description': 'Get model information',
                'response': {
                    'type': 'application/json',
                    'schema': {
                        'type': 'object',
                        'properties': {
                            'model_type': {'type': 'string'},
                            'input_shape': {'type': 'array'},
                            'output_shape': {'type': 'array'},
                            'training_date': {'type': 'string'}
                        }
                    }
                }
            }
        },
        'examples': {
            'predict_request': {
                'features': [0.1, 0.2, 0.3, 0.4, 0.5]
            },
            'predict_response': {
                'prediction': 0.75,
                'status': 'success',
                'timestamp': '2024-01-15T10:30:00Z'
            }
        }
    }
    
    # Save API documentation
    docs_path = os.path.join(output_dir, 'api_documentation.json')
    with open(docs_path, 'w') as f:
        json.dump(api_docs, f, indent=2)
    
    # Create OpenAPI/Swagger specification
    openapi_spec = _create_openapi_spec(api_docs, model)
    openapi_path = os.path.join(output_dir, 'openapi_spec.yaml')
    with open(openapi_path, 'w') as f:
        yaml.dump(openapi_spec, f, default_flow_style=False)
    
    api_docs['openapi_spec'] = openapi_path
    
    return api_docs


def _create_openapi_spec(api_docs: Dict[str, Any], model: Any) -> Dict[str, Any]:
    """
    Create OpenAPI specification for the API.
    
    Args:
        api_docs: API documentation dictionary
        model: Trained model
        
    Returns:
        OpenAPI specification dictionary
    """
    openapi_spec = {
        'openapi': '3.0.0',
        'info': {
            'title': 'ML Model Prediction API',
            'description': 'API for making predictions using trained ML model',
            'version': '1.0.0'
        },
        'servers': [
            {
                'url': 'http://localhost:5000',
                'description': 'Local development server'
            },
            {
                'url': 'https://api.example.com',
                'description': 'Production server'
            }
        ],
        'paths': {},
        'components': {
            'schemas': {
                'PredictionRequest': {
                    'type': 'object',
                    'properties': {
                        'features': {
                            'type': 'array',
                            'items': {'type': 'number'},
                            'description': 'Feature values for prediction'
                        }
                    },
                    'required': ['features']
                },
                'PredictionResponse': {
                    'type': 'object',
                    'properties': {
                        'prediction': {'type': 'number'},
                        'status': {'type': 'string'},
                        'timestamp': {'type': 'string'}
                    }
                },
                'ErrorResponse': {
                    'type': 'object',
                    'properties': {
                        'error': {'type': 'string'},
                        'status_code': {'type': 'integer'}
                    }
                }
            }
        }
    }
    
    # Add paths from API docs
    for endpoint, endpoint_info in api_docs['endpoints'].items():
        path_spec = {
            endpoint_info['method'].lower(): {
                'summary': endpoint_info['description'],
                'responses': {
                    '200': {
                        'description': 'Successful operation',
                        'content': {
                            'application/json': {
                                'schema': {
                                    '$ref': f'#/components/schemas/{endpoint.replace("/", "").title()}Response'
                                }
                            }
                        }
                    },
                    '400': {
                        'description': 'Bad request',
                        'content': {
                            'application/json': {
                                'schema': {
                                    '$ref': '#/components/schemas/ErrorResponse'
                                }
                            }
                        }
                    },
                    '500': {
                        'description': 'Internal server error',
                        'content': {
                            'application/json': {
                                'schema': {
                                    '$ref': '#/components/schemas/ErrorResponse'
                                }
                            }
                        }
                    }
                }
            }
        }
        
        # Add request body for POST endpoints
        if endpoint_info['method'] == 'POST':
            path_spec['post']['requestBody'] = {
                'required': True,
                'content': {
                    'application/json': {
                        'schema': {
                            '$ref': '#/components/schemas/PredictionRequest'
                        }
                    }
                }
            }
        
        openapi_spec['paths'][endpoint] = path_spec
    
    return openapi_spec


def _create_deployment_summary(deployment_type: str,
                              deployment_results: Dict[str, Any],
                              output_dir: str) -> str:
    """
    Create deployment summary.
    
    Args:
        deployment_type: Type of deployment
        deployment_results: Deployment results
        output_dir: Output directory
        
    Returns:
        Deployment summary string
    """
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    summary_lines = [
        "=" * 60,
        "MODEL DEPLOYMENT SUMMARY",
        "=" * 60,
        f"Deployment Type: {deployment_type}",
        f"Deployment Time: {timestamp}",
        "-" * 60
    ]
    
    if deployment_type == 'api':
        if 'api_files' in deployment_results:
            summary_lines.append("API Files Created:")
            for file_type, file_path in deployment_results['api_files'].items():
                summary_lines.append(f"  - {file_type}: {file_path}")
        
        if 'api_command' in deployment_results:
            summary_lines.append("\nAPI Start Command:")
            summary_lines.append(f"  {deployment_results['api_command']}")
    
    elif deployment_type == 'batch':
        if 'batch_script' in deployment_results:
            summary_lines.append(f"Batch Script: {deployment_results['batch_script']}")
        
        if 'requirements' in deployment_results:
            summary_lines.append(f"Requirements: {deployment_results['requirements']}")
    
    summary_lines.extend([
        "-" * 60,
        "Next Steps:",
        "1. Review the generated deployment artifacts",
        "2. Test the deployment in a staging environment",
        "3. Deploy to production following your organization's procedures",
        "=" * 60
    ])
    
    summary = "\n".join(summary_lines)
    
    # Save summary to file
    summary_path = os.path.join(output_dir, 'deployment_summary.txt')
    with open(summary_path, 'w') as f:
        f.write(summary)
    
    return summary


def create_docker_image(model_path: str,
                        output_dir: Optional[str] = None,
                        image_name: str = 'ml-model-api',
                        **kwargs) -> Dict[str, Any]:
    """
    Create Docker image for model deployment.
    
    Args:
        model_path: Path to trained model file
        output_dir: Output directory for Docker files
        image_name: Name for the Docker image
        **kwargs: Additional parameters
        
    Returns:
        Dictionary containing Docker build results
    """
    logger.info(f"Creating Docker image for model: {model_path}")
    
    if output_dir is None:
        model_dir = os.path.dirname(model_path)
        output_dir = os.path.join(model_dir, 'docker')
    create_directory(output_dir)
    
    # Create Dockerfile
    dockerfile_content = f"""FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy model and application files
COPY model.pkl .
COPY app.py .
COPY config.yaml .

# Create non-root user
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# Expose port
EXPOSE 5000

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \\
    CMD curl -f http://localhost:5000/health || exit 1

# Run the application
CMD ["python", "app.py"]
"""
    
    dockerfile_path = os.path.join(output_dir, 'Dockerfile')
    with open(dockerfile_path, 'w') as f:
        f.write(dockerfile_content)
    
    # Create requirements.txt
    requirements_content = """flask>=2.0.0
gunicorn>=20.0.0
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
joblib>=1.0.0
"""
    
    requirements_path = os.path.join(output_dir, 'requirements.txt')
    with open(requirements_path, 'w') as f:
        f.write(requirements_content)
    
    # Copy model file
    model_dest = os.path.join(output_dir, 'model.pkl')
    shutil.copy2(model_path, model_dest)
    
    # Create minimal app.py for Docker
    app_content = """from flask import Flask, request, jsonify
import pickle
import numpy as np
from datetime import datetime
import traceback

app = Flask(__name__)

# Load model
try:
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    model_loaded = True
except Exception as e:
    print(f"Failed to load model: {e}")
    model_loaded = False
    model = None

@app.route('/predict', methods=['POST'])
def predict():
    if not model_loaded:
        return jsonify({'error': 'Model not loaded', 'status_code': 500}), 500
    
    try:
        data = request.get_json()
        features = np.array(data['features']).reshape(1, -1)
        
        prediction = model.predict(features)
        
        response = {
            'prediction': float(prediction[0]),
            'status': 'success',
            'timestamp': datetime.utcnow().isoformat() + 'Z'
        }
        return jsonify(response)
    
    except Exception as e:
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc(),
            'status_code': 400
        }), 400

@app.route('/health', methods=['GET'])
def health():
    status = {
        'status': 'healthy' if model_loaded else 'unhealthy',
        'timestamp': datetime.utcnow().isoformat() + 'Z',
        'model_loaded': model_loaded
    }
    return jsonify(status)

@app.route('/model_info', methods=['GET'])
def model_info():
    if not model_loaded:
        return jsonify({'error': 'Model not loaded'}), 500
    
    info = {
        'model_type': type(model).__name__,
        'input_shape': getattr(model, 'n_features_in_', 'unknown'),
        'output_shape': 1,
        'loaded_at': datetime.utcnow().isoformat() + 'Z'
    }
    return jsonify(info)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
"""
    
    app_path = os.path.join(output_dir, 'app.py')
    with open(app_path, 'w') as f:
        f.write(app_content)
    
    # Create docker-compose.yml
    compose_content = f"""version: '3.8'

services:
  ml-api:
    build: .
    ports:
      - "5000:5000"
    environment:
      - FLASK_ENV=production
      - PYTHONUNBUFFERED=1
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:5000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 40s
    volumes:
      - ./logs:/app/logs
"""
    
    compose_path = os.path.join(output_dir, 'docker-compose.yml')
    with open(compose_path, 'w') as f:
        f.write(compose_content)
    
    # Create build script
    build_script = f"""#!/bin/bash

# Build Docker image
docker build -t {image_name}:latest .

# Tag for registry (optional)
# docker tag {image_name}:latest your-registry/{image_name}:latest

# Push to registry (optional)
# docker push your-registry/{image_name}:latest

echo "Docker image built successfully: {image_name}:latest"
echo "To run: docker run -p 5000:5000 {image_name}:latest"
echo "Or using docker-compose: docker-compose up"
"""
    
    build_script_path = os.path.join(output_dir, 'build.sh')
    with open(build_script_path, 'w') as f:
        f.write(build_script)
    
    # Make script executable
    os.chmod(build_script_path, 0o755)
    
    results = {
        'dockerfile': dockerfile_path,
        'requirements': requirements_path,
        'app': app_path,
        'docker_compose': compose_path,
        'build_script': build_script_path,
        'model_copied': model_dest,
        'image_name': image_name,
        'build_command': f'docker build -t {image_name}:latest {output_dir}',
        'run_command': f'docker run -p 5000:5000 {image_name}:latest'
    }
    
    logger.info(f"Docker files created in: {output_dir}")
    
    return results


def main():
    """Main function for standalone script execution."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Deploy trained ML models')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model file')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to configuration file')
    parser.add_argument('--type', type=str, default='api',
                       choices=['api', 'batch', 'streaming', 'embedded'],
                       help='Type of deployment')
    parser.add_argument('--output', type=str, default=None,
                       help='Output directory for deployment artifacts')
    parser.add_argument('--docker', action='store_true',
                       help='Create Docker image for deployment')
    parser.add_argument('--image-name', type=str, default='ml-model-api',
                       help='Docker image name (if --docker flag is used)')
    parser.add_argument('--port', type=int, default=5000,
                       help='Port for API deployment')
    
    args = parser.parse_args()
    
    try:
        if args.docker:
            # Create Docker image
            results = create_docker_image(
                model_path=args.model,
                output_dir=args.output,
                image_name=args.image_name
            )
            
            print("\nDocker Build Results:")
            print(f"Docker files created in: {os.path.dirname(results['dockerfile'])}")
            print(f"\nBuild command:")
            print(f"  {results['build_command']}")
            print(f"\nRun command:")
            print(f"  {results['run_command']}")
            
        else:
            # Deploy model
            results = deploy_model(
                model_path=args.model,
                config_path=args.config,
                deployment_type=args.type,
                output_dir=args.output,
                port=args.port
            )
            
            print("\nDeployment Results:")
            print(f"Deployment type: {args.type}")
            print(f"Artifacts saved to: {args.output or 'model directory'}")
            
            if 'summary' in results:
                print("\n" + results['summary'])
        
    except Exception as e:
        logger.error(f"Model deployment failed: {e}")
        raise


if __name__ == '__main__':
    main()
