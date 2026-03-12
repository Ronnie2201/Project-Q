"""
Main Application Module
Entry point for the automated trading application
"""
import logging
import argparse
import sys
from pathlib import Path
from typing import Optional

from config import Config
from data_pipeline import DataPipeline
from feature_engineering import FeatureEngineer
from model_training import ModelTrainer
from hyperparameter_tuning import HyperparameterTuner
from model_evaluation import ModelEvaluator
from model_serving import ModelServer, ModelClient
from utils import setup_logging, save_artifacts, load_artifacts

logger = setup_logging(__name__)


class AutomatedTradingApp:
    """Main application class for automated trading"""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the application
        
        Args:
            config_path: Path to configuration file
        """
        self.config = Config(config_path) if config_path else Config()
        self.data_pipeline = None
        self.feature_engineer = None
        self.model_trainer = None
        self.hyperparameter_tuner = None
        self.model_evaluator = None
        self.model_server = None
        
        # Ensure directories exist
        self._setup_directories()
        
    def _setup_directories(self):
        """Create necessary directories"""
        directories = [
            self.config.DATA_PATH / "raw",
            self.config.DATA_PATH / "processed",
            self.config.DATA_PATH / "features",
            self.config.DATA_PATH / "models",
            self.config.ARTIFACTS_PATH,
            self.config.LOGS_PATH,
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
        
        logger.info("Directories setup complete")
    
    def run_data_pipeline(self, symbols: Optional[list] = None,
                         start_date: Optional[str] = None,
                         end_date: Optional[str] = None):
        """
        Run data pipeline
        
        Args:
            symbols: List of symbols to fetch
            start_date: Start date for data
            end_date: End date for data
        """
        logger.info("Starting data pipeline...")
        
        try:
            self.data_pipeline = DataPipeline(self.config)
            
            # Fetch data
            data = self.data_pipeline.fetch_data(
                symbols=symbols or self.config.SYMBOLS,
                start_date=start_date or self.config.START_DATE,
                end_date=end_date or self.config.END_DATE
            )
            
            # Process data
            processed_data = self.data_pipeline.process_data(data)
            
            # Save data
            self.data_pipeline.save_data(processed_data)
            
            logger.info("Data pipeline completed successfully")
            
            return processed_data
            
        except Exception as e:
            logger.error(f"Error in data pipeline: {str(e)}")
            raise
    
    def run_feature_engineering(self, data_path: Optional[str] = None):
        """
        Run feature engineering pipeline
        
        Args:
            data_path: Path to processed data
        """
        logger.info("Starting feature engineering...")
        
        try:
            self.feature_engineer = FeatureEngineer(self.config)
            
            if data_path:
                features, target = self.feature_engineer.load_and_process(data_path)
            else:
                features, target = self.feature_engineer.run_pipeline()
            
            # Save features and target
            save_artifacts(features, "features")
            save_artifacts(target, "target")
            
            logger.info(f"Features engineered: {features.shape}")
            logger.info("Feature engineering completed successfully")
            
            return features, target
            
        except Exception as e:
            logger.error(f"Error in feature engineering: {str(e)}")
            raise
    
    def run_model_training(self, features_path: Optional[str] = None,
                          target_path: Optional[str] = None):
        """
        Run model training pipeline
        
        Args:
            features_path: Path to features data
            target_path: Path to target data
        """
        logger.info("Starting model training...")
        
        try:
            self.model_trainer = ModelTrainer(self.config)
            
            # Run training
            self.model_trainer.run_training_pipeline(features_path, target_path)
            
            logger.info("Model training completed successfully")
            
        except Exception as e:
            logger.error(f"Error in model training: {str(e)}")
            raise
    
    def run_hyperparameter_tuning(self, features_path: Optional[str] = None,
                                 target_path: Optional[str] = None):
        """
        Run hyperparameter tuning
        
        Args:
            features_path: Path to features data
            target_path: Path to target data
        """
        logger.info("Starting hyperparameter tuning...")
        
        try:
            self.hyperparameter_tuner = HyperparameterTuner(self.config)
            
            # Run optimization
            best_params = self.hyperparameter_tuner.run_optimization_pipeline(
                features_path, target_path
            )
            
            logger.info(f"Best parameters: {best_params}")
            logger.info("Hyperparameter tuning completed successfully")
            
            return best_params
            
        except Exception as e:
            logger.error(f"Error in hyperparameter tuning: {str(e)}")
            raise
    
    def run_model_evaluation(self, model_path: Optional[str] = None):
        """
        Run model evaluation
        
        Args:
            model_path: Path to model file
        """
        logger.info("Starting model evaluation...")
        
        try:
            self.model_evaluator = ModelEvaluator(self.config)
            
            # Run evaluation
            results = self.model_evaluator.run_evaluation_pipeline(model_path)
            
            logger.info("Model evaluation completed successfully")
            
            return results
            
        except Exception as e:
            logger.error(f"Error in model evaluation: {str(e)}")
            raise
    
    def start_model_server(self, host: Optional[str] = None,
                          port: Optional[int] = None):
        """
        Start model serving API
        
        Args:
            host: Server host
            port: Server port
        """
        logger.info("Starting model server...")
        
        try:
            self.model_server = ModelServer(self.config)
            self.model_server.run_server(host, port)
            
        except Exception as e:
            logger.error(f"Error starting model server: {str(e)}")
            raise
    
    def run_full_pipeline(self):
        """Run complete pipeline from data to deployment"""
        logger.info("Starting full pipeline...")
        
        try:
            # 1. Data Pipeline
            data = self.run_data_pipeline()
            
            # 2. Feature Engineering
            features, target = self.run_feature_engineering()
            
            # 3. Hyperparameter Tuning (optional)
            if self.config.ENABLE_HYPERPARAMETER_TUNING:
                best_params = self.run_hyperparameter_tuning()
                # Update config with best parameters
                self.config.update_with_best_params(best_params)
            
            # 4. Model Training
            self.run_model_training()
            
            # 5. Model Evaluation
            results = self.run_model_evaluation()
            
            # 6. Start Model Server
            if self.config.ENABLE_MODEL_SERVING:
                self.start_model_server()
            
            logger.info("Full pipeline completed successfully")
            
            return results
            
        except Exception as e:
            logger.error(f"Error in full pipeline: {str(e)}")
            raise
    
    def run_interactive_mode(self):
        """Run application in interactive mode"""
        print("\n" + "="*50)
        print("AUTOMATED TRADING APPLICATION")
        print("="*50)
        
        while True:
            print("\nAvailable Commands:")
            print("1. Run Data Pipeline")
            print("2. Run Feature Engineering")
            print("3. Run Model Training")
            print("4. Run Hyperparameter Tuning")
            print("5. Run Model Evaluation")
            print("6. Start Model Server")
            print("7. Run Full Pipeline")
            print("8. Exit")
            
            choice = input("\nEnter your choice (1-8): ").strip()
            
            if choice == "1":
                symbols = input("Enter symbols (comma-separated) [default: config]: ")
                start_date = input("Enter start date (YYYY-MM-DD) [default: config]: ")
                end_date = input("Enter end date (YYYY-MM-DD) [default: config]: ")
                
                symbols = symbols.split(",") if symbols else None
                start_date = start_date if start_date else None
                end_date = end_date if end_date else None
                
                self.run_data_pipeline(symbols, start_date, end_date)
                
            elif choice == "2":
                data_path = input("Enter data path [optional]: ")
                data_path = data_path if data_path else None
                self.run_feature_engineering(data_path)
                
            elif choice == "3":
                features_path = input("Enter features path [optional]: ")
                target_path = input("Enter target path [optional]: ")
                
                features_path = features_path if features_path else None
                target_path = target_path if target_path else None
                
                self.run_model_training(features_path, target_path)
                
            elif choice == "4":
                features_path = input("Enter features path [optional]: ")
                target_path = input("Enter target path [optional]: ")
                
                features_path = features_path if features_path else None
                target_path = target_path if target_path else None
                
                self.run_hyperparameter_tuning(features_path, target_path)
                
            elif choice == "5":
                model_path = input("Enter model path [optional]: ")
                model_path = model_path if model_path else None
                self.run_model_evaluation(model_path)
                
            elif choice == "6":
                host = input("Enter host [default: localhost]: ")
                port = input("Enter port [default: 8000]: ")
                
                host = host if host else None
                port = int(port) if port else None
                
                self.start_model_server(host, port)
                
            elif choice == "7":
                self.run_full_pipeline()
                
            elif choice == "8":
                print("Exiting application...")
                break
                
            else:
                print("Invalid choice. Please try again.")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Automated Trading Application")
    
    # Mode selection
    parser.add_argument(
        "--mode",
        choices=["data", "features", "train", "tune", "eval", "serve", "full", "interactive"],
        default="interactive",
        help="Run mode"
    )
    
    # Data pipeline arguments
    parser.add_argument("--symbols", nargs="+", help="Trading symbols")
    parser.add_argument("--start-date", help="Start date for data")
    parser.add_argument("--end-date", help="End date for data")
    
    # File paths
    parser.add_argument("--data-path", help="Path to data file")
    parser.add_argument("--features-path", help="Path to features file")
    parser.add_argument("--target-path", help="Path to target file")
    parser.add_argument("--model-path", help="Path to model file")
    
    # Server arguments
    parser.add_argument("--host", default="localhost", help="Server host")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    
    # Configuration
    parser.add_argument("--config", help="Path to configuration file")
    
    args = parser.parse_args()
    
    try:
        # Initialize application
        app = AutomatedTradingApp(args.config)
        
        # Run based on mode
        if args.mode == "data":
            app.run_data_pipeline(args.symbols, args.start_date, args.end_date)
            
        elif args.mode == "features":
            app.run_feature_engineering(args.data_path)
            
        elif args.mode == "train":
            app.run_model_training(args.features_path, args.target_path)
            
        elif args.mode == "tune":
            app.run_hyperparameter_tuning(args.features_path, args.target_path)
            
        elif args.mode == "eval":
            app.run_model_evaluation(args.model_path)
            
        elif args.mode == "serve":
            app.start_model_server(args.host, args.port)
            
        elif args.mode == "full":
            app.run_full_pipeline()
            
        elif args.mode == "interactive":
            app.run_interactive_mode()
    
    except KeyboardInterrupt:
        logger.info("Application interrupted by user")
        sys.exit(0)
        
    except Exception as e:
        logger.error(f"Application error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
