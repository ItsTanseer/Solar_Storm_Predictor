"""
Service for making solar flare predictions.
"""
import pandas as pd
import numpy as np
import joblib
import os
import logging

logger = logging.getLogger(__name__)

class PredictionService:
    """Service for making solar flare predictions."""
    
    def __init__(self, model_path, scaler_path):
        """
        Initialize the prediction service.
        
        Args:
            model_path (str): Path to the trained model file
            scaler_path (str): Path to the feature scaler file
        """
        self.model = None
        self.scaler = None
        self.feature_columns = None
        
        # Load model
        try:
            logger.info(f"Loading model from {model_path}")
            self.model = joblib.load(model_path)
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
        
        # Load scaler
        try:
            logger.info(f"Loading scaler from {scaler_path}")
            self.scaler = joblib.load(scaler_path)
            logger.info("Scaler loaded successfully")
        except Exception as e:
            logger.error(f"Error loading scaler: {e}")
        
        # Try to load feature columns from a file, or use default list
        feature_columns_path = os.path.join(os.path.dirname(model_path), "feature_columns.csv")
        try:
            if os.path.exists(feature_columns_path):
                logger.info(f"Loading feature columns from {feature_columns_path}")
                self.feature_columns = pd.read_csv(feature_columns_path, header=None)[0].tolist()
                logger.info(f"Loaded {len(self.feature_columns)} feature columns")
            else:
                logger.warning(f"Feature columns file not found at {feature_columns_path}")
                self.feature_columns = [
                    'epead_proton_flux_p1', 'epead_proton_flux_p2', 'epead_proton_flux_p3', 
                    'epead_proton_flux_p4', 'epead_proton_flux_p5', 
                    'bx_gse_1', 'by_gse_1', 'bz_gse_1', 'bt_total_1',
                    'xray_flux_long', 'xray_flux_short',
                    'proton_flux_ratio_p1_p2', 'proton_flux_ratio_p2_p3',
                    'xray_flux_long_diff', 'xray_flux_short_diff',
                    'xray_flux_long_5min_avg', 'xray_flux_short_5min_avg'
                ]
                logger.info(f"Using default feature columns: {len(self.feature_columns)}")
        except Exception as e:
            logger.error(f"Error loading feature columns: {e}")
            
    def predict(self, data):
        """
        Make predictions on the provided data.
        
        Args:
            data (pandas.DataFrame): Processed solar data
            
        Returns:
            pandas.DataFrame: Prediction results
        """
        if data.empty:
            logger.warning("Cannot make predictions on empty data")
            return pd.DataFrame()
        
        if self.model is None or self.scaler is None:
            logger.error("Model or scaler not loaded, cannot make predictions")
            return pd.DataFrame()
        
        try:
            # Ensure all required features are present
            missing_features = [col for col in self.feature_columns if col not in data.columns]
            if missing_features:
                logger.warning(f"Data is missing {len(missing_features)} features: {missing_features[:5]}...")
                # Add missing columns with zeros
                for col in missing_features:
                    data[col] = 0
            
            # Select features in the correct order
            X = data[self.feature_columns].values
            
            # Scale features
            X_scaled = self.scaler.transform(X)
            
            # Make predictions
            probabilities = self.model.predict_proba(X_scaled)[:, 1]
            
            # Create results DataFrame
            results = pd.DataFrame()
            results['time'] = data['time']
            results['flare_probability'] = probabilities
            
            # Determine risk levels and flare class based on probability
            results['risk_level'] = results['flare_probability'].apply(
                lambda p: "Low" if p < 0.1 else "Medium" if p < 0.3 else "High"
            )
            
            results['predicted_class'] = results['flare_probability'].apply(
                lambda p: "A/B" if p < 0.1 else "C" if p < 0.3 else "M/X"
            )
            
            # Binary prediction (yes/no) using 0.3 threshold
            results['predicted_flare'] = (results['flare_probability'] >= 0.3).astype(int)
            
            logger.info(f"Made predictions for {len(results)} records")
            return results
            
        except Exception as e:
            logger.error(f"Error making predictions: {e}")
            return pd.DataFrame()