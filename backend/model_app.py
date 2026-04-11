"""
Flask API for solar flare prediction service using the trained model
with 30-second update frequency and enhanced data formatting.
"""
from flask import Flask, jsonify
from flask_cors import CORS
import logging
import threading
import time
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Cache for storing latest predictions
latest_data = None
latest_prediction = None
latest_timestamp = None

# Model and scaler objects
model = None
scaler = None
feature_columns = None

# NOAA endpoints
PLASMA_URL = "https://services.swpc.noaa.gov/products/solar-wind/plasma-5-minute.json"
MAG_URL = "https://services.swpc.noaa.gov/products/solar-wind/mag-5-minute.json"
XRAY_URL = "https://services.swpc.noaa.gov/json/goes/primary/xrays-1-day.json"

def load_model():
    """Load the trained model and scaler."""
    global model, scaler, feature_columns
    
    try:
        model_path = os.path.join("models", "ensemble_model.joblib")
        logger.info(f"Loading model from {model_path}")
        model = joblib.load(model_path)
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return False
    
    try:
        scaler_path = os.path.join("models", "scaler.joblib")
        logger.info(f"Loading scaler from {scaler_path}")
        scaler = joblib.load(scaler_path)
        logger.info("Scaler loaded successfully")
    except Exception as e:
        logger.error(f"Error loading scaler: {e}")
        return False
    
    # Define default feature columns
    feature_columns = [
        'epead_proton_flux_p1', 'epead_proton_flux_p2', 'epead_proton_flux_p3', 
        'epead_proton_flux_p4', 'epead_proton_flux_p5', 
        'bx_gse_1', 'by_gse_1', 'bz_gse_1', 'bt_total_1',
        'xray_flux_long', 'xray_flux_short',
        'proton_flux_ratio_p1_p2', 'proton_flux_ratio_p2_p3',
        'xray_flux_long_diff', 'xray_flux_short_diff',
        'xray_flux_long_5min_avg', 'xray_flux_short_5min_avg'
    ]
    
    # Try to load feature columns from a file
    feature_file = os.path.join("models", "feature_columns.csv")
    if os.path.exists(feature_file):
        try:
            feature_columns = pd.read_csv(feature_file, header=None)[0].tolist()
            logger.info(f"Loaded {len(feature_columns)} feature columns from file")
        except Exception as e:
            logger.warning(f"Could not load feature columns from file: {e}")
    
    logger.info(f"Using {len(feature_columns)} feature columns")
    return True

def fetch_json_to_df(url):
    """Fetch JSON data from URL and convert to DataFrame."""
    try:
        import requests
        r = requests.get(url, timeout=10)
        if r.status_code != 200:
            logger.error(f"Error fetching data from {url}: Status code {r.status_code}")
            return pd.DataFrame()
            
        data = r.json()
        if isinstance(data, list) and len(data) > 0 and isinstance(data[0], list):
            return pd.DataFrame(data[1:], columns=data[0])
        return pd.DataFrame(data)
    except Exception as e:
        logger.error(f"Error fetching data from {url}: {e}")
        return pd.DataFrame()

def get_latest_data():
    """Fetch real-time solar data from NOAA."""
    logger.info("Fetching real-time solar data from NOAA...")
    
    try:
        # Fetch data from each endpoint
        plasma = fetch_json_to_df(PLASMA_URL)
        mag = fetch_json_to_df(MAG_URL)
        xray = fetch_json_to_df(XRAY_URL)
        
        if plasma.empty or mag.empty or xray.empty:
            logger.warning("One or more data sources returned empty data")
            return pd.DataFrame()
            
        # Convert time columns to datetime
        plasma["time_tag"] = pd.to_datetime(plasma["time_tag"], errors="coerce", utc=True)
        mag["time_tag"] = pd.to_datetime(mag["time_tag"], errors="coerce", utc=True)
        xray["time_tag"] = pd.to_datetime(xray["time_tag"], errors="coerce", utc=True)

        # Drop rows with missing time values
        plasma = plasma.dropna(subset=["time_tag"]).sort_values("time_tag")
        mag = mag.dropna(subset=["time_tag"]).sort_values("time_tag")
        xray = xray.dropna(subset=["time_tag"]).sort_values("time_tag")
        
        # Convert numeric columns
        for col in plasma.columns:
            if col != "time_tag":
                plasma[col] = pd.to_numeric(plasma[col], errors='coerce')
                
        for col in mag.columns:
            if col != "time_tag":
                mag[col] = pd.to_numeric(mag[col], errors='coerce')
                
        for col in xray.columns:
            if col != "time_tag":
                xray[col] = pd.to_numeric(xray[col], errors='coerce')

        # Merge datasets
        df = pd.merge_asof(plasma, mag, on="time_tag", direction="nearest")
        df = pd.merge_asof(df, xray, on="time_tag", direction="nearest")
        
        # Process into model-ready format
        processed_df = process_data(df)
        
        logger.info(f"Processed {len(processed_df)} records of solar data")
        return processed_df
        
    except Exception as e:
        logger.error(f"Error fetching dataset: {e}")
        return pd.DataFrame()

def process_data(raw_data):
    """Process raw data into the format expected by the model."""
    if raw_data.empty:
        return pd.DataFrame()
    
    # Create a new DataFrame with the expected structure
    processed_df = pd.DataFrame()
    
    # Time field handling
    processed_df['time'] = raw_data['time_tag']
    
    # Add speed field for frontend explicitly
    if 'speed' in raw_data.columns:
        processed_df['speed'] = raw_data['speed']
    elif 'density' in raw_data.columns:
        # Approximate speed from density as a fallback
        processed_df['speed'] = raw_data['density'] * 10
    else:
        processed_df['speed'] = 400  # Default value
    
    # Map magnetic field components
    field_mapping = {
        'bx_gsm': 'bx_gse_1',
        'by_gsm': 'by_gse_1',
        'bz_gsm': 'bz_gse_1',
        'bt': 'bt_total_1'
    }
    
    for raw_col, model_col in field_mapping.items():
        if raw_col in raw_data.columns:
            processed_df[model_col] = raw_data[raw_col]
        else:
            logger.warning(f"Column {raw_col} not found in raw data, using zeros")
            processed_df[model_col] = 0
    
    # Map flux data
    if 'flux' in raw_data.columns:
        processed_df['xray_flux_long'] = raw_data['flux']
        processed_df['xray_flux_short'] = raw_data['flux']  # Use same value as proxy
    else:
        processed_df['xray_flux_long'] = 1e-6  # Default B-class flux
        processed_df['xray_flux_short'] = 1e-6
    
    # Create proton flux values using density as a proxy
    for i in range(1, 6):
        col_name = f'epead_proton_flux_p{i}'
        if 'density' in raw_data.columns:
            # Scale density differently for each channel
            processed_df[col_name] = raw_data['density'] * (0.5 ** (i-1))
        else:
            processed_df[col_name] = 10 ** (5 - i)
    
    # Calculate derived features
    processed_df['proton_flux_ratio_p1_p2'] = processed_df['epead_proton_flux_p1'] / (processed_df['epead_proton_flux_p2'] + 1e-10)
    processed_df['proton_flux_ratio_p2_p3'] = processed_df['epead_proton_flux_p2'] / (processed_df['epead_proton_flux_p3'] + 1e-10)
    
    # Sort by time
    processed_df = processed_df.sort_values('time')
    
    # Calculate flux differences
    processed_df['xray_flux_long_diff'] = processed_df['xray_flux_long'].diff().fillna(0)
    processed_df['xray_flux_short_diff'] = processed_df['xray_flux_short'].diff().fillna(0)
    
    # Calculate 5-minute averages
    processed_df['xray_flux_long_5min_avg'] = processed_df['xray_flux_long'].rolling(window=5, min_periods=1).mean()
    processed_df['xray_flux_short_5min_avg'] = processed_df['xray_flux_short'].rolling(window=5, min_periods=1).mean()
    
    # Fill any NaN values
    processed_df = processed_df.fillna(0)
    
    return processed_df

def make_predictions(solar_data):
    """Make predictions using the trained model."""
    global model, scaler, feature_columns
    
    if solar_data.empty:
        logger.warning("Cannot make predictions on empty data")
        return pd.DataFrame()
    
    try:
        # Use trained model if available
        if model is not None and scaler is not None:
            # Add missing columns if needed
            for col in feature_columns:
                if col not in solar_data.columns:
                    solar_data[col] = 0
            
            # Select features in the correct order
            X = solar_data[feature_columns].values
            
            # Scale features
            X_scaled = scaler.transform(X)
            
            # Make predictions
            probabilities = model.predict_proba(X_scaled)[:, 1]
        else:
            # Fallback rule-based prediction if model not available
            logger.warning("Using rule-based prediction as fallback")
            
            # Base probability on X-ray flux
            probabilities = solar_data['xray_flux_long'].apply(
                lambda x: 0.01 if x < 1e-7 else 
                           0.05 if x < 1e-6 else 
                           0.2 if x < 1e-5 else 
                           0.6 if x < 1e-4 else 0.9
            ).values
            
            # Adjust based on magnetic field
            bt_factor = solar_data['bt_total_1'].fillna(0) / 10
            bz_factor = np.abs(solar_data['bz_gse_1'].fillna(0)) / 5
            
            # Cap factors
            bt_factor = bt_factor.clip(0, 0.4)
            bz_factor = bz_factor.clip(0, 0.3)
            
            # Add factors
            probabilities = np.minimum(probabilities + bt_factor.values + bz_factor.values, 0.95)
        
        # Create results DataFrame
        results = pd.DataFrame()
        results['time'] = solar_data['time']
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

def update_predictions():
    """Fetch data and make predictions."""
    global latest_data, latest_prediction, latest_timestamp
    
    try:
        logger.info("Updating predictions...")
        solar_data = get_latest_data()
        
        if not solar_data.empty:
            logger.info(f"Making predictions on {len(solar_data)} records")
            predictions = make_predictions(solar_data)
            
            if not predictions.empty:
                latest_data = solar_data.to_dict(orient="records")
                latest_prediction = predictions.to_dict(orient="records")
                latest_timestamp = datetime.now().isoformat()
                
                logger.info(f"Updated predictions at {latest_timestamp}")
                return True
            else:
                logger.warning("Prediction resulted in empty data")
                return False
        else:
            logger.warning("No data received from NOAA")
            return False
                
    except Exception as e:
        logger.error(f"Error updating predictions: {e}")
        return False

# Run update in separate thread
def update_loop():
    """Background loop to periodically update predictions."""
    while True:
        try:
            update_predictions()
        except Exception as e:
            logger.error(f"Error in update loop: {e}")
        
        # Wait 30 seconds before next update
        time.sleep(30)

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "last_update": latest_timestamp or "None",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None,
        "update_frequency": "30 seconds"
    })

@app.route('/api/solar-data', methods=['GET'])
def get_solar_data():
    """Get latest solar data"""
    if latest_data is None:
        return jsonify({"error": "No data available yet"}), 404
        
    return jsonify({
        "timestamp": latest_timestamp,
        "data": latest_data
    })

@app.route('/api/predictions', methods=['GET'])
def get_predictions():
    """Get latest predictions"""
    if latest_prediction is None:
        return jsonify({"error": "No predictions available yet"}), 404
        
    return jsonify({
        "timestamp": latest_timestamp,
        "predictions": latest_prediction
    })

@app.route('/api/summary', methods=['GET'])
def get_summary():
    """Get summary of latest predictions"""
    if latest_prediction is None:
        return jsonify({"error": "No predictions available yet"}), 404
    
    # Create summary statistics
    predictions_df = pd.DataFrame(latest_prediction)
    
    # Calculate metrics
    max_probability = predictions_df['flare_probability'].max()
    avg_probability = predictions_df['flare_probability'].mean()
    risk_counts = predictions_df['risk_level'].value_counts().to_dict()
    flare_counts = predictions_df['predicted_class'].value_counts().to_dict()
    
    # Get current highest risk record
    highest_risk_idx = predictions_df['flare_probability'].idxmax()
    highest_risk = predictions_df.iloc[highest_risk_idx].to_dict()
    
    # Calculate 24-hour trend (if enough data)
    trend = 0.0
    trend_description = "stable"
    if len(predictions_df) > 1:
        recent_avg = predictions_df['flare_probability'].iloc[-min(3, len(predictions_df)):].mean()
        earlier_avg = predictions_df['flare_probability'].iloc[:max(1, len(predictions_df)-3)].mean()
        trend = recent_avg - earlier_avg
        trend_description = "increasing" if trend > 0.05 else "decreasing" if trend < -0.05 else "stable"
    
    return jsonify({
        "timestamp": latest_timestamp,
        "max_probability": max_probability,
        "avg_probability": avg_probability,
        "risk_distribution": risk_counts,
        "flare_class_distribution": flare_counts,
        "highest_risk": highest_risk,
        "trend": trend,
        "trend_description": trend_description,
        "update_frequency": "30 seconds"
    })

if __name__ == '__main__':
    # Print startup information with the date format you provided
    current_utc = datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')
    current_user = os.getlogin()
    
    print(f"Starting model-based Flask server on http://localhost:8000")
    print(f"Current Date and Time (UTC): {current_utc}")
    print(f"Current User's Login: {current_user}")
    
    # Load the model and scaler
    if not load_model():
        print("WARNING: Failed to load model. Using fallback prediction method.")
    
    # Perform initial update
    update_predictions()
    
    # Start the update thread - only once!
    update_thread = threading.Thread(target=update_loop, daemon=True)
    update_thread.start()
    
    # Start server
    app.run(host='127.0.0.1', port=8000, debug=False)