"""
Flask API for solar flare prediction service with email alerts
"""
from flask import Flask, jsonify, request
from flask_cors import CORS
import logging
import time
import pandas as pd
import numpy as np
from datetime import datetime
import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import threading

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Cache for storing predictions
latest_data = None
latest_prediction = None
latest_timestamp = None

# Email configuration
EMAIL_SENDER = os.environ.get("EMAIL_SENDER", "your_email@gmail.com")
EMAIL_PASSWORD = os.environ.get("EMAIL_PASSWORD", "your_app_password")

# NOAA endpoints
PLASMA_URL = "https://services.swpc.noaa.gov/products/solar-wind/plasma-5-minute.json"
MAG_URL = "https://services.swpc.noaa.gov/products/solar-wind/mag-5-minute.json"
XRAY_URL = "https://services.swpc.noaa.gov/json/goes/primary/xrays-1-day.json"

def send_alert_emails(risk_level, probability):
    """Send email alerts to subscribers when risk is elevated"""
    try:
        # Check if subscribers file exists
        if not os.path.exists("mails.csv"):
            logger.warning("No subscribers file found")
            return False
            
        # Read subscribers
        subscribers_df = pd.read_csv("mails.csv")
        if subscribers_df.empty:
            logger.warning("No subscribers found in file")
            return False
            
        recipients = subscribers_df['email'].dropna().tolist()
        subject = f"AuroraAlert - Solar Storm {risk_level} Risk Warning"
        
        body = f"""
        <html>
        <body>
            <h2>⚠️ Aurora Alert!</h2>
            <p>Our model predicts a <strong>{risk_level.lower()}</strong> risk of solar storm with a probability of {probability:.1f}%.</p>
            <p>Please take necessary precautions.</p>
            <p>Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC')}</p>
            <p>For more details, visit our dashboard.</p>
        </body>
        </html>
        """
        
        # Setup SMTP server connection
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(EMAIL_SENDER, EMAIL_PASSWORD)
        
        # Send emails to each recipient
        for recipient in recipients:
            try:
                msg = MIMEMultipart("alternative")
                msg["From"] = EMAIL_SENDER
                msg["To"] = recipient
                msg["Subject"] = subject
                msg.attach(MIMEText(body, "html"))
                server.sendmail(EMAIL_SENDER, recipient, msg.as_string())
                logger.info(f"Alert email sent to {recipient}")
                time.sleep(0.5)  # Brief pause between emails
            except Exception as e:
                logger.error(f"Failed to send email to {recipient}: {e}")
        
        # Close SMTP server connection
        server.quit()
        logger.info(f"Alert emails sent to {len(recipients)} recipients")
        return True
        
    except Exception as e:
        logger.error(f"Failed to send alert emails: {e}")
        return False

def fetch_json_to_df(url):
    """Fetch JSON data from URL and convert to DataFrame."""
    try:
        import requests
        r = requests.get(url)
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
    
    # Add speed field for frontend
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
        processed_df['xray_flux_long'] = 1e-6  # Default value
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
    """
    Generate predictions using rule-based approach instead of model.
    This avoids the scikit-learn version incompatibility.
    """
    if solar_data.empty:
        return pd.DataFrame()
    
    # Create results dataframe
    results = pd.DataFrame()
    results['time'] = solar_data['time']
    
    # 1. Base probability on X-ray flux levels
    def flux_to_probability(flux):
        if flux < 1e-7:
            return 0.01  # Very low (A-class)
        elif flux < 1e-6:
            return 0.05  # Low (B-class)
        elif flux < 1e-5:
            return 0.2   # Medium (C-class)
        elif flux < 1e-4:
            return 0.6   # High (M-class)
        else:
            return 0.9   # Very high (X-class)
    
    results['flux_probability'] = solar_data['xray_flux_long'].apply(flux_to_probability)
    
    # 2. Add risk from magnetic field complexity
    bt_factor = solar_data['bt_total_1'].fillna(0) / 10  # Normalize by 10nT
    bz_factor = np.abs(solar_data['bz_gse_1'].fillna(0)) / 5  # Using bz_gse_1
    
    # Cap factors at reasonable values
    bt_factor = bt_factor.clip(0, 0.4)  # Max 0.4 contribution
    bz_factor = bz_factor.clip(0, 0.3)  # Max 0.3 contribution
    
    # 3. Combine probabilities (ensure we don't exceed 1.0)
    results['flare_probability'] = (
        results['flux_probability'] + bt_factor + bz_factor
    ).clip(0, 0.95)  # Cap at 0.95
    
    # 4. Determine risk levels and flare class
    results['risk_level'] = results['flare_probability'].apply(
        lambda p: "Low" if p < 0.1 else "Medium" if p < 0.3 else "High"
    )
    
    results['predicted_class'] = results['flare_probability'].apply(
        lambda p: "A/B" if p < 0.1 else "C" if p < 0.3 else "M/X"
    )
    
    # 5. Binary prediction (yes/no) using 0.3 threshold
    results['predicted_flare'] = (results['flare_probability'] >= 0.3).astype(int)
    
    return results

def update_predictions():
    """Fetch data and make predictions."""
    global latest_data, latest_prediction, latest_timestamp
    
    try:
        logger.info("Updating predictions...")
        solar_data = get_latest_data()
        
        if not solar_data.empty:
            logger.info(f"Making predictions on {len(solar_data)} records")
            predictions = make_predictions(solar_data)
            
            latest_data = solar_data.to_dict(orient="records")
            latest_prediction = predictions.to_dict(orient="records")
            latest_timestamp = pd.Timestamp.now().isoformat()
            
            logger.info(f"Updated predictions at {latest_timestamp}")
            return True
        else:
            logger.warning("No data received from NOAA")
            return False
                
    except Exception as e:
        logger.error(f"Error updating predictions: {e}")
        return False

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({"status": "healthy"})

@app.route('/api/solar-data', methods=['GET'])
def get_solar_data():
    """Get latest solar data"""
    # Update on demand rather than using a thread
    update_predictions()
    
    if latest_data is None:
        return jsonify({"error": "No data available yet"}), 404
        
    return jsonify({
        "timestamp": latest_timestamp,
        "data": latest_data
    })

@app.route('/api/predictions', methods=['GET'])
def get_predictions():
    """Get latest predictions"""
    # Update on demand rather than using a thread
    update_predictions()
    
    if latest_prediction is None:
        return jsonify({"error": "No predictions available yet"}), 404
        
    return jsonify({
        "timestamp": latest_timestamp,
        "predictions": latest_prediction
    })

@app.route('/api/manual-prediction', methods=['POST'])
def manual_prediction():
    """Make prediction from manually provided parameters"""
    try:
        # Get parameters from request
        data = request.json
        if not data:
            return jsonify({"error": "No input data provided"}), 400
            
        # Create a single-row DataFrame with the input parameters
        input_df = pd.DataFrame([data])
        
        # Fill required fields if missing
        required_fields = [
            'bx_gse_1', 'by_gse_1', 'bz_gse_1', 'bt_total_1',
            'xray_flux_long', 'xray_flux_short',
            'epead_proton_flux_p1', 'epead_proton_flux_p2', 'epead_proton_flux_p3',
            'epead_proton_flux_p4', 'epead_proton_flux_p5'
        ]
        
        for field in required_fields:
            if field not in input_df.columns:
                input_df[field] = 0  # Default value
        
        # Add time field
        input_df['time'] = pd.Timestamp.now()
        
        # Calculate derived features
        input_df['proton_flux_ratio_p1_p2'] = input_df['epead_proton_flux_p1'] / (input_df['epead_proton_flux_p2'] + 1e-10)
        input_df['proton_flux_ratio_p2_p3'] = input_df['epead_proton_flux_p2'] / (input_df['epead_proton_flux_p3'] + 1e-10)
        input_df['xray_flux_long_diff'] = 0  # No diff for single point
        input_df['xray_flux_short_diff'] = 0  # No diff for single point
        input_df['xray_flux_long_5min_avg'] = input_df['xray_flux_long']
        input_df['xray_flux_short_5min_avg'] = input_df['xray_flux_short']
        
        # Make prediction
        predictions = make_predictions(input_df)
        
        if predictions.empty:
            return jsonify({"error": "Failed to generate prediction"}), 500
        
        # Get the first (and only) prediction
        prediction = predictions.iloc[0].to_dict()
        
        # Check if we need to send alert emails (risk > 20%)
        if prediction['flare_probability'] > 0.2:
            # Send email in background to avoid blocking
            threading.Thread(target=send_alert_emails, 
                            args=(prediction['risk_level'], prediction['flare_probability']*100)).start()
        
        # Return the prediction
        return jsonify({
            "prediction_timestamp": pd.Timestamp.now().isoformat(),
            "probability": prediction['flare_probability'],
            "risk_level": prediction['risk_level'],
            "flare_class": prediction['predicted_class'],
            "alert_triggered": prediction['flare_probability'] > 0.2
        })
        
    except Exception as e:
        logger.error(f"Error making manual prediction: {e}")
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

@app.route('/api/summary', methods=['GET']) 
def get_summary():
    """Get summary of latest predictions"""
    # Update on demand rather than using a thread
    update_predictions()
    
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
    
    # Check if we need to send email alerts for high risk
    if max_probability > 0.2:  # Over 20%
        # Get highest risk level
        risk_level = highest_risk['risk_level']
        # Send email in background thread to avoid blocking
        threading.Thread(target=send_alert_emails, 
                        args=(risk_level, max_probability*100)).start()
    
    return jsonify({
    "timestamp": latest_timestamp,
    "max_probability": float(max_probability),
    "avg_probability": float(avg_probability),
    "risk_distribution": {k: int(v) for k, v in risk_counts.items()},
    "flare_class_distribution": {k: int(v) for k, v in flare_counts.items()},
    "highest_risk": {
        k: (float(v) if isinstance(v, (np.float64, np.float32)) 
            else int(v) if isinstance(v, (np.int64, np.int32)) 
            else bool(v) if isinstance(v, (np.bool_,)) 
            else v)
        for k, v in highest_risk.items()
    },
    "alert_sent": bool(max_probability > 0.2)
})

@app.route('/api/send-alerts', methods=['POST'])
def send_alerts():
    """Manually trigger alert emails"""
    try:
        data = request.json
        if not data or 'risk_level' not in data or 'probability' not in data:
            return jsonify({"error": "Missing risk_level or probability"}), 400
            
        risk_level = data['risk_level']
        probability = float(data['probability'])
        
        # Send emails
        success = send_alert_emails(risk_level, probability)
        
        if success:
            return jsonify({"status": "success", "message": "Alert emails sent"})
        else:
            return jsonify({"status": "error", "message": "Failed to send some or all emails"}), 500
            
    except Exception as e:
        logger.error(f"Error sending alerts: {e}")
        return jsonify({"error": f"Failed to send alerts: {str(e)}"}), 500

if __name__ == '__main__':
    current_utc = datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')
    current_user = os.getlogin()
    
    print(f"Starting Flask server on http://localhost:8000")
    print(f"Current Date and Time (UTC - YYYY-MM-DD HH:MM:SS formatted): {current_utc}")
    print(f"Current User's Login: {current_user}")
    
    # Perform initial update - no thread needed
    update_predictions()
    
    # Start server without debug mode
    app.run(host='127.0.0.1', port=8000, debug=False)