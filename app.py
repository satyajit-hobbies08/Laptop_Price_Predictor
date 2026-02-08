"""
Laptop Price Predictor - Premium Flask Web Application
A modern, elegant web interface for predicting laptop prices
"""

from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

# Load the model and dataframe
model_path = os.path.join(os.path.dirname(__file__), 'pipe.pkl')
df_path = os.path.join(os.path.dirname(__file__), 'df.pkl')

try:
    pipe = pickle.load(open(model_path, 'rb'))
    df = pickle.load(open(df_path, 'rb'))
    print("✅ Model and data loaded successfully!")
except FileNotFoundError:
    print("⚠️ Model files not found. Please run train_model.py first.")
    pipe = None
    df = None

# Get unique values for dropdowns
def get_dropdown_options():
    if df is not None:
        return {
            'companies': sorted(df['Company'].unique().tolist()),
            'types': sorted(df['TypeName'].unique().tolist()),
            'ram': sorted(df['Ram'].unique().tolist()),
            'cpu_brands': sorted(df['Cpu brand'].unique().tolist()),
            'gpu_brands': sorted(df['Gpu brand'].unique().tolist()),
            'os_options': sorted(df['os'].unique().tolist()),
            'hdd': [0, 128, 256, 512, 1000, 2000],
            'ssd': [0, 128, 256, 512, 1000, 2000]
        }
    return {}

@app.route('/')
def home():
    """Render the main page"""
    options = get_dropdown_options()
    return render_template('index.html', options=options)

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction request"""
    try:
        if pipe is None:
            return jsonify({
                'success': False,
                'error': 'Model not loaded. Please train the model first.'
            })
        
        # Get form data
        company = request.form.get('company')
        typename = request.form.get('type')
        ram = int(request.form.get('ram'))
        weight = float(request.form.get('weight'))
        touchscreen = int(request.form.get('touchscreen'))
        ips = int(request.form.get('ips'))
        ppi = float(request.form.get('ppi'))
        cpu_brand = request.form.get('cpu_brand')
        hdd = int(request.form.get('hdd'))
        ssd = int(request.form.get('ssd'))
        gpu_brand = request.form.get('gpu_brand')
        os_type = request.form.get('os')
        
        # Create input dataframe
        input_data = pd.DataFrame({
            'Company': [company],
            'TypeName': [typename],
            'Ram': [ram],
            'Weight': [weight],
            'Touchscreen': [touchscreen],
            'Ips': [ips],
            'ppi': [ppi],
            'Cpu brand': [cpu_brand],
            'HDD': [hdd],
            'SSD': [ssd],
            'Gpu brand': [gpu_brand],
            'os': [os_type]
        })
        
        # Make prediction (log price to actual price)
        log_price = pipe.predict(input_data)[0]
        price = np.exp(log_price)
        
        # Format price in Indian Rupees
        formatted_price = f"₹{price:,.2f}"
        
        return jsonify({
            'success': True,
            'price': formatted_price,
            'raw_price': round(price, 2)
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/api/specs')
def get_specs():
    """API endpoint to get dropdown specifications"""
    return jsonify(get_dropdown_options())

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print("\n" + "=" * 60)
    print("🚀 LAPTOP PRICE PREDICTOR - Premium Web Application")
    print("=" * 60)
    print(f"\n📍 Server running at: http://127.0.0.1:{port}")
    print("   Press Ctrl+C to stop the server\n")
    app.run(debug=False, host='0.0.0.0', port=port)
