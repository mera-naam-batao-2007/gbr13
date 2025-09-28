# Final, correct version with CORS support - Sept 28
import numpy as np
import joblib
from flask import Flask, request, jsonify
from flask_cors import CORS  # <-- 1. IMPORT THE NEW LIBRARY
import os

app = Flask(__name__)
CORS(app)  # <-- 2. ENABLE CORS FOR YOUR ENTIRE APP

# Load the model bundle
MODEL_FILE = 'crop_yield_model_bundle.joblib'
try:
    model_bundle = joblib.load(MODEL_FILE)
    print("Model bundle loaded successfully.")
except Exception as e:
    print(f"Error loading model bundle: {e}")
    model_bundle = None

# Your optimization function
def optimize_with_formula(X_current, target_percents, costs, base_yield=500, threshold=200, lr=0.5):
    results = {}
    for perc in target_percents:
        target_yield = base_yield * (1 + perc)
        X_temp = [float(i) for i in X_current[:4].copy()]
        step = 0
        max_steps = 10000
        while step < max_steps:
            N, P, K, Land = X_temp
            predicted_yield = base_yield + 0.3*N + 0.2*P + 0.25*K + 0.01*Land
            if predicted_yield >= target_yield:
                results[str(int(perc*100))] = {'N': N, 'P': P, 'K': K, 'Land': Land, 'Total Cost': N*costs['N'] + P*costs['P'] + K*costs['K'] + Land*costs['Land']}
                break
            X_temp[0] += lr; X_temp[1] += lr; X_temp[2] += lr
            if any(x >= threshold for x in X_temp[:3]):
                X_temp[3] += lr * 0.5
            X_temp[:4] = np.minimum(X_temp[:4], threshold)
            step += 1
        if step >= max_steps:
            results[str(int(perc*100))] = "Not achievable within thresholds"
    return results

# Main API endpoint
@app.route('/optimize', methods=['POST'])
def optimize():
    if model_bundle is None:
        return jsonify({"error": "Model not loaded. Check server logs."}), 500
    try:
        data = request.get_json()
        results = optimize_with_formula(data['current_inputs'], data['target_percents'], data['costs'])
        return jsonify(results)
    except Exception as e:
        return jsonify({"error": f"An error occurred: {e}"}), 500

# Root route for health check
@app.route('/', methods=['GET'])
def index():
    return "Crop Yield Optimizer API is running!"

# This part runs the app
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
