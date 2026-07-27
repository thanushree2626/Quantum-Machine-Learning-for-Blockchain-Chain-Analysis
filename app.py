import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ['MPLCONFIGDIR'] = os.path.join(BASE_DIR, '.matplotlib_cache')

import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify

from ml.analysis import analyze_blockchain_data
from ml.preprocess import preprocess_dataset, get_processed_data
from ml.classical import train_classical_model, get_classical_cache
from ml.quantum_model import train_quantum_model, get_quantum_cache

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024  # 32MB max upload

DEFAULT_CSV = os.path.join(BASE_DIR, 'ethereum_fraud.csv')

# Global dataset holder
current_df = None

def load_dataset():
    global current_df
    if current_df is None:
        if os.path.exists(DEFAULT_CSV):
            current_df = pd.read_csv(DEFAULT_CSV)
        else:
            raise FileNotFoundError("ethereum_fraud.csv not found in root directory.")
    return current_df

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_csv():
    global current_df
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file submitted'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No selected file'}), 400
            
        df = pd.read_csv(file)
        current_df = df
        return jsonify({
            'success': True,
            'message': f'Uploaded successfully! Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns.',
            'rows': df.shape[0],
            'cols': df.shape[1]
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/analyze', methods=['GET'])
def analyze():
    try:
        df = load_dataset()
        res = analyze_blockchain_data(df)
        return jsonify({'success': True, 'data': res})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/preprocess', methods=['POST'])
def preprocess():
    try:
        df = load_dataset()
        res = preprocess_dataset(df)
        return jsonify({'success': True, 'data': res})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/train/classical', methods=['POST'])
def train_classical():
    try:
        metrics = train_classical_model()
        return jsonify({'success': True, 'data': metrics})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/train/quantum', methods=['POST'])
def train_quantum():
    try:
        metrics = train_quantum_model()
        return jsonify({'success': True, 'data': metrics})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/predict', methods=['POST'])
def predict():
    try:
        payload = request.get_json(force=True)
        
        # Expected features: val_in, val_out, sent_tnx, received_tnx, avg val sent, avg val received, avg gas received
        feature_keys = [
            'val_in', 'val_out', 'sent_tnx', 'received_tnx',
            'avg val sent', 'avg val received', 'avg gas received'
        ]
        
        input_vals = []
        for k in feature_keys:
            val = float(payload.get(k, 0.0))
            input_vals.append(val)
            
        input_df = pd.DataFrame([input_vals], columns=feature_keys)
        
        # Retrieve preprocessing objects
        cache = get_processed_data()
        scaler = cache.get('scaler')
        
        # Fallback if scaler not initialized yet
        if scaler is None:
            df = load_dataset()
            preprocess_dataset(df)
            cache = get_processed_data()
            scaler = cache['scaler']

        scaled_vals = scaler.transform(input_df)
        
        # Model prediction using classical model (Random Forest)
        cls_cache = get_classical_cache()
        model = cls_cache.get('model')
        
        if model is None:
            train_classical_model()
            cls_cache = get_classical_cache()
            model = cls_cache['model']
            
        probs = model.predict_proba(scaled_vals)[0]
        prediction = int(np.argmax(probs))
        confidence = float(np.max(probs) * 100)
        
        label = "FRAUDULENT" if prediction == 1 else "LEGITIMATE"
        color = "red" if prediction == 1 else "green"
        
        return jsonify({
            'success': True,
            'prediction': prediction,
            'label': label,
            'color': color,
            'confidence': round(confidence, 2),
            'prob_normal': round(float(probs[0]) * 100, 2),
            'prob_fraud': round(float(probs[1]) * 100, 2)
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

from ml.assistant import generate_ai_response

@app.route('/chat', methods=['POST'])
def chat_assistant():
    try:
        payload = request.get_json(force=True)
        user_message = payload.get('message', '').strip()
        if not user_message:
            return jsonify({'success': False, 'error': 'Message cannot be empty'}), 400
            
        bot_response = generate_ai_response(user_message)
        return jsonify({
            'success': True,
            'response': bot_response
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/results', methods=['GET'])
def get_results():
    try:
        cls_cache = get_classical_cache()
        q_cache = get_quantum_cache()
        p_cache = get_processed_data()
        
        return jsonify({
            'success': True,
            'data': {
                'classical': cls_cache.get('metrics'),
                'quantum': q_cache.get('metrics'),
                'preprocessing': {
                    'rows_after': len(p_cache['y']) if p_cache.get('y') is not None else None,
                    'pca_variance': float(p_cache['pca'].explained_variance_ratio_.sum()*100) if p_cache.get('pca') else None
                },
                'graphs': [
                    '/static/graphs/fraud_distribution.png',
                    '/static/graphs/volume_distribution.png',
                    '/static/graphs/correlation_heatmap.png',
                    '/static/graphs/pca_scatter.png',
                    '/static/graphs/classical_cm.png',
                    '/static/graphs/feature_importance.png',
                    '/static/graphs/model_comparison.png'
                ]
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

def init_app_data():
    try:
        if os.path.exists(DEFAULT_CSV):
            print("⚡ Pre-loading dataset and training baseline models...")
            df = load_dataset()
            preprocess_dataset(df)
            train_classical_model()
            train_quantum_model(sample_size=150)
            print("✅ Pre-loading complete! All metrics pre-populated.")
    except Exception as e:
        print(f"Warning during pre-loading: {e}")

if __name__ == '__main__':
    init_app_data()
        
    port = int(os.environ.get('PORT', 5050))
    import socket
    def is_port_in_use(p):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            return s.connect_ex(('127.0.0.1', p)) == 0

    if is_port_in_use(port):
        for fallback in [5051, 8080, 8000, 5000]:
            if not is_port_in_use(fallback):
                port = fallback
                break
                
    print(f"\n🚀 Server starting on http://localhost:{port}\n")
    app.run(host='0.0.0.0', port=port, debug=False)
