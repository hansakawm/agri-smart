from flask import Flask, render_template, request, jsonify
import os
import sys

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Lazy-load models (only once on first request) ──
_crop_model_loaded    = False
_disease_model_loaded = False

def get_crop_predictor():
    global _crop_model_loaded
    if not _crop_model_loaded:
        from models.crop_recommender import predict_crop as _predict
        globals()['_predict_crop'] = _predict
        _crop_model_loaded = True
    return globals()['_predict_crop']

def get_disease_predictor():
    global _disease_model_loaded
    if not _disease_model_loaded:
        from models.disease_detector import predict_disease as _predict
        globals()['_predict_disease'] = _predict
        _disease_model_loaded = True
    return globals()['_predict_disease']

# ── Page Routes ────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/crop-recommendation')
def crop_recommendation():
    return render_template('crop_recommendation.html')

@app.route('/disease-detection')
def disease_detection():
    return render_template('disease_detection.html')

@app.route('/results')
def results():
    return render_template('results.html')

@app.route('/about')
def about():
    return render_template('about.html')

# ── API Routes ─────────────────────────────────────
@app.route('/api/recommend-crop', methods=['POST'])
def api_recommend_crop():
    try:
        data = request.get_json()
        required = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
        for field in required:
            if field not in data:
                return jsonify({'error': f'Missing field: {field}'}), 400
        predict_crop = get_crop_predictor()
        result = predict_crop(data)
        return jsonify(result)
    except FileNotFoundError as e:
        return jsonify({'status': 'stub', 'error': str(e), 'crops': [
            {'name': 'Rice',       'confidence': 94.3},
            {'name': 'Jute',       'confidence': 76.1},
            {'name': 'Cotton',     'confidence': 61.8},
            {'name': 'Maize',      'confidence': 45.2},
            {'name': 'Lentil',     'confidence': 31.7},
        ]}), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/detect-disease', methods=['POST'])
def api_detect_disease():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'Empty filename'}), 400
        predict_disease = get_disease_predictor()
        result = predict_disease(file)
        return jsonify(result)
    except FileNotFoundError as e:
        return jsonify({'status': 'stub', 'error': str(e),
                        'crop': 'Tomato', 'disease': 'Early Blight',
                        'confidence': 88.4,
                        'treatment': 'Model not trained yet.'}), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ──────────────────────────────────────────────────
if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    app.run(debug=True, port=5000)