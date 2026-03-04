from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import pickle
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, 'best_model.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'scaler.pkl')
FEATURE_NAMES_PATH = os.path.join(BASE_DIR, 'feature_names.pkl')

model = None
scaler = None
feature_names = None

def load_model():
    global model, scaler, feature_names
    try:
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        with open(SCALER_PATH, 'rb') as f:
            scaler = pickle.load(f)
        with open(FEATURE_NAMES_PATH, 'rb') as f:
            feature_names = pickle.load(f)
        print("Model loaded successfully!")
        return True
    except FileNotFoundError as e:
        print(f"Model files not found: {e}")
        print("Please run the Jupyter notebook first to train and save the model.")
        return False

JOB_TYPES = ['admin.', 'blue-collar', 'entrepreneur', 'housemaid', 'management', 
             'retired', 'self-employed', 'services', 'student', 'technician', 'unemployed']

EDUCATION_LEVELS = ['primary', 'secondary', 'tertiary']

MARITAL_STATUS = ['divorced', 'married', 'single']

CONTACT_TYPES = ['cellular', 'telephone']

MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']

POUTCOME_TYPES = ['failure', 'other', 'success']


def preprocess_input(form_data):
    numerical_features = ['age', 'balance', 'day', 'duration', 'campaign', 'pdays', 'previous']
    input_df = pd.DataFrame(0, index=[0], columns=feature_names)
    
    input_df['age'] = float(form_data['age'])
    input_df['balance'] = float(form_data['balance'])
    input_df['day'] = float(form_data['day'])
    input_df['duration'] = float(form_data['duration'])
    input_df['campaign'] = float(form_data['campaign'])
    input_df['pdays'] = float(form_data['pdays'])
    input_df['previous'] = float(form_data['previous'])
    
    input_df['default'] = 1 if form_data['default'] == 'yes' else 0
    input_df['housing'] = 1 if form_data['housing'] == 'yes' else 0
    input_df['loan'] = 1 if form_data['loan'] == 'yes' else 0
    
    job = form_data['job']
    if job != 'admin.':
        job_col = f'job_{job}'
        if job_col in feature_names:
            input_df[job_col] = 1
    
    marital = form_data['marital']
    if marital != 'divorced':
        marital_col = f'marital_{marital}'
        if marital_col in feature_names:
            input_df[marital_col] = 1
    
    education = form_data['education']
    if education != 'primary':
        edu_col = f'education_{education}'
        if edu_col in feature_names:
            input_df[edu_col] = 1
    
    contact = form_data['contact']
    if contact != 'cellular':
        contact_col = f'contact_{contact}'
        if contact_col in feature_names:
            input_df[contact_col] = 1
    
    month = form_data['month']
    if month != 'apr':
        month_col = f'month_{month}'
        if month_col in feature_names:
            input_df[month_col] = 1
    
    poutcome = form_data['poutcome']
    if poutcome != 'failure':
        poutcome_col = f'poutcome_{poutcome}'
        if poutcome_col in feature_names:
            input_df[poutcome_col] = 1
    
    input_df[numerical_features] = scaler.transform(input_df[numerical_features])
    
    return input_df


@app.route('/')
def index():
    return render_template('home.html')


@app.route('/prediction')
def prediction_form():
    return render_template('predict.html', 
                          jobs=JOB_TYPES,
                          education_levels=EDUCATION_LEVELS,
                          marital_statuses=MARITAL_STATUS,
                          contact_types=CONTACT_TYPES,
                          months=MONTHS,
                          poutcome_types=POUTCOME_TYPES)


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return render_template('result.html', 
                              error="Model not loaded. Please run the Jupyter notebook first.")
    
    try:
        form_data = {
            'age': request.form['age'],
            'job': request.form['job'],
            'marital': request.form['marital'],
            'education': request.form['education'],
            'default': request.form['default'],
            'balance': request.form['balance'],
            'housing': request.form['housing'],
            'loan': request.form['loan'],
            'contact': request.form['contact'],
            'day': request.form['day'],
            'month': request.form['month'],
            'duration': request.form['duration'],
            'campaign': request.form['campaign'],
            'pdays': request.form['pdays'],
            'previous': request.form['previous'],
            'poutcome': request.form['poutcome']
        }
        
        input_df = preprocess_input(form_data)
        
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0]
        
        result = {
            'prediction': 'Yes - Client will likely subscribe!' if prediction == 1 else 'No - Client is unlikely to subscribe',
            'probability_yes': f"{probability[1] * 100:.2f}%",
            'probability_no': f"{probability[0] * 100:.2f}%",
            'confidence': f"{max(probability) * 100:.2f}%",
            'input_data': form_data
        }
        
        return render_template('result.html', result=result)
    
    except Exception as e:
        return render_template('result.html', error=f"Error processing request: {str(e)}")


@app.route('/api/predict', methods=['POST'])
def api_predict():
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        data = request.get_json()
        input_df = preprocess_input(data)
        
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0]
        
        return jsonify({
            'prediction': int(prediction),
            'prediction_label': 'yes' if prediction == 1 else 'no',
            'probability_yes': float(probability[1]),
            'probability_no': float(probability[0])
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/health')
def health():
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None
    })


load_model()

if __name__ == '__main__':
    model_loaded = load_model()
    
    if not model_loaded:
        print("\n" + "="*60)
        print("WARNING: Model files not found!")
        print("Please run the Jupyter notebook to train and save the model.")
        print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
