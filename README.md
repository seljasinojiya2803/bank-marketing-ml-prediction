# Bank Marketing Campaign - Machine Learning Project

## 📋 Project Overview
This project predicts whether a bank client will subscribe to a term deposit based on direct marketing campaign data from a Portuguese banking institution.

## 🎯 Problem Statement
**Business Goal:** Optimize telemarketing campaigns by identifying clients most likely to subscribe to term deposits.

**ML Task:** Binary Classification (Yes/No subscription prediction)

## 📊 Dataset Information
- **Source:** Portuguese banking institution marketing campaigns
- **Records:** 4,521 samples
- **Features:** 16 input features + 1 target variable
- **Target Variable:** `y` (yes/no - term deposit subscription)

### Features:
| Feature | Description |
|---------|-------------|
| age | Client's age |
| job | Type of job |
| marital | Marital status |
| education | Education level |
| default | Credit in default? |
| balance | Average yearly balance |
| housing | Housing loan? |
| loan | Personal loan? |
| contact | Contact communication type |
| day | Last contact day of month |
| month | Last contact month |
| duration | Last contact duration (seconds) |
| campaign | Number of contacts this campaign |
| pdays | Days since last contact (-1 = not contacted) |
| previous | Previous campaign contacts |
| poutcome | Outcome of previous campaign |

## 🛠️ Project Structure
```
bank_ml_project/
│
├── bank.csv                          # Dataset
├── Bank_Marketing_ML_Project.ipynb   # Main Jupyter notebook (Tasks 1-6)
├── app.py                            # Flask application (Tasks 7-9)
├── requirements.txt                  # Python dependencies
├── Procfile                          # Deployment configuration (Task 10)
├── best_model.pkl                    # Trained model (generated)
├── scaler.pkl                        # Feature scaler (generated)
├── feature_names.pkl                 # Feature names (generated)
│
├── templates/
│   ├── index.html                    # Input form (Task 8)
│   └── result.html                   # Prediction result page
│
└── README.md                         # This file
```

## 📝 Tasks Completed

### Task 1: Problem Definition & Dataset Exploration
- Problem statement definition
- Dataset summary and statistics
- Initial observations and insights

### Task 2: Data Cleaning & Pre-processing
- Missing value handling
- Outlier detection and capping (IQR method)
- Categorical variable encoding (Label & One-Hot)
- Feature scaling (StandardScaler)
- Exploratory Data Analysis (EDA)

### Task 3: Model Creation
- **With Library:** Logistic Regression, Decision Tree, Random Forest
- **Without Library:** Custom Logistic Regression (Gradient Descent)

### Task 4: Model Evaluation
- Classification metrics (Accuracy, Precision, Recall, F1-Score, ROC-AUC)
- Confusion matrices
- Overfitting/Underfitting analysis

### Task 5: Advanced Model Training
- Gradient Boosting, AdaBoost, SVM, KNN, Naive Bayes
- 5-Fold Cross-Validation
- Hyperparameter Tuning (GridSearchCV)
- Model comparison

### Task 6: Visualization
- Performance comparison charts
- ROC & Precision-Recall curves
- Feature importance plots
- Metrics heatmap

### Task 7-8: Flask Project & Frontend
- Flask web application
- Bootstrap-based responsive UI
- Form for client data input

### Task 9: Backend
- Model prediction API
- Input preprocessing pipeline
- JSON API endpoint

### Task 10: Deployment Ready
- Procfile for Heroku/Railway deployment
- Requirements.txt for dependencies

## 🚀 How to Run

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run Jupyter Notebook (Train Model)
```bash
jupyter notebook Bank_Marketing_ML_Project.ipynb
```
Run all cells to train the model and generate `.pkl` files.

### Step 3: Run Flask Application
```bash
python app.py
```

### Step 4: Open Browser
Navigate to: `http://localhost:5000`

## 🌐 Deployment (Task 10)

### Option 1: Heroku
```bash
# Login to Heroku
heroku login

# Create app
heroku create bank-marketing-ml

# Deploy
git push heroku main
```

### Option 2: Railway
1. Connect GitHub repository to Railway
2. Railway auto-detects Procfile
3. Deploy automatically

### Option 3: Render
1. Create new Web Service on Render
2. Connect GitHub repository
3. Set build command: `pip install -r requirements.txt`
4. Set start command: `gunicorn app:app`

## 📈 Results Summary

| Model | Accuracy | F1-Score | ROC-AUC |
|-------|----------|----------|---------|
| Logistic Regression | ~89% | ~0.45 | ~0.89 |
| Decision Tree | ~88% | ~0.46 | ~0.75 |
| Random Forest | ~90% | ~0.50 | ~0.91 |
| Gradient Boosting | ~90% | ~0.51 | ~0.92 |
| **Tuned Random Forest** | **~91%** | **~0.52** | **~0.92** |

## 🔑 Key Insights
1. **Duration** is the most important feature - longer calls lead to higher conversion
2. **Previous campaign success** strongly predicts current success
3. **Students and retired** clients have higher subscription rates
4. **March, September, October** show better conversion rates
5. Dataset is **imbalanced** (~88% negative class)

## 👨‍💻 Author
AI/ML Course Project - Bank Marketing Campaign Prediction System

## 📄 License
This project is for educational purposes.
