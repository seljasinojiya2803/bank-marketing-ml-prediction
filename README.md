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
├── bank.csv                          
├── Bank_Marketing_ML_Project.ipynb   
├── app.py                            
├── requirements.txt                  
├── Procfile                          
├── vercel.json                       
├── best_model.pkl                    
├── scaler.pkl                        
├── feature_names.pkl                 
│
├── templates/
│   ├── home.html                     
│   ├── about.html                    
│   ├── predict.html                  
│   └── result.html                   
│
└── README.md                         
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
- Flask web application with multiple pages
- Modern dark/light theme with toggle
- Responsive UI with gradient animations
- Home, About, Predict, and Result pages

### Task 9: Backend
- Model prediction API
- Input preprocessing pipeline
- JSON API endpoint

### Task 10: Deployment Ready
- vercel.json for Vercel deployment
- Procfile for Heroku/Railway deployment
- requirements.txt for dependencies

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

### Option 1: Vercel (Recommended)
1. Push code to GitHub
2. Go to [vercel.com](https://vercel.com) and sign in with GitHub
3. Import the repository
4. Deploy automatically

### Option 2: Heroku
```bash
heroku login
heroku create bank-marketing-ml
git push heroku main
```

### Option 3: Railway
1. Connect GitHub repository to Railway
2. Railway auto-detects Procfile
3. Deploy automatically

### Option 4: Render
1. Create new Web Service on Render
2. Connect GitHub repository
3. Set build command: `pip install -r requirements.txt`
4. Set start command: `gunicorn app:app`

## 📈 Results Summary

| Model | Accuracy | ROC-AUC |
|-------|----------|---------|
| Logistic Regression | 89.0% | 0.89 |
| Decision Tree | 87.8% | 0.75 |
| Random Forest | 89.3% | 0.90 |
| Gradient Boosting | 89.6% | 0.92 |
| **Tuned Random Forest** | **89.5%** | **0.89** |

## 🔑 Key Insights
1. **Duration** is the most important feature - longer calls lead to higher conversion
2. **Previous campaign success** strongly predicts current success
3. **Students and retired** clients have higher subscription rates
4. **March, September, October** show better conversion rates
5. Dataset is **imbalanced** (~88% negative class)

## 👨‍💻 Author
Darshan University - AI/ML Course Project

## 📄 License
This project is for educational purposes.
