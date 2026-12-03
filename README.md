# Datheon Machine Learning & Data Science Internship

## Task 1: Multi-Class Benchmark Classification (Iris)
- Dataset: Iris (150 samples, 3 classes)
- Steps: EDA with pairplot, StandardScaler, 80/20 stratified split
- Models: Logistic Regression, Decision Tree
- Metrics: accuracy, precision, recall, F1, confusion matrix
- Tools: Python, Pandas, scikit-learn, Seaborn, Matplotlib

  ## Task 2: Real Estate Housing Price Prediction
- Dataset: California Housing
- Steps: correlation analysis, feature engineering (RoomsPerPerson, BedroomRatio), StandardScaler, 80/20 split
- Models: Ridge and Lasso regression
- Metrics: MAE, RMSE, R², coefficient comparison, residual analysis
- Tools: Python, Pandas, scikit-learn, Seaborn, Matplotlib

# task 3- Predictive Customer Churn Classifier (Random Forest & XGBoost)

This notebook builds and evaluates ensemble machine learning models to predict customer churn on the Telco Customer Churn dataset while addressing class imbalance and evaluating ranking performance via ROC-AUC[cite: 94, 97].

## Workflow & Methodology
- **Data Cleaning & Preprocessing:** Converts `TotalCharges` to numeric, handles missing values via imputation, encodes the `Churn` target, drops `customerID`, scales numeric features, and one-hot encodes categorical features[cite: 94, 97].
- **Class Imbalance Handling:** Applies SMOTE inside `imbalanced-learn` pipelines (`ImbPipeline`) alongside stratified train/test splitting and stratified 5-fold cross-validation[cite: 94].
- **Models & Evaluation:** Trains `RandomForestClassifier` and `XGBClassifier` models and evaluates performance using cross-validation and test ROC-AUC, classification reports, ROC curves, confusion matrices, and top 10 feature importance charts[cite: 94].

## Deliverables Included
- ROC-AUC curve comparing Random Forest and XGBoost against a random baseline[cite: 94]
- Confusion matrices for both models on the test set[cite: 94]
- Top 10 most influential features bar charts for Random Forest and XGBoost[cite: 94]

# task 4: NLP Sentiment Classification on Customer Reviews (TF-IDF)

This notebook builds an NLP text classification pipeline to classify customer review sentiment using TF-IDF features and linear/probabilistic classifiers.

## Workflow & Methodology
- **Text Preprocessing:** Cleans raw review text (`review_text`), normalizes casing and punctuation, and prepares `sentiment` labels.
- **Feature Extraction:** Converts text into numerical unigram/bigram vectors using `TfidfVectorizer`.
- **Modeling & Evaluation:** Trains `MultinomialNB` and `LogisticRegression` models and evaluates predictions using accuracy and classification reports.
- **Inference Helper:** Provides `predict_sentiment()` to score custom input phrases.

## Setup & Usage
Install required libraries:
```bash
pip install pandas numpy scikit-learn nltk
