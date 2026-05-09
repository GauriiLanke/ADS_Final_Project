import os
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, mean_absolute_error
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import lightgbm as lgb
import joblib

# Setup Directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = BASE_DIR
MODELS_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(MODELS_DIR, exist_ok=True)

if __name__ == '__main__':
    print("=== AeroX Intelligence System: Core Model Trainer ===")
    print("Loading flight metrics...")

    data_path = os.path.join(DATA_DIR, 'flight_data_2024_sample.csv')
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Please ensure the CSV files are present.")

    df = pd.read_csv(data_path)

    print("Performing rigorous Data Cleaning and Feature Generation...")
    df = df.dropna(subset=['arr_delay', 'weather_delay', 'nas_delay', 'carrier_delay', 'late_aircraft_delay'])
    df['is_delayed'] = (df['arr_delay'] >= 15).astype(int)

    df['dep_hour'] = df['crs_dep_time'] // 100
    df['dep_hour'] = df['dep_hour'].apply(lambda x: 0 if x >= 24 else x)

    # Base Features - Real Data Logic
    features = ['month', 'day_of_week', 'dep_hour', 'distance', 'op_unique_carrier', 'origin', 'dest']
    target_class = 'is_delayed'
    target_reg = 'arr_delay'

    X_raw = df[features].copy()
    y_class = df[target_class].copy()
    y_reg = df[target_reg].copy()

    # Encoding Categorical Variables (Save mapping reliably)
    print("Applying Statistical Encoders...")
    categorical_cols = ['op_unique_carrier', 'origin', 'dest']
    encoders = {}

    for col in categorical_cols:
        lbl_enc = LabelEncoder()
        X_raw[col] = lbl_enc.fit_transform(X_raw[col].astype(str))
        encoders[col] = lbl_enc

    joblib.dump(encoders, os.path.join(MODELS_DIR, 'encoders.pkl'))

    # Feature Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    joblib.dump(scaler, os.path.join(MODELS_DIR, 'scaler.pkl'))

    # Save feature list for app.py
    joblib.dump(features, os.path.join(MODELS_DIR, 'features_list.pkl'))

    # Train/Test Split
    X_train, X_test, y_train_c, y_test_c = train_test_split(X_scaled, y_class, test_size=0.2, random_state=42, stratify=y_class)
    _, _, y_train_r, y_test_r = train_test_split(X_scaled, y_reg, test_size=0.2, random_state=42)

    print("Executing SMOTE Synthetic Minority Balancing (Classification)...")
    try:
        smote = SMOTE(random_state=42)
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train_c)
    except Exception as e:
        print(f"SMOTE constraints met. Fallback to normal. Error: {e}")
        X_train_res, y_train_res = X_train, y_train_c

    # --- 1. CLASSIFICATION ENSEMBLE --- //
    print("\n[PHASE 1] Initializing Classification GridSearch (XGBoost vs LightGBM)...")

    params_xgb = {'n_estimators': [100, 200], 'max_depth': [5, 7], 'learning_rate': [0.05, 0.1]}
    xgb_clf = RandomizedSearchCV(xgb.XGBClassifier(random_state=42, eval_metric='logloss'), params_xgb, cv=3, n_iter=3, n_jobs=-1)

    params_lgb = {'n_estimators': [100, 200], 'max_depth': [5, 10], 'learning_rate': [0.05, 0.1]}
    lgb_clf = RandomizedSearchCV(lgb.LGBMClassifier(random_state=42), params_lgb, cv=3, n_iter=3, n_jobs=-1)

    models = {'XGBoost': xgb_clf, 'LightGBM': lgb_clf}
    best_clf = None
    best_score = 0
    best_model_name = ""

    for name, model in models.items():
        model.fit(X_train_res, y_train_res)
        best_estimator = model.best_estimator_ if hasattr(model, 'best_estimator_') else model

        y_prob = best_estimator.predict_proba(X_test)[:, 1]
        roc = roc_auc_score(y_test_c, y_prob)
        acc = accuracy_score(y_test_c, best_estimator.predict(X_test))
        print(f"{name} -> ROC-AUC: {roc:.4f} | Accuracy: {acc:.4f}")

        if roc > best_score:
            best_score = roc
            best_clf = best_estimator
            best_model_name = name

    print(f"*** Selected Elite Classifier: {best_model_name} ***")
    joblib.dump(best_clf, os.path.join(MODELS_DIR, 'best_model.pkl'))

    # Save Feature Importances globally
    if hasattr(best_clf, 'feature_importances_'):
        importances = best_clf.feature_importances_
        feat_imp = pd.DataFrame({'Feature': features, 'Importance': importances}).sort_values(by='Importance', ascending=False)
        joblib.dump(feat_imp.to_dict('records'), os.path.join(MODELS_DIR, 'feature_importance.pkl'))


    # --- 2. REGRESSION ENSEMBLE FOR IMPACT MINUTES --- //
    print("\n[PHASE 2] Initializing Regressor (Delay Minutes Estimator)...")
    xgb_reg = xgb.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)
    xgb_reg.fit(X_train, y_train_r)

    y_pred_reg = xgb_reg.predict(X_test)
    mae = mean_absolute_error(y_test_r, y_pred_reg)
    print(f"XGBRegressor -> Mean Absolute Error: {mae:.2f} mins")

    joblib.dump(xgb_reg, os.path.join(MODELS_DIR, 'delay_regressor.pkl'))

    # --- 3. RISK MATRIX & OPERATIONAL INSIGHTS --- //
    print("\n[PHASE 3] Compiling Historical Risk Matrix & Causes...")
    # Sum of all delay causes for breakdown charts
    delay_causes = {
        'Weather': df['weather_delay'].sum(),
        'NAS (Congestion)': df['nas_delay'].sum(),
        'Carrier': df['carrier_delay'].sum(),
        'Late Aircraft': df['late_aircraft_delay'].sum()
    }
    joblib.dump(delay_causes, os.path.join(MODELS_DIR, 'delay_causes.pkl'))

    risk_matrix = {
        'weather_risk': df.groupby('origin')['weather_delay'].mean().to_dict(),
        'nas_risk': df.groupby('origin')['nas_delay'].mean().to_dict(),
        'airline_risk': df.groupby('op_unique_carrier')['late_aircraft_delay'].mean().to_dict(),
        'airport_scorecard': df.groupby('origin')['arr_delay'].mean().to_dict(),
        'overall_delay_rate': df['is_delayed'].mean(),
        'avg_delay_mins': df[df['arr_delay'] > 0]['arr_delay'].mean()
    }
    joblib.dump(risk_matrix, os.path.join(MODELS_DIR, 'risk_matrix.pkl'))

    print("\n[SUCCESS] AI Pipeline completely optimized and locked for deployment.")
