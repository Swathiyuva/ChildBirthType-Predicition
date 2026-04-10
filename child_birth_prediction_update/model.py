# model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb
import lightgbm as lgb
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# ------------------------------
# 1. Optional: CatBoost (if available)
# ------------------------------
try:
    from catboost import CatBoostClassifier
    CATBOOST_AVAILABLE = True
    print("CatBoost is available.")
except ImportError:
    CATBOOST_AVAILABLE = False
    print("CatBoost not installed. Skipping CatBoost.")

# ------------------------------
# 2. Feature engineering function (exactly as used in the app)
# ------------------------------
def create_all_engineered_features(df):
    """Creates all engineered features. Must be identical to the app's version."""
    df_copy = df.copy()
    
    # Default numeric values
    numeric_defaults = {
        'AGE': 30, 'HEIGHT': 1.65, 'WEIGHT': 65, 'BMI': 23.5,
        'GESTAGIONAL AGE': 39, 'PARITY': 1, 'NUMBER OF PREV CESAREAN': 0,
        'PREVIOUS TERM PREGNANCIES': 1, 'PREVIOUS PRETERM PREGNANCIES': 0,
        'MISCARRIAGES': 0, 'ALIVE NEW BORNS': 1, 'HOURS ROM BEFORE INDUCTION': 0,
        'HOURS OF RUPTURED MEMBRANES AT DELIVERY': 0, 'TEAR': 0,
        'KG INCREASED PREGNANCY': 12, 'CIGARRETTES PER DAY': 0, 'DAILY ALCOHOL INTAKE': 0
    }
    # Default categorical values
    categorical_defaults = {
        'COUPLE SITUATION': 'with couple', 'COUNTRY OF ORIGYN': 'SPAIN',
        'MATERNAL EDUCATION': 'secondary', 'START ANTENATAL CARRE': '1st trimester',
        'SUBSTANCE ABUSE': 'f', 'SMOKING': 'f', 'ALCOHOL': 'f', 'ART': 'f',
        'ART MODE': 'none', 'AMNIOCENTESIS': 'f', 'PREVIOUS CESAREAN': 'f',
        'COMORBIDITY': 'f', 'OBSTETRIC RISK': 'low', 'PREINDUCTION': 'f',
        'INDUCTION': 'f', 'ANESTHESIA': 'f', 'CARDIOTOCOGRAPHY': 'continuous',
        'EPISIOTOMY': 'f', 'MEDICAL INDICATION': 'none', 'EMERGENCY CESAREAN SECTION': 'no',
        'PROGRAMMED CESAREAN SECTION': 'no'
    }
    
    # Add missing columns with defaults
    for col, val in numeric_defaults.items():
        if col not in df_copy.columns:
            df_copy[col] = val
    for col, val in categorical_defaults.items():
        if col not in df_copy.columns:
            df_copy[col] = val
    
    # Clean numeric columns
    for col in numeric_defaults.keys():
        if col in df_copy.columns:
            df_copy[col] = pd.to_numeric(df_copy[col].replace('', np.nan), errors='coerce')
            df_copy[col] = df_copy[col].fillna(numeric_defaults[col])
    
    # Clean categorical columns
    for col in categorical_defaults.keys():
        if col in df_copy.columns:
            df_copy[col] = df_copy[col].replace('', categorical_defaults[col]).fillna(categorical_defaults[col]).astype(str)
    
    # ---- Engineered features ----
    df_copy['BMI_WEIGHT_RATIO'] = df_copy['BMI'] / (df_copy['WEIGHT'] + 1e-5)
    df_copy['HEIGHT_WEIGHT_INTERACTION'] = df_copy['HEIGHT'] * df_copy['WEIGHT']
    df_copy['BMI_AGE_INTERACTION'] = df_copy['BMI'] * df_copy['AGE']
    
    pregnancy_cols = ['PREVIOUS TERM PREGNANCIES', 'PREVIOUS PRETERM PREGNANCIES', 'MISCARRIAGES']
    df_copy['TOTAL_PREGNANCIES'] = df_copy[pregnancy_cols].sum(axis=1)
    df_copy['SUCCESSFUL_PREGNANCY_RATIO'] = df_copy['ALIVE NEW BORNS'] / (df_copy['TOTAL_PREGNANCIES'] + 1)
    
    # Risk score
    df_copy['RISK_SCORE'] = 0
    age_risk = np.where(df_copy['AGE'] > 40, 25, np.where(df_copy['AGE'] > 35, 20, np.where(df_copy['AGE'] < 20, 15, 5)))
    df_copy['RISK_SCORE'] += age_risk
    bmi_risk = np.where(df_copy['BMI'] > 35, 25, np.where(df_copy['BMI'] > 30, 20, np.where(df_copy['BMI'] < 18.5, 15, 5)))
    df_copy['RISK_SCORE'] += bmi_risk
    df_copy['RISK_SCORE'] += df_copy['NUMBER OF PREV CESAREAN'] * 15
    risk_mapping = {'high': 30, 'medium': 15, 'low': 5}
    df_copy['RISK_SCORE'] += df_copy['OBSTETRIC RISK'].map(risk_mapping).fillna(5)
    df_copy['RISK_SCORE'] += df_copy['COMORBIDITY'].map({'t': 20, 'f': 0}).fillna(0)
    for col in ['SUBSTANCE ABUSE', 'SMOKING', 'ALCOHOL']:
        df_copy['RISK_SCORE'] += df_copy[col].map({'t': 10, 'f': 0}).fillna(0)
    df_copy['RISK_SCORE'] += np.where(df_copy['GESTAGIONAL AGE'] < 37, 15, np.where(df_copy['GESTAGIONAL AGE'] > 41, 10, 0))
    df_copy['RISK_SCORE'] += np.where(df_copy['PARITY'] == 0, 10, 0)
    df_copy['RISK_SCORE'] = np.clip(df_copy['RISK_SCORE'], 0, 150)
    
    # Delivery pattern
    df_copy['DELIVERY_PATTERN'] = 'normal_vaginal'
    conditions = [
        (df_copy['RISK_SCORE'] > 70) | (df_copy['NUMBER OF PREV CESAREAN'] >= 2) | ((df_copy['AGE'] > 40) & (df_copy['COMORBIDITY'].isin(['t','True','true','1']))),
        ((df_copy['RISK_SCORE'] > 50) & (df_copy['RISK_SCORE'] <= 70)) | ((df_copy['OBSTETRIC RISK'].isin(['high','High','HIGH'])) & (df_copy['GESTAGIONAL AGE'] >= 37)),
        (df_copy['GESTAGIONAL AGE'] < 38) & (df_copy['PARITY'] == 0),
        ((df_copy['GESTAGIONAL AGE'] >= 39) & (df_copy['PARITY'] == 0)) | ((df_copy['OBSTETRIC RISK'].isin(['medium','Medium','MEDIUM'])) & (df_copy['RISK_SCORE'] > 30))
    ]
    patterns = ['planned_surgical', 'emergency_surgical', 'breech_complication', 'instrumental_delivery']
    for cond, pat in zip(conditions, patterns):
        mask = cond & (df_copy['DELIVERY_PATTERN'] == 'normal_vaginal')
        df_copy.loc[mask, 'DELIVERY_PATTERN'] = pat
    
    df_copy['AGE_PARITY_INTERACTION'] = df_copy['AGE'] * df_copy['PARITY']
    df_copy['GESTATIONAL_BMI_INTERACTION'] = df_copy['GESTAGIONAL AGE'] * df_copy['BMI']
    df_copy['PREVIOUS_SUCCESS_RATE'] = df_copy['ALIVE NEW BORNS'] / (df_copy['PARITY'] + 1e-5)
    df_copy['RISK_CATEGORY'] = np.where(df_copy['RISK_SCORE'] > 70, 'very_high',
                                        np.where(df_copy['RISK_SCORE'] > 50, 'high',
                                                np.where(df_copy['RISK_SCORE'] > 30, 'medium', 'low')))
    # Clean infinite values and NaNs
    df_copy = df_copy.replace([np.inf, -np.inf], 0)
    for col in df_copy.columns:
        if df_copy[col].dtype in ['float64', 'int64']:
            df_copy[col] = df_copy[col].fillna(0)
        else:
            df_copy[col] = df_copy[col].fillna('unknown')
    return df_copy

# Custom transformer for scikit-learn pipeline
from sklearn.base import BaseEstimator, TransformerMixin
class AdvancedFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        return create_all_engineered_features(X)

# ------------------------------
# 3. Load dataset
# ------------------------------
data_path = "cbdnew.csv"
if not os.path.exists(data_path):
    raise FileNotFoundError(f"Dataset not found at {data_path}. Please ensure 'cbdnew.csv' is in the current directory.")

df = pd.read_csv(data_path)
print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

target_col = 'TYPE OF BIRTH'
X_raw = df.drop(columns=[target_col])
y_raw = df[target_col]

# Encode target
le = LabelEncoder()
y_encoded = le.fit_transform(y_raw)
print("Target classes:", dict(zip(le.classes_, le.transform(le.classes_))))

# Train/test split
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y_encoded, test_size=0.15, random_state=42, stratify=y_encoded
)
print(f"Train size: {X_train_raw.shape[0]}, Test size: {X_test_raw.shape[0]}")

# Determine numeric/categorical columns after feature engineering
X_train_eng = create_all_engineered_features(X_train_raw)
numeric_cols = X_train_eng.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = X_train_eng.select_dtypes(include=['object']).columns.tolist()
print(f"Numeric features after engineering: {len(numeric_cols)}")
print(f"Categorical features after engineering: {len(categorical_cols)}")

# Preprocessor
preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numeric_cols),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
])

# ------------------------------
# 4. Define models
# ------------------------------
models_config = {
    "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1),
    "GradientBoosting": GradientBoostingClassifier(n_estimators=300, learning_rate=0.1, max_depth=4, random_state=42),
    "XGBoost": xgb.XGBClassifier(n_estimators=500, learning_rate=0.1, max_depth=6, random_state=42, eval_metric='mlogloss'),
    "LightGBM": lgb.LGBMClassifier(n_estimators=500, learning_rate=0.1, max_depth=6, random_state=42, verbose=-1)
}
if CATBOOST_AVAILABLE:
    models_config["CatBoost"] = CatBoostClassifier(iterations=500, learning_rate=0.1, depth=6, random_state=42, verbose=0)

# ------------------------------
# 5. Train and save each model
# ------------------------------
for name, model in models_config.items():
    print(f"\n{'='*50}")
    print(f"Training {name}...")
    
    pipeline = ImbPipeline([
        ('feat_eng', AdvancedFeatureEngineer()),
        ('preprocessor', preprocessor),
        ('smote', SMOTE(random_state=42)),
        ('classifier', model)
    ])
    
    pipeline.fit(X_train_raw, y_train)
    
    # Evaluate on test set
    y_pred = pipeline.predict(X_test_raw)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    print(f"{name} - Test Accuracy: {acc:.4f}, Weighted F1: {f1:.4f}")
    
    # Save model
    filename = f"{name.lower()}_model.pkl"
    joblib.dump(pipeline, filename)
    print(f"Model saved as: {os.path.abspath(filename)}")

# Save label encoder
joblib.dump(le, "label_encoder.pkl")
print(f"\nLabel encoder saved as: {os.path.abspath('label_encoder.pkl')}")

print("\n✅ All models and label encoder have been successfully created.")