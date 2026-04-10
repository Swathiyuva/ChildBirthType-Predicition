# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Childbirth Type Predictor - Multi-Model Comparison",
    page_icon="👶",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
        background-color: #f0f2f6;
    }
    .high-accuracy {
        background-color: #d4edda;
        border-left: 5px solid #28a745;
    }
    .medium-accuracy {
        background-color: #fff3cd;
        border-left: 5px solid #ffc107;
    }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# Feature engineering (must be identical to training)
# ------------------------------------------------------------------
def create_all_engineered_features(df):
    df_copy = df.copy()
    numeric_defaults = {
        'AGE': 30, 'HEIGHT': 1.65, 'WEIGHT': 65, 'BMI': 23.5,
        'GESTAGIONAL AGE': 39, 'PARITY': 1, 'NUMBER OF PREV CESAREAN': 0,
        'PREVIOUS TERM PREGNANCIES': 1, 'PREVIOUS PRETERM PREGNANCIES': 0,
        'MISCARRIAGES': 0, 'ALIVE NEW BORNS': 1, 'HOURS ROM BEFORE INDUCTION': 0,
        'HOURS OF RUPTURED MEMBRANES AT DELIVERY': 0, 'TEAR': 0,
        'KG INCREASED PREGNANCY': 12, 'CIGARRETTES PER DAY': 0, 'DAILY ALCOHOL INTAKE': 0
    }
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
    for col, val in numeric_defaults.items():
        if col not in df_copy.columns:
            df_copy[col] = val
    for col, val in categorical_defaults.items():
        if col not in df_copy.columns:
            df_copy[col] = val
    for col in numeric_defaults.keys():
        if col in df_copy.columns:
            df_copy[col] = pd.to_numeric(df_copy[col].replace('', np.nan), errors='coerce')
            df_copy[col] = df_copy[col].fillna(numeric_defaults[col])
    for col in categorical_defaults.keys():
        if col in df_copy.columns:
            df_copy[col] = df_copy[col].replace('', categorical_defaults[col]).fillna(categorical_defaults[col]).astype(str)
    # Engineered features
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
    df_copy = df_copy.replace([np.inf, -np.inf], 0)
    for col in df_copy.columns:
        if df_copy[col].dtype in ['float64', 'int64']:
            df_copy[col] = df_copy[col].fillna(0)
        else:
            df_copy[col] = df_copy[col].fillna('unknown')
    return df_copy

# Custom transformer class (required for loading the saved models)
from sklearn.base import BaseEstimator, TransformerMixin
class AdvancedFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        return create_all_engineered_features(X)

# ------------------------------------------------------------------
# Load all models and label encoder
# ------------------------------------------------------------------
@st.cache_resource
def load_models():
    model_files = {
        "Random Forest": "randomforest_model.pkl",
        "Gradient Boosting": "gradientboosting_model.pkl",
        "XGBoost": "xgboost_model.pkl",
        "LightGBM": "lightgbm_model.pkl",
        "CatBoost": "catboost_model.pkl"
    }
    models = {}
    for name, file in model_files.items():
        if os.path.exists(file):
            try:
                models[name] = joblib.load(file)
                # st.success(f"✅ Loaded {name}")
            except Exception as e:
                st.warning(f"Could not load {name}: {e}")
        else:
            st.warning(f"Model file {file} not found. Skipping {name}.")
    
    # Load label encoder
    if os.path.exists("label_encoder.pkl"):
        label_encoder = joblib.load("label_encoder.pkl")
    else:
        label_encoder = None
        st.error("label_encoder.pkl not found.")
    
    return models, label_encoder

# ------------------------------------------------------------------
# UI Pages
# ------------------------------------------------------------------
def home_page():
    st.markdown('<h1 class="main-header">👶 Childbirth Type Predictor</h1>', unsafe_allow_html=True)
    st.markdown("""
    ## Welcome to the Multi-Model Childbirth Prediction System
    
    This application uses **five different machine learning algorithms** to predict the type of childbirth:
    - 🌲 Random Forest
    - 📈 Gradient Boosting
    - ⚡ XGBoost
    - 💡 LightGBM
    - 🐱 CatBoost
    
    ### How it works
    1. **Single Prediction**: Enter patient details manually → see predictions from all five models side-by-side.
    2. **Batch Prediction**: Upload a CSV file → get predictions for all cases from all models.
    
    **Disclaimer**: For research and educational purposes only. Always consult medical professionals.
    """)

def single_prediction_page(models, label_encoder):
    st.subheader("🔮 Single Case Prediction")
    st.markdown("Fill in the patient details below. All five models will make a prediction, and you'll see a comparison.")
    
    # Input form
    with st.form("single_pred_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.slider("Age", 15, 50, 30)
            height = st.number_input("Height (m)", 1.4, 2.0, 1.65, 0.01)
            weight = st.number_input("Weight (kg)", 40, 120, 65)
            bmi = weight / (height**2) if height > 0 else 23.5
            st.metric("BMI", f"{bmi:.2f}")
        with col2:
            gestational_age = st.slider("Gestational Age (weeks)", 20, 44, 39)
            parity = st.slider("Parity", 0, 10, 1)
            prev_cesarean = st.selectbox("Previous Cesarean", ["f", "t"])
            num_prev_cesarean = st.slider("Number of Previous Cesareans", 0, 5, 0)
        with col3:
            obstetric_risk = st.selectbox("Obstetric Risk", ["low", "medium", "high"])
            smoking = st.selectbox("Smoking", ["f", "t"])
            induction = st.selectbox("Induction", ["f", "t"])
            couple_situation = st.selectbox("Couple Situation", ["with couple", "single"])
        
        submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)
    
    if submitted:
        # Build input DataFrame with all required columns
        input_data = {
            'AGE': age, 'HEIGHT': height, 'WEIGHT': weight, 'BMI': bmi,
            'GESTAGIONAL AGE': gestational_age, 'PARITY': parity,
            'PREVIOUS CESAREAN': prev_cesarean, 'NUMBER OF PREV CESAREAN': num_prev_cesarean,
            'OBSTETRIC RISK': obstetric_risk, 'SMOKING': smoking, 'INDUCTION': induction,
            'COUPLE SITUATION': couple_situation,
            # Add all other columns with safe defaults
            'COUNTRY OF ORIGYN': 'SPAIN', 'MATERNAL EDUCATION': 'secondary',
            'START ANTENATAL CARRE': '1st trimester', 'SUBSTANCE ABUSE': 'f',
            'ALCOHOL': 'f', 'ART': 'f', 'ART MODE': 'none', 'AMNIOCENTESIS': 'f',
            'COMORBIDITY': 'f', 'PREINDUCTION': 'f', 'ANESTHESIA': 'f',
            'CARDIOTOCOGRAPHY': 'continuous', 'EPISIOTOMY': 'f', 'MEDICAL INDICATION': 'none',
            'EMERGENCY CESAREAN SECTION': 'no', 'PROGRAMMED CESAREAN SECTION': 'no',
            'CIGARRETTES PER DAY': 0, 'DAILY ALCOHOL INTAKE': 0, 'KG INCREASED PREGNANCY': 12,
            'PREVIOUS TERM PREGNANCIES': 1, 'PREVIOUS PRETERM PREGNANCIES': 0,
            'MISCARRIAGES': 0, 'ALIVE NEW BORNS': 1, 'HOURS ROM BEFORE INDUCTION': 0,
            'HOURS OF RUPTURED MEMBRANES AT DELIVERY': 0, 'TEAR': 0
        }
        input_df = pd.DataFrame([input_data])
        
        # Get predictions from all models
        results = []
        for name, model in models.items():
            try:
                pred_encoded = model.predict(input_df)[0]
                pred_label = label_encoder.inverse_transform([pred_encoded])[0]
                proba = model.predict_proba(input_df)[0]
                confidence = max(proba)
                results.append({
                    "Algorithm": name,
                    "Prediction": pred_label,
                    "Confidence": f"{confidence:.2%}",
                    "Confidence_Value": confidence
                })
            except Exception as e:
                results.append({"Algorithm": name, "Prediction": "Error", "Confidence": str(e), "Confidence_Value": 0})
        
        # Display comparison table
        st.subheader("📊 Model Comparison")
        results_df = pd.DataFrame(results)
        st.dataframe(results_df[["Algorithm", "Prediction", "Confidence"]], use_container_width=True)
        
        # Bar chart of confidence
        fig = px.bar(results_df, x="Algorithm", y="Confidence_Value", text="Confidence",
                     title="Prediction Confidence by Algorithm",
                     color="Confidence_Value", color_continuous_scale="Blues",
                     labels={"Confidence_Value": "Confidence"})
        fig.update_traces(texttemplate='%{text}', textposition='outside')
        fig.update_layout(yaxis_tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
        
        # Majority vote / ensemble
        predictions = results_df["Prediction"].tolist()
        if "Error" not in predictions:
            majority = max(set(predictions), key=predictions.count)
            st.success(f"🔍 **Ensemble (Majority Vote)**: {majority}")
            agreement = predictions.count(majority) / len(predictions)
            st.info(f"Model agreement: {agreement:.0%} of models predict {majority}")

def batch_prediction_page(models, label_encoder):
    st.subheader("📁 Batch Prediction")
    st.markdown("Upload a CSV file with patient data. The file should contain the same columns as the training data (or at least the required features). Missing columns will be filled with defaults.")
    
    uploaded_file = st.file_uploader("Choose CSV file", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.write(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns.")
        st.dataframe(df.head(3))
        
        if st.button("Predict All Cases", type="primary", use_container_width=True):
            # Process each row
            all_results = []
            progress_bar = st.progress(0)
            for idx, row in df.iterrows():
                input_df = pd.DataFrame([row.to_dict()])
                row_result = {"Row": idx}
                for name, model in models.items():
                    try:
                        pred_encoded = model.predict(input_df)[0]
                        pred_label = label_encoder.inverse_transform([pred_encoded])[0]
                        row_result[name] = pred_label
                    except:
                        row_result[name] = "Error"
                all_results.append(row_result)
                progress_bar.progress((idx + 1) / len(df))
            
            result_df = pd.DataFrame(all_results)
            st.subheader("Prediction Results")
            st.dataframe(result_df, use_container_width=True)
            
            csv = result_df.to_csv(index=False)
            st.download_button("📥 Download Predictions (CSV)", csv, "batch_predictions.csv", "text/csv")

def about_page():
    st.subheader("ℹ️ About")
    st.markdown("""
    **Childbirth Type Predictor – Multi-Model Comparison**
    
    ### Models Used
    - **Random Forest**: Ensemble of decision trees.
    - **Gradient Boosting**: Sequential boosting of weak learners.
    - **XGBoost**: Optimized gradient boosting.
    - **LightGBM**: Lightweight gradient boosting framework.
    - **CatBoost**: Gradient boosting with categorical feature support.
    
    ### Pipeline
    Each model uses the same preprocessing:
    1. Feature engineering (risk score, delivery pattern, interactions)
    2. Scaling of numeric features
    3. One-hot encoding of categorical features
    4. SMOTE for class balancing
    5. Classifier training
    
    ### Performance    
    **Disclaimer**: This tool is for research and educational purposes. Not a substitute for professional medical advice.
    """)

# ------------------------------------------------------------------
# Main App
# ------------------------------------------------------------------
def main():
    st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3079/3079165.png", width=80)
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["🏠 Home", "🔮 Single Prediction", "📁 Batch Prediction", "ℹ️ About"])
    
    # Load models and label encoder
    with st.spinner("Loading models..."):
        models, label_encoder = load_models()
    
    if not models or label_encoder is None:
        st.error("Failed to load models. Please run model.py first to generate the model files.")
        return
    
    st.sidebar.success(f"✅ {len(models)} models loaded")
    
    if page == "🏠 Home":
        home_page()
    elif page == "🔮 Single Prediction":
        single_prediction_page(models, label_encoder)
    elif page == "📁 Batch Prediction":
        batch_prediction_page(models, label_encoder)
    elif page == "ℹ️ About":
        about_page()

if __name__ == "__main__":
    main()