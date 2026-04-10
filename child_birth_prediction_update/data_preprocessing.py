# data_preprocessing.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from config import DATA_PATH, TARGET, RANDOM_STATE, TEST_SIZE

def load_data():
    """Load raw dataset."""
    df = pd.read_csv(DATA_PATH, encoding='utf-8', low_memory=False)
    return df

def clean_data(df):
    """Basic cleaning: strip spaces, handle inconsistent values."""
    # Strip whitespace from object columns
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].astype(str).str.strip()
    # Convert boolean-like columns to consistent format (optional)
    # Example: map 'f'/'t' to 0/1 if needed later
    return df

def engineer_features(df):
    """Create new features if needed."""
    # Example: BMI categories
    # df['BMI_CAT'] = pd.cut(df['BMI'], bins=[0,18.5,25,30,100], labels=['underweight','normal','overweight','obese'])
    return df

def split_data(df):
    """Split data into train/test sets."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    # Encode target
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_enc
    )
    return X_train, X_test, y_train, y_test, le

if __name__ == "__main__":
    df = load_data()
    df = clean_data(df)
    df = engineer_features(df)
    X_train, X_test, y_train, y_test, le = split_data(df)
    print("Data ready.")