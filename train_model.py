"""
Laptop Price Predictor - Model Training Script
Optimized version using Random Forest with better hyperparameters
"""

import numpy as np
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess_data(filepath='laptop_data.csv'):
    """Load and preprocess the laptop data"""
    df = pd.read_csv(filepath)
    
    # Drop unnamed column
    if 'Unnamed: 0' in df.columns:
        df.drop(columns=['Unnamed: 0'], inplace=True)
    
    # Clean Ram and Weight columns
    df['Ram'] = df['Ram'].str.replace('GB', '').astype('int32')
    df['Weight'] = df['Weight'].str.replace('kg', '').astype('float32')
    
    # Extract Touchscreen feature
    df['Touchscreen'] = df['ScreenResolution'].apply(lambda x: 1 if 'Touchscreen' in x else 0)
    
    # Extract IPS feature
    df['Ips'] = df['ScreenResolution'].apply(lambda x: 1 if 'IPS' in x else 0)
    
    # Extract resolution
    new = df['ScreenResolution'].str.split('x', n=1, expand=True)
    df['X_res'] = new[0].str.replace(',', '').str.findall(r'(\d+\.?\d+)').apply(lambda x: x[0])
    df['Y_res'] = new[1]
    df['X_res'] = df['X_res'].astype('int')
    df['Y_res'] = df['Y_res'].astype('int')
    
    # Calculate PPI (Pixels Per Inch)
    df['ppi'] = (((df['X_res']**2) + (df['Y_res']**2))**0.5 / df['Inches']).astype('float')
    
    # Drop screen-related columns
    df.drop(columns=['ScreenResolution', 'Inches', 'X_res', 'Y_res'], inplace=True)
    
    # Extract CPU brand
    df['Cpu Name'] = df['Cpu'].apply(lambda x: " ".join(x.split()[0:3]))
    
    def fetch_processor(text):
        if text in ['Intel Core i7', 'Intel Core i5', 'Intel Core i3']:
            return text
        elif text.split()[0] == 'Intel':
            return 'Other Intel Processor'
        else:
            return 'AMD Processor'
    
    df['Cpu brand'] = df['Cpu Name'].apply(fetch_processor)
    df.drop(columns=['Cpu', 'Cpu Name'], inplace=True)
    
    # Process Memory
    df['Memory'] = df['Memory'].astype(str).replace('\.0', '', regex=True)
    df["Memory"] = df["Memory"].str.replace('GB', '')
    df["Memory"] = df["Memory"].str.replace('TB', '000')
    new = df["Memory"].str.split("+", n=1, expand=True)
    
    df["first"] = new[0].str.strip()
    df["second"] = new[1]
    
    df["Layer1HDD"] = df["first"].apply(lambda x: 1 if "HDD" in x else 0)
    df["Layer1SSD"] = df["first"].apply(lambda x: 1 if "SSD" in x else 0)
    df["Layer1Hybrid"] = df["first"].apply(lambda x: 1 if "Hybrid" in x else 0)
    df["Layer1Flash_Storage"] = df["first"].apply(lambda x: 1 if "Flash Storage" in x else 0)
    
    df['first'] = df['first'].str.replace(r'\D', '', regex=True)
    df["second"] = df["second"].fillna("0")
    df["second"] = df["second"].astype(str)
    
    df["Layer2HDD"] = df["second"].apply(lambda x: 1 if "HDD" in str(x) else 0)
    df["Layer2SSD"] = df["second"].apply(lambda x: 1 if "SSD" in str(x) else 0)
    df["Layer2Hybrid"] = df["second"].apply(lambda x: 1 if "Hybrid" in str(x) else 0)
    df["Layer2Flash_Storage"] = df["second"].apply(lambda x: 1 if "Flash Storage" in str(x) else 0)
    
    df['second'] = df['second'].str.replace(r'\D', '', regex=True)
    
    df["first"] = df["first"].astype(int)
    df["second"] = df["second"].astype(int)
    
    df["HDD"] = (df["first"] * df["Layer1HDD"] + df["second"] * df["Layer2HDD"])
    df["SSD"] = (df["first"] * df["Layer1SSD"] + df["second"] * df["Layer2SSD"])
    df["Hybrid"] = (df["first"] * df["Layer1Hybrid"] + df["second"] * df["Layer2Hybrid"])
    df["Flash_Storage"] = (df["first"] * df["Layer1Flash_Storage"] + df["second"] * df["Layer2Flash_Storage"])
    
    df.drop(columns=['first', 'second', 'Layer1HDD', 'Layer1SSD', 'Layer1Hybrid',
                     'Layer1Flash_Storage', 'Layer2HDD', 'Layer2SSD', 'Layer2Hybrid',
                     'Layer2Flash_Storage', 'Memory', 'Hybrid', 'Flash_Storage'], inplace=True)
    
    # Extract GPU brand
    df['Gpu brand'] = df['Gpu'].apply(lambda x: x.split()[0])
    df = df[df['Gpu brand'] != 'ARM']
    df.drop(columns=['Gpu'], inplace=True)
    
    # Categorize OS
    def cat_os(inp):
        if inp in ['Windows 10', 'Windows 7', 'Windows 10 S']:
            return 'Windows'
        elif inp in ['macOS', 'Mac OS X']:
            return 'Mac'
        else:
            return 'Others/No OS/Linux'
    
    df['os'] = df['OpSys'].apply(cat_os)
    df.drop(columns=['OpSys'], inplace=True)
    
    return df

def train_model(df):
    """Train the optimized Random Forest model"""
    X = df.drop(columns=['Price'])
    y = np.log(df['Price'])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=2)
    
    # Column transformer for one-hot encoding categorical features
    # Columns: Company(0), TypeName(1), Cpu brand(7), Gpu brand(10), os(11)
    step1 = ColumnTransformer(transformers=[
        ('col_tnf', OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore'), 
         [0, 1, 7, 10, 11])
    ], remainder='passthrough')
    
    # Optimized Random Forest - best performing model
    step2 = RandomForestRegressor(
        n_estimators=500,
        random_state=42,
        max_samples=0.7,
        max_features=0.8,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        n_jobs=-1
    )
    
    pipe = Pipeline([
        ('step1', step1),
        ('step2', step2)
    ])
    
    # Train the model
    pipe.fit(X_train, y_train)
    
    # Evaluate
    y_pred = pipe.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    # Cross-validation score
    cv_scores = cross_val_score(pipe, X, y, cv=5, scoring='r2')
    
    print("=" * 50)
    print("MODEL TRAINING RESULTS")
    print("=" * 50)
    print(f"R² Score (Test Set): {r2:.4f}")
    print(f"MAE (Test Set): {mae:.4f}")
    print(f"Cross-Validation R² Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    print("=" * 50)
    
    return pipe, X

def save_model(pipe, df, model_path='pipe.pkl', df_path='df.pkl'):
    """Save the trained model and processed dataframe"""
    pickle.dump(pipe, open(model_path, 'wb'))
    pickle.dump(df, open(df_path, 'wb'))
    print(f"\n✅ Model saved to {model_path}")
    print(f"✅ DataFrame saved to {df_path}")

if __name__ == "__main__":
    print("Loading and preprocessing data...")
    df = load_and_preprocess_data()
    
    print("\nTraining optimized model...")
    pipe, X = train_model(df)
    
    print("\nSaving model and data...")
    save_model(pipe, df)
    
    print("\n🎉 Model training complete!")
    print("\nFeatures used for prediction:")
    print(df.drop(columns=['Price']).columns.tolist())
