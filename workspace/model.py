# src/model.py
from pathlib import Path
import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / 'data' / 'data_cleaned.csv'
df = pd.read_csv(DATA_PATH)


df['sex'] = df['sex'].map({'male': 1, 'female': 0})
df['smoker'] = df['smoker'].map({'yes': 1, 'no': 0})

region_ohe = pd.get_dummies(df['region'], prefix='region', drop_first=True)
df = pd.concat([df.drop('region', axis=1), region_ohe], axis=1)

X = df.drop('charges', axis=1)
y = df['charges']

numeric_features = ['age', 'bmi', 'children']

ct = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features)
    ],
    remainder='passthrough'
)
X_scaled = ct.fit_transform(X)

model = LinearRegression()
model.fit(X_scaled, y)

joblib.dump(
    {
        'scaler': ct,
        'model': model,
        'columns': X.columns.tolist()
    },
    'workspace/model.pkl'
)
