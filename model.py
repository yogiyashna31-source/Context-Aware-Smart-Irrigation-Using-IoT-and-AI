import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import pickle
import numpy as np

# Load dataset
data = pd.read_csv("merged_irrigation_dataset_5000.csv")

# Separate features and target
X = data.drop("Water_Needed_Per_Acre(Litres)", axis=1)
y = data["Water_Needed_Per_Acre(Litres)"]

# Define categorical and numerical columns
categorical_cols = ['Soil_Type', 'Crop_Type']
numerical_cols = ['Soil_Moisture', 'Temperature', 'Humidity']

# Create a robust preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', numerical_cols),  # Keep numerical columns as is
        ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_cols)  # One-hot encode categoricals
    ]
)

# Create pipeline with preprocessing and model
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('model', RandomForestRegressor(n_estimators=200, random_state=42))
])

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the pipeline
pipeline.fit(X_train, y_train)

# Evaluate
y_pred = pipeline.predict(X_test)
print("R² Score:", r2_score(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("MAE:", mean_absolute_error(y_test, y_pred))

# Get feature names after preprocessing
feature_names = numerical_cols.copy()
# Get one-hot encoded feature names
ohe = pipeline.named_steps['preprocessor'].named_transformers_['cat']
category_names = ohe.get_feature_names_out(categorical_cols)
feature_names.extend(category_names)

print("Feature names used by model:", feature_names)

# ✅ Save the trained pipeline (including preprocessing)
with open("rf_irrigation_model.pkl", "wb") as f:
    pickle.dump(pipeline, f)

print("Model saved successfully!")

# Test prediction with sample data
sample_data = pd.DataFrame({
    'Soil_Moisture': [45.0],
    'Temperature': [28.0],
    'Humidity': [65.0],
    'Soil_Type': ['Clay'],
    'Crop_Type': ['Wheat']
})

sample_pred = pipeline.predict(sample_data)
print(f"Sample prediction: {sample_pred[0]:.2f} litres per acre")