import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder
import numpy as np

# ------------------------------
# 1️⃣ Load model and dataset
# ------------------------------
model = joblib.load("models/best_model.joblib")
df = pd.read_csv("data/salary_data.csv")

# ------------------------------
# 2️⃣ Separate features and target
# ------------------------------
X = df.drop(columns=["salary"])
y = df["salary"]

# Detect categorical columns automatically
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()

# ------------------------------
# 3️⃣ Apply same encoding as training
# ------------------------------
if categorical_cols:
    try:
        # ✅ For new sklearn versions
        enc = OneHotEncoder(drop="first", sparse_output=False)
    except TypeError:
        # ✅ For older sklearn versions
        enc = OneHotEncoder(drop="first", sparse=False)
    
    X_encoded = enc.fit_transform(X[categorical_cols])
    cat_cols = enc.get_feature_names_out(categorical_cols)
    X_num = X.drop(columns=categorical_cols).reset_index(drop=True)
    X_final = pd.concat([X_num, pd.DataFrame(X_encoded, columns=cat_cols)], axis=1)
else:
    X_final = X

# ------------------------------
# 4️⃣ Predict and evaluate
# ------------------------------
y_pred = model.predict(X_final)

mse = mean_squared_error(y, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y, y_pred)

print(f"✅ Model Performance:\n RMSE: {rmse:.2f}\n R²: {r2:.2f}")

# ------------------------------
# 5️⃣ Plot actual vs predicted
# ------------------------------
sns.scatterplot(x=y, y=y_pred, color='blue')
plt.xlabel("Actual Salary")
plt.ylabel("Predicted Salary")
plt.title("Actual vs Predicted Salaries")
plt.show()

# ------------------------------
# 6️⃣ Example prediction (matching training features)
# ------------------------------
# ✅ Use only the same columns that the model was trained on
example = pd.DataFrame({
    "experience": [5],
    "test_score": [8],
    "degree": ["Masters"]
})

# Encode example row using same encoder
if categorical_cols:
    example_encoded = enc.transform(example[categorical_cols])
    example_num = example.drop(columns=categorical_cols).reset_index(drop=True)
    example_final = pd.concat(
        [example_num, pd.DataFrame(example_encoded, columns=cat_cols)], axis=1)
else:
    example_final = example

# Ensure same columns as training data
example_final = example_final.reindex(columns=X_final.columns, fill_value=0)

# Predict salary
pred_salary = model.predict(example_final)[0]
print(f"\n💰 Predicted Salary for input: ₹{pred_salary:,.2f}")
