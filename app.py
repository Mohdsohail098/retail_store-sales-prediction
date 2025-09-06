import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score
from flask import Flask, request, render_template

# ---------------- Load dataset ----------------
df = pd.read_excel("D:\\documents\\ml cbp\\data\\Sample - Superstore.xls")

# ---------------- Handle datetime columns ----------------
df['Order Date'] = pd.to_datetime(df['Order Date'])
df['Ship Date'] = pd.to_datetime(df['Ship Date'])

# Create numeric features
df['Ship_Delay'] = (df['Ship Date'] - df['Order Date']).dt.days

# Drop raw date + irrelevant IDs
drop_cols = [
    'Order Date', 'Ship Date',
    'Row ID', 'Order ID', 'Customer ID', 'Product ID',
    'Customer Name', 'Country', 'City', 'State', 'Postal Code', 'Product Name'
]
df = df.drop(columns=drop_cols)

# ---------------- Handle missing values ----------------
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].fillna("Unknown")
    else:
        df[col] = df[col].fillna(0)

# ---------------- Manual Feature Selection ----------------
important_features = ['Quantity', 'Discount', 'Category', 'Sub-Category', 'Region', 'Segment']
X = df[important_features]
y = df['Sales']

# ---------------- Encode categorical columns ----------------
encoders = {}
for col in X.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    encoders[col] = le

# ---------------- Standardize features ----------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------- Train-test split ----------------
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# ---------------- Linear Regression ----------------
lin_model = LinearRegression()
lin_model.fit(X_train, y_train)
y_pred_lin = lin_model.predict(X_test)

rmse_lin = np.sqrt(mean_squared_error(y_test, y_pred_lin))
r2_lin = r2_score(y_test, y_pred_lin)

print("\nLinear Regression Results:")
print("RMSE:", rmse_lin)
print("R² Score:", r2_lin)

# ---------------- KNN Regressor ----------------
knn_model = KNeighborsRegressor(n_neighbors=5)
knn_model.fit(X_train, y_train)
y_pred_knn = knn_model.predict(X_test)

rmse_knn = np.sqrt(mean_squared_error(y_test, y_pred_knn))
r2_knn = r2_score(y_test, y_pred_knn)

print("\nKNN Results:")
print("RMSE:", rmse_knn)
print("R² Score:", r2_knn)

# ---------------- Select Best Model ----------------
if rmse_lin < rmse_knn:
    best_model = lin_model
    best_model_name = "Linear Regression"
else:
    best_model = knn_model
    best_model_name = "KNN"

print(f"\n✅ Best Model: {best_model_name} (Lower RMSE)")

# ---------------- Flask App ----------------
app = Flask(__name__)

@app.route('/')
def home():
    return render_template("index.html", prediction_text="")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        input_data = {}
        for col in important_features:
            val = request.form.get(col)

            if col in encoders:  # categorical feature
                if not val or val not in encoders[col].classes_:
                    return render_template("index.html", prediction_text=f"Invalid value '{val}' for {col}")
                input_data[col] = encoders[col].transform([val])[0]
            else:  # numeric feature
                try:
                    input_data[col] = float(val) if val else 0.0
                except ValueError:
                    input_data[col] = 0.0

        # Convert to DataFrame and scale
        df_input = pd.DataFrame([input_data])
        df_input = df_input[important_features]  # keep feature order
        df_input_scaled = scaler.transform(df_input)

        # Predict
        prediction = best_model.predict(df_input_scaled)[0]

        return render_template(
            "index.html",
            prediction_text=f"Predicted Sales: {round(prediction, 2)} using {best_model_name}"
        )
    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
