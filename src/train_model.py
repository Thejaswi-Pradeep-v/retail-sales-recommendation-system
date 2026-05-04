import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np
import pickle

def train_model(train_df):

    print("\n🚀 Starting Model Training...")

    # =========================
    # 1. Feature Engineering
    # =========================
    train_df["effective_price"] = train_df["price"] * (1 - train_df["discount_percent"]/100)
    train_df["price_per_unit"] = train_df["price"] / (train_df["units_sold"] + 1)

    # =========================
    # 2. Encode categorical
    # =========================
    train_df = pd.get_dummies(train_df, columns=["category"], drop_first=True)

    # =========================
    # 3. Define Features & Target
    # =========================
    X = train_df.drop(columns=["revenue", "product_id"])
    y = train_df["revenue"]

    # =========================
    # 4. Train-Test Split
    # =========================
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)

    # =========================
    # 5. Feature Scaling
    # =========================
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # =========================
    # 6. Train Model
    # =========================
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    # =========================
    # 7. Predictions
    # =========================
    predictions = model.predict(X_test_scaled)

    # =========================
    # 8. Evaluation Metrics
    # =========================
    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    print("\n📊 Model Performance:")
    print("R² Score:", r2)
    print("MAE:", mae)
    print("RMSE:", rmse)

    # =========================
    # 9. Save Model & Scaler
    # =========================
    with open("models/model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open("models/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    return model