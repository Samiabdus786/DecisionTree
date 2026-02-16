import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# --------------------------------------------------
# App Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="House Price Estimator",
    layout="wide"
)

st.title("🏠 California House Price Estimation")
st.write("Decision Tree Regression based prediction")

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------
@st.cache_data
def fetch_data():
    return pd.read_csv("housing.csv")

data = fetch_data()

st.subheader("📂 Dataset Overview")
st.dataframe(data.head())
st.write("Rows × Columns:", data.shape)

# --------------------------------------------------
# Sidebar Controls
# --------------------------------------------------
st.sidebar.title("🔧 Model Controls")

depth = st.sidebar.slider("Tree Depth", 1, 30, 10)
min_split = st.sidebar.slider("Min Samples Split", 2, 20, 2)
min_leaf = st.sidebar.slider("Min Samples Leaf", 1, 20, 1)

# --------------------------------------------------
# Data Cleaning & Encoding
# --------------------------------------------------
data = data.dropna()

data = pd.get_dummies(data, columns=["ocean_proximity"], drop_first=True)

X = data.drop(columns=["median_house_value"])
y = data["median_house_value"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------------------------------------
# Train Decision Tree Model
# --------------------------------------------------
dt_model = DecisionTreeRegressor(
    max_depth=depth,
    min_samples_split=min_split,
    min_samples_leaf=min_leaf,
    random_state=42
)

dt_model.fit(X_train, y_train)

# --------------------------------------------------
# Evaluation
# --------------------------------------------------
predictions = dt_model.predict(X_test)

r2_val = r2_score(y_test, predictions)
mae_val = mean_absolute_error(y_test, predictions)
rmse_val = np.sqrt(mean_squared_error(y_test, predictions))

st.subheader("📊 Model Evaluation")

c1, c2, c3 = st.columns(3)
c1.metric("R² Score", f"{r2_val:.4f}")
c2.metric("Mean Absolute Error", f"{mae_val:.2f}")
c3.metric("Root Mean Squared Error", f"{rmse_val:.2f}")

# --------------------------------------------------
# Actual vs Predicted Visualization
# --------------------------------------------------
st.subheader("📈 Actual vs Predicted Values")

fig, ax = plt.subplots()
ax.scatter(y_test, predictions, alpha=0.5)
ax.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
)
ax.set_xlabel("Actual House Value")
ax.set_ylabel("Predicted House Value")

st.pyplot(fig)

# --------------------------------------------------
# Custom Prediction Section
# --------------------------------------------------
st.subheader("🏡 Try Your Own Input")

col1, col2, col3 = st.columns(3)

with col1:
    lon = st.number_input("Longitude", value=-122.23)
    lat = st.number_input("Latitude", value=37.88)
    age = st.number_input("Housing Median Age", value=30)

with col2:
    rooms = st.number_input("Total Rooms", value=1500)
    bedrooms = st.number_input("Total Bedrooms", value=300)
    pop = st.number_input("Population", value=500)

with col3:
    houses = st.number_input("Households", value=250)
    income = st.number_input("Median Income", value=5.0)
    ocean_loc = st.selectbox(
        "Ocean Proximity",
        ["INLAND", "NEAR BAY", "NEAR OCEAN", "ISLAND"]
    )

user_dict = {
    "longitude": lon,
    "latitude": lat,
    "housing_median_age": age,
    "total_rooms": rooms,
    "total_bedrooms": bedrooms,
    "population": pop,
    "households": houses,
    "median_income": income,
}

for col in X.columns:
    if "ocean_proximity_" in col:
        user_dict[col] = 1 if col == f"ocean_proximity_{ocean_loc}" else 0

user_df = pd.DataFrame([user_dict])
user_df = user_df.reindex(columns=X.columns, fill_value=0)

if st.button("Estimate Price"):
    price = dt_model.predict(user_df)[0]
    st.success(f"💰 Estimated House Price: **${price:,.2f}**")
