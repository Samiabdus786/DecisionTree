import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# --------------------------------------------------
# App Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="House Price Classifier",
    layout="wide"
)

st.title("🏠 California House Price Classification")
st.write("Decision Tree Classification based prediction")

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

# Convert regression target into classification
median_price = data["median_house_value"].median()
data["price_category"] = np.where(
    data["median_house_value"] > median_price,
    1,
    0
)

data = pd.get_dummies(data, columns=["ocean_proximity"], drop_first=True)

X = data.drop(columns=["median_house_value", "price_category"])
y = data["price_category"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------------------------------------
# Train Decision Tree Classifier
# --------------------------------------------------
dt_model = DecisionTreeClassifier(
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

acc = accuracy_score(y_test, predictions)
prec = precision_score(y_test, predictions)
rec = recall_score(y_test, predictions)
f1 = f1_score(y_test, predictions)

st.subheader("📊 Model Evaluation")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Accuracy", f"{acc:.4f}")
c2.metric("Precision", f"{prec:.4f}")
c3.metric("Recall", f"{rec:.4f}")
c4.metric("F1 Score", f"{f1:.4f}")

# --------------------------------------------------
# Confusion Matrix
# --------------------------------------------------
st.subheader("📈 Confusion Matrix")

from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, predictions)

fig, ax = plt.subplots()
ax.imshow(cm)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center")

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

if st.button("Classify Price"):
    prediction = dt_model.predict(user_df)[0]
    
    if prediction == 1:
        st.success("🏠 This is predicted as HIGH priced house")
    else:
        st.warning("🏠 This is predicted as LOW priced house")
