import os
import pickle

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="Decision Tree Housing Dashboard",
    page_icon="🏠",
    layout="wide"
)

# ---------------- CUSTOM CSS ---------------- #

st.markdown("""
<style>

.main-title{
    text-align:center;
    padding:20px;
    border-radius:15px;
    background:linear-gradient(90deg,#1e3c72,#2a5298);
    color:white;
    margin-bottom:20px;
}

.card{
    background-color:#ffffff;
    padding:20px;
    border-radius:15px;
    box-shadow:0px 4px 15px rgba(0,0,0,0.1);
    margin-bottom:20px;
}

.prediction-box{
    background:linear-gradient(90deg,#11998e,#38ef7d);
    padding:20px;
    border-radius:15px;
    color:white;
    font-size:22px;
    text-align:center;
    font-weight:bold;
}

.footer{
    text-align:center;
    padding:15px;
    color:gray;
    font-size:16px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- DIRECTORIES ---------------- #

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

RAW_DIR = os.path.join(
    BASE_DIR,
    "data",
    "raw"
)

CLEAN_DIR = os.path.join(
    BASE_DIR,
    "data",
    "cleaned"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(CLEAN_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ---------------- TITLE ---------------- #

st.markdown("""
<div class="main-title">
    <h1>🏠 Decision Tree Regression Dashboard</h1>
    <p>Predict California Housing Prices using <b>Decision Tree Regressor</b></p>
</div>
""", unsafe_allow_html=True)

# ---------------- LOAD DATA ---------------- #

@st.cache_data
def load_data():

    housing = fetch_california_housing(
        as_frame=True
    )

    df = housing.frame

    raw_path = os.path.join(
        RAW_DIR,
        "housing.csv"
    )

    df.to_csv(
        raw_path,
        index=False
    )

    # Add missing values artificially
    np.random.seed(42)

    for col in df.columns[:-1]:

        df.loc[
            df.sample(frac=0.05).index,
            col
        ] = np.nan

    return df

df = load_data()

# ---------------- SIDEBAR ---------------- #

st.sidebar.header("⚙️ Dashboard Settings")

show_data = st.sidebar.checkbox(
    "Show Dataset",
    True
)

show_stats = st.sidebar.checkbox(
    "Show Statistics",
    True
)

show_heatmap = st.sidebar.checkbox(
    "Show Correlation Heatmap",
    True
)

strategy = st.sidebar.selectbox(
    "Missing Value Strategy",
    ["Mean", "Median", "Most Frequent", "Drop Rows"]
)

max_depth = st.sidebar.slider(
    "Max Depth",
    1,
    20,
    5
)

min_samples_split = st.sidebar.slider(
    "Min Samples Split",
    2,
    20,
    2
)

test_size = st.sidebar.slider(
    "Test Size",
    0.1,
    0.4,
    0.2,
    0.05
)

# ---------------- DATA CLEANING ---------------- #

df_clean = df.copy()

if strategy == "Drop Rows":

    df_clean = df_clean.dropna()

else:

    fill_map = {
        "Mean": "mean",
        "Median": "median",
        "Most Frequent": "most_frequent"
    }

    imputer = SimpleImputer(
        strategy=fill_map[strategy]
    )

    numeric_cols = df_clean.select_dtypes(
        include=np.number
    ).columns

    df_clean[numeric_cols] = imputer.fit_transform(
        df_clean[numeric_cols]
    )

# ---------------- SAVE CLEAN DATA ---------------- #

clean_path = os.path.join(
    CLEAN_DIR,
    "cleaned_housing.csv"
)

df_clean.to_csv(
    clean_path,
    index=False
)

# ---------------- DATA DISPLAY ---------------- #

st.markdown("---")

if show_data:

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📋 Dataset Preview")

    st.dataframe(
        df_clean,
        use_container_width=True
    )

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

if show_stats:

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📊 Dataset Statistics")

    st.dataframe(
        df_clean.describe(),
        use_container_width=True
    )

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

# ---------------- FEATURES & TARGET ---------------- #

X = df_clean.drop(
    columns=["MedHouseVal"]
)

y = df_clean["MedHouseVal"]

# ---------------- SCALING ---------------- #

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# ---------------- SPLIT ---------------- #

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=test_size,
    random_state=42
)

# ---------------- GRID SEARCH ---------------- #

param_grid = {
    "criterion": [
        "squared_error",
        "friedman_mse"
    ],

    "max_depth": [
        max_depth,
        None
    ],

    "min_samples_split": [
        min_samples_split,
        5,
        10
    ]
}

grid = GridSearchCV(
    DecisionTreeRegressor(
        random_state=42
    ),

    param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

grid.fit(
    X_train,
    y_train
)

model = grid.best_estimator_

# ---------------- PREDICTIONS ---------------- #

y_pred = model.predict(X_test)

# ---------------- METRICS ---------------- #

mae = mean_absolute_error(
    y_test,
    y_pred
)

mse = mean_squared_error(
    y_test,
    y_pred
)

rmse = np.sqrt(mse)

r2 = r2_score(
    y_test,
    y_pred
)

# ---------------- MODEL SAVE ---------------- #

model_path = os.path.join(
    MODEL_DIR,
    "decision_tree_model.pkl"
)

scaler_path = os.path.join(
    MODEL_DIR,
    "scaler.pkl"
)

with open(model_path, "wb") as f:
    pickle.dump(model, f)

with open(scaler_path, "wb") as f:
    pickle.dump(scaler, f)

# ---------------- PERFORMANCE ---------------- #

st.markdown("## 🚀 Model Performance")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "MAE",
    f"{mae:.2f}"
)

c2.metric(
    "RMSE",
    f"{rmse:.2f}"
)

c3.metric(
    "R² Score",
    f"{r2:.2f}"
)

c4.metric(
    "Best CV Score",
    f"{grid.best_score_:.2f}"
)

# ---------------- BEST PARAMETERS ---------------- #

st.markdown("---")

st.markdown(
    '<div class="card">',
    unsafe_allow_html=True
)

st.subheader("⚡ Best Hyperparameters")

st.write(grid.best_params_)

st.markdown(
    '</div>',
    unsafe_allow_html=True
)

# ---------------- VISUALIZATIONS ---------------- #

st.markdown("---")

col1, col2 = st.columns(2)

with col1:

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader(
        "📉 Median Income vs House Value"
    )

    fig = px.scatter(
        df_clean,
        x="MedInc",
        y="MedHouseVal",
        color="HouseAge",
        size="Population",
        title="Housing Distribution"
    )

    fig.update_layout(height=500)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

with col2:

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader(
        "📊 Actual vs Predicted"
    )

    fig2 = px.scatter(
        x=y_test,
        y=y_pred,
        labels={
            "x": "Actual",
            "y": "Predicted"
        },
        title="Actual vs Predicted Prices"
    )

    fig2.update_layout(height=500)

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

# ---------------- RESIDUAL PLOT ---------------- #

st.markdown("---")

st.markdown(
    '<div class="card">',
    unsafe_allow_html=True
)

st.subheader("📈 Residual Distribution")

residuals = y_test - y_pred

fig3, ax = plt.subplots(
    figsize=(8,5)
)

sns.histplot(
    residuals,
    kde=True,
    color="orange",
    ax=ax
)

ax.set_title(
    "Residual Distribution"
)

st.pyplot(fig3)

st.markdown(
    '</div>',
    unsafe_allow_html=True
)

# ---------------- HEATMAP ---------------- #

if show_heatmap:

    st.markdown("---")

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("🔥 Correlation Heatmap")

    corr = df_clean.corr()

    fig4, ax = plt.subplots(
        figsize=(12,8)
    )

    sns.heatmap(
        corr,
        cmap="coolwarm",
        ax=ax
    )

    st.pyplot(fig4)

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

# ---------------- FEATURE IMPORTANCE ---------------- #

st.markdown("---")

st.markdown(
    '<div class="card">',
    unsafe_allow_html=True
)

st.subheader("🌟 Feature Importance")

importance_df = pd.DataFrame({

    "Feature": X.columns,

    "Importance": model.feature_importances_

})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

fig5 = px.bar(
    importance_df.head(10),
    x="Importance",
    y="Feature",
    orientation="h",
    title="Top 10 Important Features"
)

st.plotly_chart(
    fig5,
    use_container_width=True
)

st.markdown(
    '</div>',
    unsafe_allow_html=True
)

# ---------------- PREDICTION SECTION ---------------- #

st.markdown("---")

st.markdown(
    '<div class="card">',
    unsafe_allow_html=True
)

st.subheader("🎯 Predict House Price")

medinc = st.slider(
    "Median Income",
    float(df_clean["MedInc"].min()),
    float(df_clean["MedInc"].max()),
    3.0
)

houseage = st.slider(
    "House Age",
    float(df_clean["HouseAge"].min()),
    float(df_clean["HouseAge"].max()),
    20.0
)

rooms = st.slider(
    "Average Rooms",
    float(df_clean["AveRooms"].min()),
    float(df_clean["AveRooms"].max()),
    5.0
)

population = st.slider(
    "Population",
    float(df_clean["Population"].min()),
    float(df_clean["Population"].max()),
    1000.0
)

# ---------------- INPUT DATA ---------------- #

input_data = np.array([[
    medinc,
    houseage,
    rooms,
    df_clean["AveBedrms"].mean(),
    population,
    df_clean["AveOccup"].mean(),
    df_clean["Latitude"].mean(),
    df_clean["Longitude"].mean()
]])

# ---------------- SCALE INPUT ---------------- #

input_scaled = scaler.transform(
    input_data
)

# ---------------- PREDICTION ---------------- #

prediction = model.predict(
    input_scaled
)[0]

# ---------------- RESULT ---------------- #

st.markdown(f"""
<div class="prediction-box">

🏠 Predicted House Price

<br><br>

<b>$ {prediction*100000:.2f}</b>

</div>
""", unsafe_allow_html=True)

st.progress(
    min(float(prediction / 5), 1.0)
)

st.markdown(
    '</div>',
    unsafe_allow_html=True
)