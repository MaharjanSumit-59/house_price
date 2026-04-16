import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# ---- Train Model ----
@st.cache_resource  # This trains only once, not every click!
def train_model():
    data = fetch_california_housing()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['Price'] = data.target
    
    X = df.drop('Price', axis=1)
    y = df['Price']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

# ---- UI ----
st.title("🏠 House Price Predictor")
st.write("Fill in the details below to predict the house price!")

model = train_model()

# Input fields
med_inc = st.slider("Median Income (in tens of thousands)", 0.5, 15.0, 3.0)
house_age = st.slider("House Age (years)", 1, 52, 20)
ave_rooms = st.slider("Average Rooms", 1.0, 10.0, 5.0)
ave_bedrms = st.slider("Average Bedrooms", 1.0, 5.0, 1.0)
population = st.slider("Area Population", 3, 3500, 1000)
ave_occup = st.slider("Average Occupants", 1.0, 10.0, 3.0)

# Predict button
if st.button("Predict Price 🏡"):
    input_data = pd.DataFrame([[
        med_inc, house_age, ave_rooms,
        ave_bedrms, population, ave_occup,
        35.0, -119.0  # default latitude & longitude
    ]], columns=fetch_california_housing().feature_names)
    
    prediction = model.predict(input_data)[0]
    price = prediction * 100000
    
    st.success(f"💰 Estimated House Price: ${price:,.0f}")