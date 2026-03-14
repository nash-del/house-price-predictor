import streamlit as st
import numpy as np
from sklearn.linear_model import LinearRegression

np.random.seed(42)
size = np.random.randint(800, 5000, 100)
bedrooms = np.random.randint(1, 6, 100)
age = np.random.randint(1, 50, 100)
price = (size * 300) + (bedrooms * 10000) - (age * 500) + np.random.randint(-10000, 10000, 100)

X = np.column_stack([size, bedrooms, age])
model = LinearRegression()
model.fit(X, price)

st.title("🏠 House Price Predictor")
st.write("Enter the house details below to get a price estimate")

size_input = st.slider("Size (sqft)", 800, 5000, 1500)
bedroom_input = st.slider("Bedrooms", 1, 6, 3)
age_input = st.slider("Age of house (years)", 1, 50, 10)

prediction = model.predict([[size_input, bedroom_input, age_input]])

st.markdown("---")
st.subheader(f"Estimated Price: RM {prediction[0]:,.0f}")
