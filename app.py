import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

st.title("Student Performance Prediction")

hours = st.number_input("Hours Studied")
previous = st.number_input("Previous Scores")
sleep = st.number_input("Sleep Hours")
papers = st.number_input("Sample Question Papers Practiced")

data = pd.read_csv("student_performance.csv")
data = data.drop("Extracurricular Activities", axis=1)

st.subheader("Dataset Preview")
st.dataframe(data.head())

import matplotlib.pyplot as plt

st.subheader("Study Hours vs Performance")

fig, ax = plt.subplots()
ax.scatter(data["Hours Studied"], data["Performance Index"])
ax.set_xlabel("Hours Studied")
ax.set_ylabel("Performance Index")

st.pyplot(fig)

st.subheader("Previous Scores vs Performance")

fig2, ax2 = plt.subplots()
ax2.scatter(data["Previous Scores"], data["Performance Index"])
ax2.set_xlabel("Previous Scores")
ax2.set_ylabel("Performance Index")

st.pyplot(fig2)

if st.button("Predict"):

    data = pd.read_csv("student_performance.csv")

    data = data.drop("Extracurricular Activities", axis=1)

    X = data.drop("Performance Index", axis=1)
    y = data["Performance Index"]

    model = LinearRegression()
    model.fit(X,y)

    prediction = model.predict([[hours,previous,sleep,papers]])

    st.success(f"Predicted Performance Index: {prediction[0]}")