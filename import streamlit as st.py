import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load data
data = pd.read_csv('data.csv')

# Sidebar
st.sidebar.title('Options')
x_axis = st.sidebar.selectbox('X-axis', data.columns)
y_axis = st.sidebar.selectbox('Y-axis', data.columns)

# Main content
st.title('Data Visualization')
st.write('This app displays a plot of the selected data.')

fig, ax = plt.subplots()
ax.scatter(data[x_axis], data[y_axis])
ax.set_xlabel(x_axis)
ax.set_ylabel(y_axis)
st.pyplot(fig)