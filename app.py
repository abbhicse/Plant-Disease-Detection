# app.py
import streamlit as st
from PIL import Image
import torch
import tensorflow as tf
from utils.plant_disease_classifier_convnext import load_model as load_convnext_model, predict_disease as predict_convnext
from utils.plant_disease_classifier_cnn import load_model as load_cnn_model, predict_disease as predict_cnn

st.title("Plant Disease Detection App")

model_option = st.selectbox("Choose Model", ["Custom CNN (Keras)", "ConvNeXtV2 (PyTorch)"])

uploaded_file = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Leaf Image", use_column_width=True)

    if model_option == "Custom CNN (Keras)":
        model = load_cnn_model('models/plant_disease_cnn.pth')
        prediction = predict_cnn(model, image)
    else:
        model, classes = load_convnext_model('models/plant_disease_convnext.pth')
        prediction = predict_convnext(model, classes, image)

    st.success(f"Predicted Disease: **{prediction}**")
