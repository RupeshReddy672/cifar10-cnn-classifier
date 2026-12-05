from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image

from src.inference import classify, load_bundle

st.set_page_config(page_title="CIFAR-10 Image Classifier", page_icon="🖼️", layout="centered")

EXAMPLES = Path("examples")


@st.cache_resource
def get_model():
    return load_bundle("models/cifar10_cnn.pt")


model, bundle = get_model()
classes = bundle["classes"]

st.title("CIFAR-10 Image Classifier")
st.write(
    f"A small convolutional neural network written and trained from scratch in PyTorch. "
    f"It sorts an image into one of 10 classes and gets **{bundle['test_accuracy']:.1%}** "
    f"of the 10,000 CIFAR-10 test images right."
)
st.caption("Classes: " + ", ".join(classes))

source = st.radio("Image source", ["Example from the test set", "Upload your own"], horizontal=True)

image, true_label = None, None
if source == "Example from the test set":
    files = sorted(EXAMPLES.glob("*.png"))
    labels = [f.stem for f in files]
    choice = st.selectbox("Pick an example", labels, index=0)
    image = Image.open(EXAMPLES / f"{choice}.png")
    true_label = choice.split("_")[0]
else:
    upload = st.file_uploader("Upload a photo (jpg or png)", type=["jpg", "jpeg", "png"])
    if upload is not None:
        try:
            image = Image.open(upload)
            image.load()
        except Exception:
            st.error("That file could not be read as an image. Try a jpg or png.")
            image = None
    st.info("Tip: the model was trained on tiny 32x32 photos with one centered object. "
            "Photos like that work best, and anything outside the 10 classes will still get one of them.")

if image is not None:
    ranked = classify(model, image, classes, bundle["mean"], bundle["std"])
    top_class, top_prob = ranked[0]

    col1, col2 = st.columns([1, 1.4])
    with col1:
        st.image(image.convert("RGB").resize((192, 192), Image.NEAREST), caption="What you gave it")
        st.image(image.convert("RGB").resize((32, 32), Image.BICUBIC).resize((192, 192), Image.NEAREST),
                 caption="What the model sees (32x32)")
    with col2:
        st.metric("Prediction", top_class)
        st.metric("Confidence", f"{top_prob:.1%}")
        if true_label is not None:
            if true_label == top_class:
                st.success(f"Correct: this is a {true_label}.")
            else:
                st.error(f"Wrong: this is actually a {true_label}.")
        if top_prob < 0.5:
            st.warning("Low confidence: the model is unsure, or the image may not be one of the 10 classes.")
        top5 = pd.DataFrame(ranked[:5], columns=["class", "probability"])
        chart = alt.Chart(top5).mark_bar().encode(
            x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            y=alt.Y("class:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False)),
            tooltip=["class", alt.Tooltip("probability:Q", format=".1%")],
        ).properties(height=210, title="Top 5 classes")
        st.altair_chart(chart, width="stretch")

with st.expander("About the model"):
    st.write(
        "Three convolution blocks (32, 64 and 128 filters, each with batch normalization and max pooling), "
        "dropout and one linear layer: about 308,000 parameters. Trained for 20 epochs with AdamW, a one-cycle "
        "learning-rate schedule and data augmentation (random crops and horizontal flips)."
    )
    per_class = pd.DataFrame(list(bundle["per_class_accuracy"].items()), columns=["class", "test accuracy"])
    st.altair_chart(alt.Chart(per_class).mark_bar().encode(
        x=alt.X("test accuracy:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        y=alt.Y("class:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False)),
        tooltip=["class", alt.Tooltip("test accuracy:Q", format=".1%")],
    ).properties(height=340, title="Test accuracy by class"), width="stretch")
    st.caption("Source code and full write-up: github.com/RupeshReddy672/cifar10-cnn-classifier")
