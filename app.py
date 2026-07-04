import streamlit as st
import subprocess
import os
from PIL import Image

st.set_page_config(
    page_title="Decision Tree Classifier",
    layout="wide"
)

st.title("🌳 Decision Tree Classifier - Bank Marketing")

st.write("""
This project predicts whether a customer will subscribe to a term deposit
using a Decision Tree Classifier.
""")

# Run the Python script if the image doesn't exist
if not os.path.exists("decision_tree.png"):
    subprocess.run(["python", "decision_tree_bank.py"])

# Display the generated tree
image = Image.open("decision_tree.png")
st.image(image, width="stretch")

st.success("Decision Tree generated successfully!")