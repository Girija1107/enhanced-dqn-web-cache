# Enhanced Double-DQN Intelligent Web Cache Management

An intelligent web caching framework combining **Ridge Regression Traffic Prediction**, **GDSF Priority-Based Caching**, **Double-DQN Policy Selection**, and **Dynamic Cache Resizing**, evaluated on real-world **Wikimedia 2019 CDN** traces.

## Project Folder Structure
- `app.py` — Interactive Streamlit Web Server (120 products) & Performance Dashboard
- `DQN_Web_Cache_Project.ipynb` — Full data preprocessing, training, and evaluation notebook
- `verify_project.py` — Automated end-to-end verification script
- `requirements.txt` — Python dependencies
- `results_final/` — Final trained models (`.pth`, `.pkl`), metadata, curves, and Experiment A & B CSVs
- `results_previous/` & `app_previous.py` — Preserved backup of earlier experimental run

## How to Run Locally (CPU Only)
1. Install dependencies:
   ```bash
   pip install -r requirements.txt