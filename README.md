# Shopper Spectrum: Customer Segmentation and Product Recommendations

## Project Overview

The global e-commerce industry generates vast amounts of transaction data daily. This project analyzes an online retail dataset to uncover patterns in customer behavior, segments customers based on Recency, Frequency, and Monetary (RFM) analysis using K-Means Clustering, and develops a product recommendation system using Item-Based Collaborative Filtering.

> **Note**
> This is an early practice project that I built. I'm adding it to GitHub as part of documenting my development journey.

## Deliverables

* `Shopper_Spectrum_Analysis.ipynb`: A comprehensive, documented Jupyter Notebook detailing the data cleaning, Exploratory Data Analysis, Feature Engineering, and Machine Learning pipelines.
* `app.py`: A fully interactive Streamlit application serving the Customer Segmentation and Product Recommendation modules.
* Generated ML Artifacts: `kmeans_model.pkl`, `scaler.pkl`, `rfm_segmented.csv`, and `item_similarity_matrix.parquet`.

## How to Run

1. **Install Dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

2. **Jupyter Notebook:**
   The notebook is pre-executed and contains all the output visualizations and explanations.

   ```bash
   jupyter notebook Shopper_Spectrum_Analysis.ipynb
   ```

3. **Streamlit App:**
   To run the interactive web application, execute:

   ```bash
   streamlit run app.py
   ```

   This will open a local web server (typically on `localhost:8501`) containing the full application dashboards.

## App Features

* **Dataset Explorer**: Preview raw data and view missing values/statistics.
* **EDA Dashboard**: Interactive Plotly charts showing revenue trends and RFM 3D segments.
* **Analytics & ML**: Predict clusters for a given customer dynamically or search for a product to see 5 similar product recommendations.
* **Business Insights**: Strategic analysis based on findings.
