# AI-Powered Financial Recommendation Engine: Football Transfer ROI

## Overview
This repository contains an end-to-end Machine Learning pipeline designed to predict the financial Return on Investment (ROI) of football transfers. It combines Unsupervised Learning (K-Means Clustering) to identify player archetypes with Supervised Learning (LightGBM) to forecast transfer success based on historical market value fluctuations and financial constraints.

## Tech Stack
- **Languages:** Python
- **Libraries:** Pandas, NumPy, Scikit-Learn, LightGBM, Matplotlib, Seaborn
- **Algorithms:** K-Means Clustering, Gradient Boosting Trees
- **Domain:** Predictive Analytics, Recommendation Systems

## Core Features
1. **Unsupervised Behavioral Clustering:** Aggregates per-90-minute match events to cluster players into 4 tactical archetypes, disregarding nominal textual positions.
2. **Financial Target Engineering:** Defines a successful transfer target variable as a 15%+ increase in market value within 18 months, strictly filtering out temporary loan transfers.
3. **Advanced Feature Engineering:** Incorporates non-linear physical aging (`age_squared`), precise market valuations, and exact transfer fees.
4. **Supervised LightGBM Classification:** A heavily tuned gradient boosting model optimized for highly imbalanced, noisy human behavioral data. 
   - **Key Metrics Achieved:** ROC-AUC: 0.865 | Average Precision: 0.805 | Accuracy: 80.0%
5. **AI Scout Recommendation Engine:** An actionable pipeline that accepts a maximum financial budget and a desired tactical cluster, returning the top active players with the highest probability of ROI success.

## Repository Structure
- `Amazon_ML_Project.ipynb`: The primary Jupyter Notebook containing the end-to-end data pipeline, model training, and the final recommendation function.

## Note on Data
This project utilizes the comprehensive Transfermarkt Football Database. Due to size constraints, the raw CSV files are not included in this repository.

---
*Developed as part of the Amazon ML Summer School application process.*
