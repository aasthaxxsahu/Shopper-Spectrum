# 🛍️ Shopper Spectrum: Customer Segmentation & Product Recommendation

## 📌 Project Overview

Shopper Spectrum is an end-to-end Machine Learning project developed using the Online Retail dataset. The project performs customer segmentation using RFM (Recency, Frequency, Monetary) analysis and KMeans clustering. It also recommends similar products using an Item-Based Collaborative Filtering recommendation system based on Cosine Similarity.

An interactive Streamlit dashboard has been developed to visualize customer insights, clustering results, and product recommendations.

---

## 🎯 Objectives

- Analyze customer purchasing behavior.
- Perform customer segmentation using RFM analysis.
- Build customer groups using KMeans Clustering.
- Develop a product recommendation system.
- Create an interactive Streamlit dashboard.

---

## 📂 Dataset

**Dataset Name:** Online Retail Dataset

**Source:** UCI Machine Learning Repository

The dataset contains customer transactions from an online retail store between December 2010 and December 2011.

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

---

## 📊 Features

### Data Preprocessing

- Removed missing Customer IDs
- Removed cancelled invoices
- Removed invalid quantity and unit price values
- Created TotalAmount feature

### Exploratory Data Analysis

- Top Countries
- Top Products
- Monthly Sales Trend
- Transaction Distribution
- Top Customers

### Customer Segmentation

- RFM Analysis
- Data Scaling
- KMeans Clustering
- Elbow Method
- Silhouette Score

### Recommendation System

- Customer-Product Matrix
- Cosine Similarity
- Top 5 Product Recommendations

### Streamlit Dashboard

- Home
- EDA Dashboard
- Clustering Analysis
- Customer Segmentation
- Product Recommendation
- About

---

## 📁 Project Structure

```
Shopper_Spectrum_Project/

│── data/
│── models/
│── outputs/
│── app.py
│── data_preprocessing.py
│── eda.py
│── rfm_segmentation.py
│── recommendation_system.py
│── requirements.txt
│── README.md
```

---

## ▶️ How to Run

### Install Required Libraries

```
pip install -r requirements.txt
```

### Run Data Preprocessing

```
python data_preprocessing.py
```

### Run EDA

```
python eda.py
```

### Run Customer Segmentation

```
python rfm_segmentation.py
```

### Run Recommendation System

```
python recommendation_system.py
```

### Launch Streamlit Dashboard

```
streamlit run app.py
```

---

## 📈 Results

- Successfully segmented customers into behavioral groups.
- Built an item-based recommendation system using Cosine Similarity.
- Developed an interactive dashboard for customer analytics and recommendations.

---
## Live demo
https://shopper-spectrum-fnnyhmrp5z6fytfurimjet.streamlit.app/

## 👩‍💻 Developer

**Aastha Sahu**

B.Tech Computer Science & Engineering

O.P. Jindal University

---

## 📜 License

This project is developed for academic and educational purposes.
