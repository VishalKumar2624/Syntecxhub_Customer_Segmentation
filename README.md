# Customer Segmentation using Machine Learning

## Overview
This project performs Customer Segmentation using the K-Means Clustering algorithm. The main objective of this project is to analyze customer behavior and group customers into different clusters based on their Annual Income and Spending Score.

Customer segmentation helps businesses understand different customer groups and create better marketing strategies for each segment.

---

## Features
- Data Preprocessing
- Feature Scaling using StandardScaler
- Elbow Method for Optimal Cluster Selection
- K-Means Clustering Algorithm
- Customer Cluster Visualization
- Cluster Summary Analysis
- CSV Export of Clustered Data

---

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

---

## Dataset
Dataset Used:
Mall Customers Dataset

Dataset Columns:
- CustomerID
- Gender
- Age
- Annual Income (k$)
- Spending Score (1-100)

---

## Machine Learning Algorithm
The project uses the K-Means Clustering Algorithm.

K-Means groups customers into clusters based on similarities in their spending patterns and annual income.

The Elbow Method is used to determine the optimal number of clusters.

---

## Project Workflow
1. Load Dataset
2. Select Important Features
3. Scale the Data
4. Apply Elbow Method
5. Train K-Means Model
6. Visualize Customer Clusters
7. Analyze Cluster Summary
8. Export Results

---

## Project Structure
```python
Syntecxhub_Customer_Segmentation/
│
├── dataset/
│   └── Mall_Customers.csv
│
├── images/
│   ├── elbow_method.png
│   └── customer_clusters.png
│
├── customer_segments.csv
├── cluster_summary.csv
├── train.py
├── README.md
└── requirements.txt
```

---

## Installation
Install the required libraries using:

```python
pip install -r requirements.txt
```

---

## How to Run
Run the project using:

```python
python train.py
```

---

## Output
The project generates:
- Elbow Method Graph
- Customer Cluster Visualization
- Clustered Customer CSV File
- Cluster Summary CSV File

---

## Results
The model successfully segmented customers into different groups based on:
- Spending Behavior
- Income Patterns

These clusters can help businesses:
- Target premium customers
- Improve marketing strategies
- Understand customer purchasing behavior

---

## Future Improvements
- Add more customer features
- Use advanced clustering algorithms
- Deploy as a web application
- Create interactive dashboards

---

## Internship Information
This project was developed as part of the Machine Learning Internship Program at Syntecxhub.

---

## Author
VISHAL KUMAR
Machine Learning Intern  
Syntecxhub Internship Program