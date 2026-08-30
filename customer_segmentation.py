# Customer Segmentation Analysis
# Developed for Thiranex Internship Project

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# 1. Load Dataset
print("Loading data...")
df = pd.read_csv('customer_data.csv')
print(df.head())

# 2. Exploratory Data Analysis
print("\nBasic Data Overview:")
print(df.info())
print(df.describe())

# 3. Data Preprocessing for Clustering
# Using Annual Income and Spending Score for behavioral segmentation
X = df[['AnnualIncome_USD', 'SpendingScore_1to100']]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Find optimal clusters using Elbow Method
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# 5. Apply K-Means with optimal clusters (e.g., 5 clusters)
optimal_clusters = 5
kmeans = KMeans(n_clusters=optimal_clusters, init='k-means++', random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Map clusters to meaningful business personas
cluster_map = {
    0: "Sensible (Mid Income, Mid Spend)",
    1: "Careful (High Income, Low Spend)",
    2: "Standard (Low Income, Low Spend)",
    3: "Spenders (Low Income, High Spend)",
    4: "Target/Elite (High Income, High Spend)"
}
df['CustomerSegment'] = df['Cluster'].map(cluster_map)

# 6. Save Segments
df.to_csv('segmented_customers.csv', index=False)
print("\nCustomer segmentation complete! File saved to 'segmented_customers.csv'.")
