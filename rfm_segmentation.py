import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib

# Load cleaned dataset
df = pd.read_csv("outputs/cleaned_data/cleaned_online_retail.csv")

# Convert date
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# Latest date in dataset
latest_date = df["InvoiceDate"].max()

# RFM Table
rfm = df.groupby("CustomerID").agg({
    "InvoiceDate": lambda x: (latest_date - x.max()).days,
    "InvoiceNo": "nunique",
    "TotalAmount": "sum"
})

rfm.columns = ["Recency", "Frequency", "Monetary"]

print(rfm.head())

# -----------------------------
# Reduce skewness using log transformation
# -----------------------------
rfm_log = rfm.copy()

rfm_log["Frequency"] = np.log1p(rfm_log["Frequency"])
rfm_log["Monetary"] = np.log1p(rfm_log["Monetary"])
rfm_log["Recency"] = np.log1p(rfm_log["Recency"])

# Standardize the transformed data
scaler = StandardScaler()

rfm_scaled = scaler.fit_transform(rfm_log)

joblib.dump(scaler, "models/scaler.pkl")


#ELBOW method
inertia = []

for k in range(2, 11):
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(rfm_scaled)

    inertia.append(model.inertia_)

plt.figure(figsize=(8,5))

plt.plot(
    range(2,11),
    inertia,
    marker="o"
)

plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")

plt.savefig("outputs/plots/elbow_method.png")
plt.show()

#choose the number of clusters
for k in range(2, 8):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(rfm_scaled)

    score = silhouette_score(rfm_scaled, labels)

    print(f"K={k}  Score={score:.4f}")

rfm["Cluster"] = KMeans.fit_predict(rfm_scaled)

#silhouette score
score = silhouette_score(
    rfm_scaled,
    rfm["Cluster"]
)

print("Silhouette Score:", score)
joblib.dump(score, "models/silhouette_score.pkl")

#save the model
joblib.dump(kmeans, "models/kmeans_model.pkl")

# save rfm dataframe
joblib.dump(rfm, "models/rfm_data.pkl")

#cluster profile
cluster_profile = rfm.groupby("Cluster").mean()

print(cluster_profile)
joblib.dump(cluster_profile, "models/cluster_profile.pkl")

#cluster visualization
plt.figure(figsize=(8,6))

sns.scatterplot(
    data=rfm,
    x="Recency",
    y="Monetary",
    hue="Cluster",
    palette="Set2"
)

plt.title("Customer Segments")

plt.savefig("outputs/plots/customer_clusters.png")
plt.show()

print("\nCustomer Segmentation completed successfully.")
print("Models saved in models/")
print("Plots saved in outputs/plots/")


