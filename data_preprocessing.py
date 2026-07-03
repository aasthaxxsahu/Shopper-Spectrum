import pandas as pd

#overview
# Load the dataset
df = pd.read_csv("data/online_retail.csv", encoding="ISO-8859-1")

print("=" * 60)
print("ONLINE RETAIL DATASET")
print("=" * 60)

# Shape
print("\nDataset Shape:")
print(df.shape)

# Columns
print("\nColumns:")
print(df.columns.tolist())

# Data Types
print("\nData Types:")
print(df.dtypes)

# Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate Rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# First 5 Rows
print("\nFirst 5 Rows:")
print(df.head())
import pandas as pd

#preprocessing
# Load dataset
df = pd.read_csv("data/online_retail.csv", encoding="ISO-8859-1")

print("=" * 60)
print("DATA PREPROCESSING")
print("=" * 60)

print("\nOriginal Shape:", df.shape)

# -----------------------------
# Remove missing CustomerID
# -----------------------------
df = df.dropna(subset=["CustomerID"])
print("After removing missing CustomerID:", df.shape)

# -----------------------------
# Remove cancelled invoices
# -----------------------------
df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
print("After removing cancelled invoices:", df.shape)

# -----------------------------
# Remove zero/negative Quantity
# -----------------------------
df = df[df["Quantity"] > 0]
print("After removing invalid Quantity:", df.shape)

# -----------------------------
# Remove zero/negative UnitPrice
# -----------------------------
df = df[df["UnitPrice"] > 0]
print("After removing invalid UnitPrice:", df.shape)

# -----------------------------
# Remove duplicate rows
# -----------------------------
df = df.drop_duplicates()
print("After removing duplicates:", df.shape)

# -----------------------------
# Create TotalAmount column
# -----------------------------
df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]

print("\nFinal Shape:", df.shape)

# Save cleaned dataset
df.to_csv("outputs/cleaned_data/cleaned_online_retail.csv", index=False)

print("\n✅ Cleaned dataset saved successfully!")