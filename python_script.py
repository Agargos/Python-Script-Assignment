#  Assignment: Data Analysis and Visualization with Pandas & Matplotlib

# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# --------------------------------------------
# Task 1: Load and Explore the Dataset
# --------------------------------------------

try:
    # Load Iris dataset
    iris = load_iris(as_frame=True)
    df = iris.frame  # Convert to pandas DataFrame
    print("✅ Dataset loaded successfully!\n")
except Exception as e:
    print(f"❌ Error loading dataset: {e}")

# Display first few rows
print("🔎 First 5 rows of the dataset:")
print(df.head(), "\n")

# Explore structure
print("📊 Dataset Info:")
print(df.info(), "\n")

print("🕵️ Missing values per column:")
print(df.isnull().sum(), "\n")

# Clean dataset (no missing values here, but let's demonstrate fillna)
df = df.fillna(method="ffill")

# --------------------------------------------
# Task 2: Basic Data Analysis
# --------------------------------------------

# Descriptive statistics
print("📈 Summary statistics:")
print(df.describe(), "\n")

# Grouping: mean petal length per species
grouped = df.groupby("target")["petal length (cm)"].mean()
print("🌸 Average petal length per species:")
for idx, val in grouped.items():
    print(f"{iris.target_names[idx]}: {val:.2f}")

# Observations
print("\n🔍 Observations:")
print("- Dataset has 150 samples and 5 columns.")
print("- No missing values after cleaning.")
print("- Petal length clearly increases from Setosa → Versicolor → Virginica.\n")

# --------------------------------------------
# Task 3: Data Visualization
# --------------------------------------------

sns.set(style="whitegrid")

# 1. Line Chart (trend of sepal length by sample index)
plt.figure(figsize=(8, 5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length", color="blue")
plt.title("Trend of Sepal Length Across Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart (average petal length per species)
plt.figure(figsize=(8, 5))
sns.barplot(x=iris.target_names, y=grouped.values, palette="viridis")
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram (distribution of sepal width)
plt.figure(figsize=(8, 5))
plt.hist(df["sepal width (cm)"], bins=15, color="skyblue", edgecolor="black")
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot (Sepal length vs Petal length, colored by species)
plt.figure(figsize=(8, 5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", 
                hue=df["target"], palette="Set1", s=70)
plt.title("Sepal Length vs Petal Length by Species")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species", labels=iris.target_names)
plt.show()
