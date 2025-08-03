import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.datasets import load_iris

try:
    # Load Iris dataset
    iris_raw = load_iris()
    df = pd.DataFrame(data=iris_raw.data, columns=iris_raw.feature_names)
    df['species'] = pd.Categorical.from_codes(iris_raw.target, iris_raw.target_names)

    # Display first rows
    print("First 5 rows of dataset:")
    print(df.head())

    # Check structure
    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    # Describe numeric columns
    print("\nSummary statistics:")
    print(df.describe())

    # Grouping: average for each species
    print("\nMean by species:")
    print(df.groupby("species").mean())

    # Create output folder
    output_dir = "iris_plots"
    os.makedirs(output_dir, exist_ok=True)

    # Line plot (mock time series by index)
    plt.figure()
    df.groupby(df.index)["sepal length (cm)"].mean().plot(title="Average Sepal Length Over Index")
    plt.xlabel("Index")
    plt.ylabel("Sepal Length (cm)")
    plt.savefig(f"{output_dir}/line_plot.png")
    plt.close()

    # Bar chart: Average petal length per species
    plt.figure()
    df.groupby("species")["petal length (cm)"].mean().plot(kind="bar", title="Average Petal Length by Species")
    plt.ylabel("Petal Length (cm)")
    plt.savefig(f"{output_dir}/bar_chart.png")
    plt.close()

    # Histogram: Sepal Width
    plt.figure()
    df["sepal width (cm)"].plot(kind="hist", bins=20, title="Distribution of Sepal Width")
    plt.xlabel("Sepal Width (cm)")
    plt.savefig(f"{output_dir}/histogram.png")
    plt.close()

    # Scatter plot: Sepal vs Petal Length
    plt.figure()
    sns.scatterplot(data=df, x="sepal length (cm)", y="petal length (cm)", hue="species")
    plt.title("Sepal Length vs Petal Length")
    plt.savefig(f"{output_dir}/scatter_plot.png")
    plt.close()

    print(f"\n✅ Visualizations saved in folder: {output_dir}")

except FileNotFoundError:
    print("❌ File not found.")
except pd.errors.EmptyDataError:
    print("❌ File is empty or corrupted.")
except Exception as e:
    print(f"❌ An error occurred: {e}")
