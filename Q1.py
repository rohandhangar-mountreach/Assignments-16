# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("insurance.csv")

# Q1. Display first 10 rows
print("First 10 Rows")
print(df.head(10))

# Q2. Basic Information
print("\nShape of Dataset")
print(df.shape)

print("\nDataset Information")
print(df.info())

print("\nStatistical Summary")
print(df.describe())

# Q3. Check Missing Values
print("\nMissing Values")
print(df.isnull().sum())

# Q4. Numerical and Categorical Columns
num_cols = df.select_dtypes(include=['int64','float64']).columns
cat_cols = df.select_dtypes(include=['object']).columns

print("\nNumerical Columns")
print(num_cols)

print("\nCategorical Columns")
print(cat_cols)

# Q5. Distribution Plots
for col in num_cols:
    plt.figure(figsize=(6,4))
    sns.histplot(df[col], kde=True)
    plt.title(f"Distribution of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.show()

# Q6. Count Plots
for col in cat_cols:
    plt.figure(figsize=(6,4))
    sns.countplot(x=df[col])
    plt.title(f"Count Plot of {col}")
    plt.xlabel(col)
    plt.ylabel("Count")
    plt.show()

# Q7. Correlation Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df[num_cols].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# Q8. Charges Analysis
print("\nAverage Charges:", df["charges"].mean())
print("Maximum Charges:", df["charges"].max())
print("Minimum Charges:", df["charges"].min())

print("\nAverage Charges by Smoker")
print(df.groupby("smoker")["charges"].mean())

# Q9. Boxplots
plt.figure(figsize=(6,4))
sns.boxplot(x="smoker", y="charges", data=df)
plt.title("Charges by Smoker")
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(x="sex", y="charges", data=df)
plt.title("Charges by Sex")
plt.show()

# Q10. Analysis Summary
print("\n----- Analysis Summary -----")
print("Average Age:", df["age"].mean())
print("Average BMI:", df["bmi"].mean())

print("\nCustomers by Region")
print(df["region"].value_counts())

print("\nObservation:")
print("- Smokers pay much higher insurance charges than non-smokers.")
print("- Region with highest customers is shown above.")
print("- Charges contain some high-value outliers.")