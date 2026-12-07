# Name: Mahmoud Abdallah
# Assignment: Data Visualization & Preprocessing (Stroke Prediction)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample

df = pd.read_csv("healthcare-dataset-stroke-data.csv")
print(df.head())
df.info()
print(df.describe())

sns.countplot(x="stroke", data=df)
plt.title("Stroke distribution")
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
sns.countplot(x="gender", hue="stroke", data=df, ax=axes[0])
sns.countplot(x="work_type", hue="stroke", data=df, ax=axes[1])
sns.countplot(x="smoking_status", hue="stroke", data=df, ax=axes[2])
plt.show()

print(df["gender"].value_counts())
df = df[df["gender"] != "Other"]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
sns.histplot(df["age"], kde=True, ax=axes[0])
sns.histplot(df["avg_glucose_level"], kde=True, ax=axes[1])
sns.histplot(df["bmi"], kde=True, ax=axes[2])
plt.show()

num_cols = ["age", "avg_glucose_level", "bmi", "hypertension", "heart_disease", "stroke"]
plt.figure(figsize=(8, 6))
sns.heatmap(df[num_cols].corr(), annot=True, cmap="coolwarm")
plt.show()

print(df.isnull().sum())
df["bmi"] = df["bmi"].fillna(df["bmi"].median())
print(df.isnull().sum())

print("duplicates:", df.duplicated().sum())
df = df.drop_duplicates()

df = df.drop("id", axis=1)

sns.boxplot(x=df["avg_glucose_level"])
plt.show()

df["gender"] = df["gender"].map({"Male": 0, "Female": 1})
df["ever_married"] = df["ever_married"].map({"No": 0, "Yes": 1})
df["Residence_type"] = df["Residence_type"].map({"Rural": 0, "Urban": 1})

df = df.reset_index(drop=True)

df = pd.get_dummies(df, columns=["work_type", "smoking_status"], drop_first=True)
print(df.head())

X = df.drop("stroke", axis=1)
y = df["stroke"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

scaler = StandardScaler()
cols = ["age", "avg_glucose_level", "bmi"]
X_train[cols] = scaler.fit_transform(X_train[cols])
X_test[cols] = scaler.transform(X_test[cols])

print(y_train.value_counts())

train = X_train.copy()
train["stroke"] = y_train

majority = train[train["stroke"] == 0]
minority = train[train["stroke"] == 1]

minority_up = resample(minority, replace=True,
                       n_samples=len(majority), random_state=42)

train_balanced = pd.concat([majority, minority_up])
train_balanced = train_balanced.sample(frac=1, random_state=42)

X_train = train_balanced.drop("stroke", axis=1)
y_train = train_balanced["stroke"]

print(y_train.value_counts())

print("High risk patient: Ahmed, 72 years old, male, married, has hypertension and heart disease, avg glucose level around 220, bmi 32, former smoker, private job.")
print("Only about 5% of patients had a stroke, so the data is imbalanced.")
print("Age is the strongest factor, then heart disease, hypertension and glucose.")
print("bmi missing values were filled with the median.")
print("Glucose outliers were kept because they are real high-risk cases.")
print("Data was encoded, split 80/20, scaled (fit on train only) and the training set was balanced by oversampling.")
