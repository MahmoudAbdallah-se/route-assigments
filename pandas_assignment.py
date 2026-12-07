# Name: Mahmoud Abdallah
# Assignment: Pandas (intro to programming)

import pandas as pd

df = pd.read_csv("company_data.csv")
print(df.head(10))
df.info()
print(df.isnull().sum())

df["Salary"] = df["Salary"].fillna(df["Salary"].median())
df["Bonus"] = df["Bonus"].fillna(0)

df[["First_Name", "Last_Name"]] = df["Employee_Name"].str.split(" ", n=1, expand=True)
df = df.drop("Employee_Name", axis=1)

Senior_IT = df[(df["Department"] == "IT") & (df["Experience"] > 8)]
print(Senior_IT)

def get_level(score):
    if score > 80:
        return "High"
    elif score >= 50:
        return "Medium"
    else:
        return "Low"

df["Performance_Level"] = df["Evaluation_Score"].apply(get_level)

print(df.groupby("Department")["Salary"].sum())
print(df.groupby("Department")["Evaluation_Score"].mean())

top5 = df.sort_values("Salary", ascending=False).head(5)
print(top5[["First_Name", "Last_Name", "Salary"]])

df.loc[df["Department"] == "Sales", "Salary"] = df.loc[df["Department"] == "Sales", "Salary"] * 1.10

df.to_csv("final_employee_report.csv", index=False)
print("saved")
