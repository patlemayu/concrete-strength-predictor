import pandas as pd
df = pd.read_excel("Concrete_Data.xls")
print(df.head())
df.info()
print(df.describe())
print(df.isnull().sum())
print("Duplicate:",df.duplicated().sum())
import matplotlib.pyplot as plt
plt.scatter(df.iloc[:,3] /df.iloc[:,0],df.iloc[:,8])
plt.show()