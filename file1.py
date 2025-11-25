import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

df = sns.load_dataset("penguins")
print(df.head(10))

print(df.shape)
print(df.info())
print(df.dtypes)
print(df.describe())
print(df.describe(include="all"))
print(df.isnull().sum())


df = df.dropna()

print(df.species.value_counts())
print(df.island.value_counts())
print(df.sex.value_counts())


df.hist(figsize=(12, 8))
plt.show()

df.plot(kind='box', subplots=True, layout=(3, 2), figsize=(10, 12))
plt.show()


plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), cmap="wistia", annot=True)
plt.show()


sns.countplot(data=df, x="species", palette="ylOrRd")
plt.show()


sns.countplot(data=df, x="sex", palette="summer")
plt.show()


sns.countplot(data=df, x="island", palette="RdPu")
plt.show()


sns.countplot(data=df, x="sex", hue="specie", palette="rocket")
plt.show


sns.countplot(data=df, x="island", hue="specie", palette="husl")
plt.show()



sns.countplot(data=df, x="island", hue="sex", palette="spring")
plt.show()


sns.pairplot(data=df, hue="specie", palette="make")
plt.show()