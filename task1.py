import pandas as pd

train = pd.read_csv("aug_train.csv")
test = pd.read_csv("aug_test.csv")

print("Train shape:", train.shape)
print("Test shape:", test.shape)

print("\nTrain columns:")
print(train.columns)

print("\nTest columns:")
print(test.columns)

print("\nTrain information:")
train.info()

print("\nTest information:")
test.info()

print("\nMissing values in train:")
print(train.isnull().sum())

print("\nMissing values in test:")
print(test.isnull().sum())

print("\nDuplicate rows in train:")
print(train.duplicated().sum())

print("\nDuplicate rows in test:")
print(test.duplicated().sum())

print("\nUnique values in train:")
print(train.nunique())

print("\nTarget values:")
print(train["target"].value_counts())

print("\nTarget percentage:")
print(train["target"].value_counts(normalize=True) * 100)

print("\nNumerical columns:")
print(train.select_dtypes(include="number").columns)

print("\nCategorical columns:")
print(train.select_dtypes(include="object").columns)

print("\nNumerical data description:")
print(train.describe())
