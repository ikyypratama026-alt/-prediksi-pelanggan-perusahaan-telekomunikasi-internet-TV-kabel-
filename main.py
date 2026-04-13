import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense


# =========================
# STEP 1 - LOAD DATA
# =========================
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
print(df.head())


# =========================
# STEP 2 - PREPROCESSING
# =========================
df.drop("customerID", axis=1, inplace=True)

df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors='coerce')

df.dropna(inplace=True)


# =========================
# STEP 3 - ENCODING
# =========================
df = pd.get_dummies(df, drop_first=True)


# =========================
# STEP 4 - VISUALISASI
# =========================
plt.figure(figsize=(6, 4))
sns.countplot(x="Churn", data=df)
plt.title("Distribusi Churn")
plt.show()


# =========================
# STEP 5 - SPLIT X dan Y
# =========================
X = df.drop("Churn", axis=1)
Y = df["Churn"]


# =========================
# STEP 6 - NORMALISASI
# =========================
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)


# =========================
# STEP 7 - TRAIN TEST SPLIT
# =========================
X_train, X_test, Y_train, Y_test = train_test_split(
    X_scaled, Y, test_size=0.2, random_state=42
)


# =========================
# STEP 8 - MODEL ANN
# =========================
model = Sequential([
    Dense(10, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(10, activation='relu'),
    Dense(1, activation='sigmoid')
])


# =========================
# STEP 9 - COMPILE
# =========================
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)


# =========================
# STEP 10 - TRAINING
# =========================
history = model.fit(
    X_train, Y_train,
    epochs=20,   # biar cepat dulu
    validation_data=(X_test, Y_test)
)


# =========================
# STEP 11 - EVALUASI
# =========================
loss, acc = model.evaluate(X_test, Y_test)
print("Accuracy:", acc)


# =========================
# STEP 12 - PREDIKSI
# =========================
pred = model.predict(X_test)
pred = (pred > 0.5).astype(int)

print("Contoh hasil prediksi:")
print(pred[:10])


# =========================
# STEP 13 - SIMPAN MODEL
# =========================
model.save("model_ann.h5")
print("✅ Model berhasil disimpan sebagai model_ann.h5")
