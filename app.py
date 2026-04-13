from flask import Flask, render_template, request
import numpy as np
from tensorflow.keras.models import load_model

app = Flask(__name__)

# =========================
# LOAD MODEL
# =========================
model = load_model("model_ann.h5")


# =========================
# HALAMAN UTAMA
# =========================
@app.route("/")
def home():
    return render_template("index.html")


# =========================
# PREDIKSI
# =========================
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Ambil input dari form (harus angka)
        data = [float(x) for x in request.form.values()]

        # Ubah ke array
        data = np.array(data)

        # 🔥 Sesuaikan jumlah fitur dengan model
        full_data = np.zeros((1, model.input_shape[1]))
        full_data[0, :len(data)] = data

        # Prediksi
        prediction = model.predict(full_data)

        # Hasil
        result = "⚠️ Churn" if prediction[0][0] > 0.5 else "✅ Tidak Churn"

    except:
        result = "❌ Input harus berupa angka!"

    return render_template("index.html", prediction_text=result)


# =========================
# RUN APP
# =========================
if __name__ == "__main__":
    app.run(debug=True)
