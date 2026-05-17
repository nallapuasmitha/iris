from pathlib import Path

import joblib
import numpy as np
from flask import Flask, render_template, request


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

app = Flask(__name__)
model = joblib.load(PROJECT_ROOT / "iris_model.pkl")
encoder = joblib.load(PROJECT_ROOT / "iris_label_encoder.pkl")


@app.route("/", methods=["GET", "POST"])
def index():
    values = {
        "sepal_length": "",
        "sepal_width": "",
        "petal_length": "",
        "petal_width": "",
    }
    prediction = None
    error = None

    if request.method == "POST":
        try:
            values = {
                "sepal_length": request.form.get("sepal_length", "").strip(),
                "sepal_width": request.form.get("sepal_width", "").strip(),
                "petal_length": request.form.get("petal_length", "").strip(),
                "petal_width": request.form.get("petal_width", "").strip(),
            }

            input_data = np.array(
                [[
                    float(values["sepal_length"]),
                    float(values["sepal_width"]),
                    float(values["petal_length"]),
                    float(values["petal_width"]),
                ]]
            )

            result = model.predict(input_data)
            prediction = encoder.inverse_transform(result)[0]
        except ValueError:
            error = "Enter valid numeric values for all flower measurements."

    return render_template(
        "index.html",
        values=values,
        prediction=prediction,
        error=error,
    )


if __name__ == "__main__":
    app.run(debug=True)
