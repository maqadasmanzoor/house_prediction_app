from flask import Flask, render_template, request
import pandas as pd

from model import model, scaler, model_columns, metrics, dropdown_options

app = Flask(__name__)

NUMERIC_FIELDS = [
    ("MSSubClass", "Building class", 60),
    ("LotArea", "Lot area (sq ft)", 8450),
    ("OverallCond", "Overall condition (1–10)", 5),
    ("YearBuilt", "Year built", 2003),
    ("YearRemodAdd", "Year remodelled", 2003),
    ("BsmtFinSF2", "Basement finished area 2 (sq ft)", 0),
    ("TotalBsmtSF", "Total basement area (sq ft)", 856),
]

CATEGORICAL_FIELDS = [
    ("MSZoning", "Zoning"),
    ("LotConfig", "Lot configuration"),
    ("BldgType", "Building type"),
    ("Exterior1st", "Exterior material"),
]

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error = None
    form_values = {}

    if request.method == "POST":
        try:
            # Read all form fields
            form_values = request.form.to_dict()

            # Build a one-row record with the original dataset's feature names
            row = {
                "MSSubClass": float(form_values["MSSubClass"]),
                "MSZoning": form_values["MSZoning"],
                "LotArea": float(form_values["LotArea"]),
                "LotConfig": form_values["LotConfig"],
                "BldgType": form_values["BldgType"],
                "OverallCond": float(form_values["OverallCond"]),
                "YearBuilt": float(form_values["YearBuilt"]),
                "YearRemodAdd": float(form_values["YearRemodAdd"]),
                "Exterior1st": form_values["Exterior1st"],
                "BsmtFinSF2": float(form_values["BsmtFinSF2"]),
                "TotalBsmtSF": float(form_values["TotalBsmtSF"]),
            }
            input_df = pd.DataFrame([row])

            # Apply the same get_dummies encoding as the notebook
            input_df = pd.get_dummies(
                input_df,
                columns=["MSZoning", "LotConfig", "BldgType", "Exterior1st"],
                drop_first=True
            )

            # Match the exact training columns, adding missing dummy columns as 0
            input_df = input_df.reindex(columns=model_columns, fill_value=0)

            # Apply the already-fitted scaler, then predict
            input_scaled = scaler.transform(input_df)
            prediction = float(model.predict(input_scaled)[0])

        except (KeyError, ValueError, TypeError) as exc:
            error = "Please complete every field using valid values. " + str(exc)

    return render_template(
        "index.html",
        prediction=prediction,
        error=error,
        numeric_fields=NUMERIC_FIELDS,
        categorical_fields=CATEGORICAL_FIELDS,
        dropdown_options=dropdown_options,
        form_values=form_values,
        metrics=metrics
    )

if __name__ == "__main__":
    app.run(debug=True)
