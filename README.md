# Haven — House Price Prediction Web App

This project connects the uploaded `house_price_predictor(1).ipynb` model approach to a Flask HTML form.

## Files
- `model.py`: translates the notebook's data preparation, dummy encoding, train/test split, scaling and Linear Regression into a Python module.
- `app.py`: receives form inputs, applies the same dummy-column layout and scaler, and calls the trained model.
- `templates/index.html`: the web form and prediction result.
- `static/style.css`: page styling.
- `HousePricePrediction.csv`: dataset used by the notebook.

## Run locally
1. Clone this repository and open its folder in VS Code.
2. Install dependencies: `pip install -r requirements.txt`
3. Start the app: `python app.py`
4. Open `http://127.0.0.1:5000` in your browser.

The model is trained when `app.py` imports `model.py`.

## Important notes
- The model logic follows the notebook: it fills missing `SalePrice` with the mean, drops remaining null rows, uses `pd.get_dummies(..., drop_first=True)`, a 80/20 split with `random_state=0`, StandardScaler, and LinearRegression.
- The notebook's target-mean filling approach is preserved to match your code, although it means originally unlabeled rows contribute synthetic target values to training.
- The £ symbol is only a display choice; the dataset does not specify a currency.
- This folder has been assembled from the uploaded notebook and dataset, but runtime testing in your local Python environment is still needed.
