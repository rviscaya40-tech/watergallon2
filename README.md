# Water Gallon Delivery Ordering and Demand Monitoring System

Prototype. **The bundled data is synthetic (made up for demo), not real station records.**

## Run on your computer
    pip install -r requirements.txt
    streamlit run app.py

## Put it online
1. Create a GitHub repository and upload everything in this folder (keep the `data` and `.streamlit` folders).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Create an app: choose the repository, branch `main`, main file `app.py`, then Deploy.

## Limitation
New orders are kept only in the current browser session. Download the orders CSV before closing,
and upload it next time. Real use needs a database and user login.

## Files
- `app.py`: the app
- `requirements.txt`: libraries
- `data/sample_orders.csv`: synthetic demo dataset
- `.streamlit/config.toml`: colors
