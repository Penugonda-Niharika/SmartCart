# 🛒 SmartCart Prism: Customer Intelligence Engine

Unsupervised customer segmentation for a grocery retailer. It turns 2,240 raw customer records into four actionable segments and ships with an interactive **Streamlit** app.

**🔗 Live demo:** `<paste your Streamlit URL here>`

![Segments](assets/segments.png)

## What it does
- Cleans the data (income imputation, outlier removal) and engineers features: `Age`, `Customer_Tenure_Days`, `Total_Spending`, `Total_Children`, `Living_With`
- One-hot encodes, scales and reduces dimensions with **PCA (3 components)**
- Clusters with **Agglomerative (Ward)** or **K-Means**, k selectable in the app
- Profiles each segment and suggests a marketing playbook
- Scores a **new customer** by assigning them to the nearest segment centre
- Exports the segmented customer list as CSV

## Key findings (default: Agglomerative, k = 4)
| Segment | Customers | Avg income | Avg spend | Campaign response |
|---|---|---|---|---|
| Budget · Partnered | 905 | ~39.7k | ~222 | ~8% |
| Premium · Partnered | 534 | ~72.8k | ~1,237 | ~17% |
| Budget · Solo | 444 | ~37.0k | ~166 | ~14% |
| Premium · Solo | 353 | ~70.7k | ~1,190 | ~32% |

- Customers split first by **household type** (partnered vs. solo), then by **value tier** (income and spending).
- Premium solo customers respond to campaigns about four times as often as budget partnered ones.
- Silhouette score ≈ 0.38 (Agglomerative) / 0.40 (K-Means). Segments are meaningful but overlap, as is typical for behavioural data.

## Project structure
```
app.py                  Streamlit app
src/pipeline.py         Reusable preprocessing + clustering pipeline
data/                   smartcart_customers.csv
notebooks/smartcart.ipynb   Original exploration notebook
tests/                  Pipeline tests
.streamlit/config.toml  App theme
```

## Run locally
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push this repo to GitHub (public).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub and click **Create app**.
3. Choose the repo, branch `main`, main file `app.py`, then **Deploy**.

## Tests
```bash
pip install -r requirements-dev.txt
pytest
```

## Tech stack
Python · pandas · scikit-learn · Plotly · Matplotlib · Streamlit

## Dataset
2,240 customers with demographics, product spend, purchase channels and campaign response (`data/smartcart_customers.csv`).

## License
MIT
