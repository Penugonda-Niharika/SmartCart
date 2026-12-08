# SmartCart Prism — UI refresh

This UI refresh keeps the existing `src/pipeline.py`, dataset, and model logic. It replaces the Streamlit front end with a responsive customer-intelligence dashboard.

## Files to replace

- Replace the repository-root `app.py` with the supplied `app.py`.
- Replace `.streamlit/config.toml` with the supplied `.streamlit/config.toml`.
- Keep `src/pipeline.py`, `data/smartcart_customers.csv`, and `requirements.txt` unchanged.

## Run locally (Windows)

```powershell
pip install -r requirements.txt
streamlit run app.py
```

## Deploy

Commit and push the two replacement files to the `main` branch. In Streamlit Community Cloud, keep the main file path set to `app.py`. The app will rebuild after the commit.

## What changed

- New SmartCart visual identity with a forest-green palette, refined typography, card-based layout, and responsive styling.
- Overview dashboard with KPI summaries, customer mix, spend comparison, and automatically generated segment insights.
- Customer Explorer with segment, age, income, and customer-ID filters plus CSV export.
- Segmentation Studio with interactive 3D PCA, elbow, silhouette, and explained-variance charts.
- Segment Intelligence with product-category analysis, segment comparisons, suggested playbooks, and segment export.
- Customer Match form with nearest-segment prediction and a profile summary.

No external API key or paid service is required. The app continues to read the existing local CSV dataset.
