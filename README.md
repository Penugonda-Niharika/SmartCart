# 🛒 SmartCart Prism
### Customer Intelligence Engine | Machine Learning | Interactive Analytics

**Transform customer data into meaningful segments. Discover purchasing patterns. Make smarter marketing decisions.**

SmartCart Prism is an interactive machine learning application that uses **unsupervised learning to segment grocery retail customers based on their demographics, purchasing behaviour and spending patterns.**

Built with Python, Scikit-learn, Pandas, Plotly and Streamlit, the application transforms raw customer data into actionable customer insights through clustering, dimensionality reduction, interactive visualizations and customer segment prediction.

<p align="center">
  <a href="https://smartcart-kby7i7mdccsney9zrbj8mv.streamlit.app/">
    <img src="https://img.shields.io/badge/🚀_Live_Demo-Visit_SmartCart-2E7D32?style=for-the-badge" alt="Live Demo"/>
  </a>
  <a href="https://github.com/Penugonda-Niharika/SmartCart">
    <img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github" alt="GitHub Repository"/>
  </a>
</p>

---

## ✨ Project Overview

Understanding customer behaviour is essential for businesses to create effective marketing strategies and improve customer engagement.

However, raw customer data often contains missing values, different feature scales, categorical attributes and complex relationships.

SmartCart Prism addresses this challenge through a complete machine learning workflow:

- Data preprocessing and feature engineering.
- Categorical encoding and feature scaling.
- Dimensionality reduction using Principal Component Analysis (PCA).
- Customer segmentation using clustering algorithms.
- Segment profiling and behavioural analysis.
- Interactive customer exploration and visualization.
- Assigning new customers to existing segments.

The project works with a dataset containing **2,240 customer records** and identifies meaningful customer groups based on their purchasing behaviour.

## 🚀 Key Features

### 1. Interactive Analytics Dashboard
- View total customers and model performance metrics.
- Explore customer segment distributions.
- Understand the machine learning workflow.
- Monitor how clustering parameters influence the results.

### 2. Customer Data Explorer
- Explore the customer dataset.
- Identify missing values.
- Analyze numerical feature distributions.
- Visualize total spending across product categories.
- Examine relationships between numerical features using a correlation heatmap.

### 3. Machine Learning Segmentation Lab
Experiment with two clustering algorithms:

- **K-Means Clustering:** Groups customers based on their similarity in the reduced feature space.
- **Agglomerative Clustering:** Builds hierarchical customer groups using Ward linkage.

Additional capabilities:

- Select the number of customer segments.
- Explore customer clusters in an interactive 3D PCA visualization.
- Analyze the Elbow Method.
- Evaluate clustering quality using Silhouette Scores.

### 4. Customer Segment Intelligence
Understand the characteristics of different customer groups through:

- Average customer income.
- Total spending patterns.
- Customer age.
- Household characteristics.
- Purchasing behaviour.
- Marketing campaign response rates.

The application also provides suggested marketing strategies based on the identified customer segments.

### 5. Customer Segment Prediction
Enter a new customer profile, including demographics, income and purchasing behaviour.

The application processes the customer information and assigns the customer to the nearest existing segment centre in PCA space.

This helps explore where a new customer fits within the discovered customer groups.

### 6. Export Customer Insights
Download the segmented customer dataset as a CSV file for further analysis and reporting.

---

## 🧠 Machine Learning Workflow

SmartCart follows an end-to-end machine learning pipeline.

```text
       Raw Customer Dataset
                |
                v
       Data Preprocessing
                |
                v
       Handle Missing Values
                |
                v
        Feature Engineering
                |
                v
         Outlier Removal
                |
                v
        One-Hot Encoding
                |
                v
        Feature Scaling
        (StandardScaler)
                |
                v
      Dimensionality Reduction
                |
                v
          PCA (3D)
                |
                v
       Customer Clustering
                |
          +-----+------+
          |            |
          v            v
        K-Means   Agglomerative
          |       Clustering
          +-----+------+
                |
                v
       Customer Segments
                |
                v
        Segment Profiling
                |
                v
       Customer Intelligence
                |
                v
        Business Insights
```

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Clustering | K-Means, Agglomerative Clustering |
| Dimensionality Reduction | Principal Component Analysis (PCA) |
| Data Visualization | Plotly, Matplotlib |
| Web Application | Streamlit |
| Development | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |
| Deployment | Streamlit Community Cloud |

## 📊 Dataset

The project uses a grocery-retail customer marketing dataset containing **2,240 customer records**.

The dataset includes information about:

- Customer demographics.
- Annual income.
- Education and household characteristics.
- Product category spending.
- Purchase channels.
- Website visits.
- Promotional purchases.
- Previous marketing campaign responses.

### Feature Engineering

Several additional features are created to improve customer segmentation:

| Feature | Description |
|---|---|
| Age | Customer age |
| Customer_Tenure_Days | Customer relationship duration |
| Total_Spending | Combined spending across product categories |
| Total_Children | Number of children in the household |
| Living_With | Household classification |

Missing income values are handled using median imputation, and selected outliers are removed before model training.

## 📈 Model Evaluation

The Silhouette Score is used to evaluate how well-separated the discovered customer segments are.

For the default configuration (Agglomerative Clustering, k = 4), the reference experiment achieved a Silhouette Score of approximately **0.38**.

The reference K-Means experiment achieved approximately **0.40**.

These scores indicate that the customer groups have some meaningful structure, although overlap remains between certain segments.

**Note:** Clustering results and evaluation metrics can vary depending on the selected algorithm and number of clusters. The Elbow Method and Silhouette Analysis are provided as tools to explore suitable cluster counts.

## 📁 Project Structure

```text
SmartCart/
│
├── .github/
│   └── workflows/
│
├── .streamlit/
│   └── config.toml
│
├── assets/
│
├── data/
│   └── smartcart_customers.csv
│
├── notebooks/
│   └── smartcart.ipynb
│
├── src/
│   └── pipeline.py
│
├── tests/
│
├── app.py
├── requirements.txt
├── requirements-dev.txt
├── README.md
└── LICENSE
```

## ⚙️ Installation and Setup

Follow these steps to run SmartCart Prism locally.

### Prerequisites

- Python installed.
- Git installed.
- A code editor such as VS Code.

### 1. Clone the repository

```bash
git clone https://github.com/Penugonda-Niharika/SmartCart.git
```

### 2. Navigate to the project directory

```bash
cd SmartCart
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

** macOS / Linux:**

```bash
source .venv/bin/activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your default browser.

## ☁️ Deployment

SmartCart Prism is deployed using **Streamlit Community Cloud**.

You can access the live application here:

https://smartcart-kby7i7mdccsney9zrbj8mv.streamlit.app/

To deploy your own version:

1. Fork or upload the repository to GitHub.
2. Open Streamlit Community Cloud.
3. Connect your GitHub account.
4. Select the SmartCart repository.
5. Select the `main` branch.
6. Set the main file path to `app.py`.
7. Click Deploy.

## 🧪 Running Tests

Install the development dependencies:

```bash
pip install -r requirements-dev.txt
```

Run the test suite:

```bash
pytest
```

## 💡 Business Applications

The insights generated by SmartCart can help businesses explore opportunities such as:

- Designing customer-specific marketing campaigns.
- Understanding premium and budget-oriented customer groups.
- Identifying different purchasing patterns.
- Exploring customer engagement and campaign response.
- Developing customer retention strategies.
- Improving data-driven marketing decisions.

These are exploratory analytical insights, not guarantees of future customer behaviour.

## 🔮 Future Enhancements

Potential improvements for future versions include:

- Advanced customer recommendation systems.
- Customer lifetime value analysis.
- Purchase behaviour prediction.
- RFM (Recency, Frequency and Monetary) analysis.
- Automated marketing campaign recommendations.
- Customer churn analysis.
- Advanced dashboard filtering and reporting.

## 👩‍💻 Author

**Penugonda Niharika**

B.Tech Computer Science Engineering Student | Aspiring AI/ML Engineer

Interested in Artificial Intelligence, Machine Learning, Data Science and Software Development.

- GitHub: [Penugonda-Niharika](https://github.com/Penugonda-Niharika)
- Project Repository: [SmartCart](https://github.com/Penugonda-Niharika/SmartCart)
- Live Application: [SmartCart Prism](https://smartcart-kby7i7mdccsney9zrbj8mv.streamlit.app/)

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

<p align="center">
  <b>SmartCart Prism — Turning Customer Data into Customer Intelligence. 🛒</b>
</p>
