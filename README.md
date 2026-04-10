# OutriX Projects - Data Science Internship

This repository contains a collection of Data Science projects developed during my internship at **OutriX**. Each project focuses on solving a specific real-world problem using Machine Learning and interactive web interfaces.

## 🚀 Project Overview

### 1. Task 2: Movie Recommender System
A content-based recommendation engine that suggests similar movies based on user selection.
- **Algorithm:** Cosine Similarity
- **Interface:** Streamlit Web App
- **Logic:** Processes movie metadata (genres, keywords, cast, crew) to calculate similarity scores.

### 2. Task 4: House Price Prediction
A predictive model designed to estimate housing prices based on various features.
- **Algorithm:** Linear Regression
- **Evaluation:** Root Mean Squared Error (RMSE)
- **Features:** Automated data preprocessing and model training pipeline.

### 3. Task 5: Customer Segmentation
An unsupervised learning project to group customers based on purchasing behavior.
- **Algorithm:** K-Means Clustering
- **Evaluation:** Elbow Method for optimal cluster selection
- **Interface:** Visualization of customer segments.

---

## 📂 Folder Structure

```text
Outrix_projects/
├── task2_movie_recommender/      # Movie recommendation engine
│   ├── app.py                    # Streamlit interface
│   ├── recommender.py            # Core logic
│   └── data/                     # TMDB Datasets
├── task4_house_price/            # Regression model
│   ├── app.py                    # Streamlit interface
│   ├── model.py                  # Training script
│   └── preprocess.py             # Data cleaning
└── task5_customer_segmentation/  # Clustering project
    ├── app.py                    # Streamlit interface
    ├── clustering.py             # K-Means implementation
    └── Mall_Customers.csv        # Dataset
```

---

## 🛠 Tech Stack

- **Language:** Python 3.x
- **Libraries:** 
  - Data Manipulation: `Pandas`, `NumPy`
  - Machine Learning: `Scikit-learn`
  - Visualization: `Matplotlib`, `Seaborn`
  - Web Framework: `Streamlit`
- **Serialization:** `Pickle` (for saving models and similarity matrices)

---

## ⚙️ How to Run

### Prerequisites
Ensure you have Python installed. It is recommended to use a virtual environment.

```bash
# Clone the repository
git clone https://github.com/your-username/outrix_projects.git
cd outrix_projects

# Install dependencies (Example for common libraries)
pip install pandas numpy scikit-learn streamlit matplotlib seaborn
```

### Running the Apps

#### Movie Recommender
```bash
cd task2_movie_recommender
streamlit run app.py
```

#### House Price Prediction
```bash
cd task4_house_price
streamlit run app.py
```

#### Customer Segmentation
```bash
cd task5_customer_segmentation
streamlit run app.py
```

---

## 📊 Dataset Sources

- **Movie Recommender:** [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) from Kaggle.
- **House Price Prediction:** Custom dataset (provided/generated during internship).
- **Customer Segmentation:** [Mall Customers Dataset](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python).

---

## 📝 License
Distributed under the MIT License. See `LICENSE` for more information.
