# 🛒 Amazon Electronics Recommendation System

A full-stack ecommerce recommendation system built with Python Flask + HTML/JS.

## ✨ Features

- **Multiple Recommendation Algorithms**: Popularity-based, content-based filtering, and collaborative filtering
- **Real Product Database**: 100 Amazon Electronics products from real brands
- **Simulated User Behavior**: 300 users with 4,800+ ratings in 8 distinct preference clusters
- **Smart Search**: Keyword-based product discovery
- **Interactive UI**: Modal product details with similar product suggestions
- **Responsive Design**: Works on desktop and mobile browsers

## 📁 Project Structure

```
amazon_recommender/
├── app.py              ← Flask backend (API routes)
├── recommender.py      ← ML recommendation engine
├── generate_data.py    ← Run once to create dataset
├── requirements.txt    ← Python dependencies
├── data/
│   ├── electronics_product.csv
|   ├── products.csv    ← 100 Amazon Electronics products
│   └── ratings.csv     ← 4800+ user ratings (300 users)
└── templates/
    └── index.html      ← Full frontend UI
```

## 🚀 Quick Start

### Prerequisites
- Python 3.10 or higher
- VS Code (or any code editor)

### Installation

**Step 1:** Install Python dependencies
```bash
pip install -r requirements.txt
```

**Step 2:** Generate dataset (run once)
```bash
python generate_data.py
```

**Step 3:** Start the Flask application
```bash
python app.py
```

**Step 4:** Open in browser
Visit: `http://127.0.0.1:5000`

## 🤖 Algorithms Used

| Algorithm | Location | Description |
|---|---|---|
| **Popularity-Based** | Home page trending | Bayesian weighted average rating |
| **Content-Based Filtering** | "Similar Products" modal | Same category + nearest price |
| **User-Based Collaborative Filtering** | "For You" tab | Cosine similarity between user rating vectors |
| **Keyword Search** | Search tab | String matching on name/category/description |

## 📊 Dataset Overview

- **100 Products**: Real Amazon Electronics (Sony, Apple, Samsung, boAt, JBL, etc.)
- **300 Users**: Simulated with realistic preference clusters
- **4,800+ Ratings**: Generated with cluster-based behavioral patterns
- **8 User Clusters**: tech_lover, audiophile, gamer, home_user, student, photographer, budget_buyer, professional

## 🔌 API Endpoints

```
GET /api/popular           → Top-rated products
GET /api/products          → All products
GET /api/categories        → List of categories
GET /api/category/<cat>    → Products in a category
GET /api/product/<id>      → Single product with rating stats
GET /api/recommend/content/<id>    → Content-based similar products
GET /api/recommend/cf/<user_id>    → Collaborative filtering recommendations
GET /api/search?q=<query>          → Keyword search
```

## 🛠️ Tech Stack

- **Backend**: Python, Flask
- **Frontend**: HTML5, CSS3, JavaScript
- **Data Processing**: Pandas, NumPy
- **Machine Learning**: Scikit-learn (Cosine Similarity)
- **Data Format**: CSV

## 📝 License

This project is open source and available under the MIT License.

## 👤 Author

Created as a demonstration of ecommerce recommendation systems.

---

**Happy Recommending!** 🎉
