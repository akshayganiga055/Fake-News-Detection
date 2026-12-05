# Fake-News-Detection
End-to-end Fake News Detection ML pipeline using TF-IDF and Ridge Classifier (~94% accuracy), deployed as an interactive Streamlit web app.
# Fake News Detection using Machine Learning

A supervised NLP text classification project that detects whether a news article is **Real** or **Fake** using TF-IDF vectorization and a Ridge Classifier, deployed with an interactive **Streamlit** web application.

## Project Highlights
- **Dataset:** Kaggle Fake and Real News Dataset (`Fake.csv` & `True.csv`, ~44,898 articles)
- **Feature Engineering:** Regex text cleaning (`title` + `text`) and `TfidfVectorizer`
- **Models Compared:** Ridge Classifier, Logistic Regression, and Complement Naive Bayes
- **Best Model:** Ridge Classifier — **94.0% Accuracy**, **0.948 Precision**, **0.946 Recall**
- **Web App:** Real-time Streamlit interface for verifying news headlines and article text

## How to Run Locally
```bash
pip install streamlit scikit-learn joblib pandas
streamlit run app.py
