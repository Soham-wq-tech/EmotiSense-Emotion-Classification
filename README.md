# 🧠 EmotiSense – Emotion Detection from Text

A full-stack NLP + Machine Learning project that classifies text into 6 human emotions.  
Built with Python, scikit-learn, NLTK, and Streamlit.

## 🎯 Features
- **Live Emotion Detection** – type any sentence and get instant results with confidence scores
- **3 ML Models** – Naive Bayes (BoW), Naive Bayes (TF-IDF), Logistic Regression
- **6 Emotions** – Sadness, Joy, Love, Anger, Fear, Surprise
- **Interactive EDA** – class distribution, word count analysis, sample data
- **Pipeline Visualizer** – trace text step-by-step through preprocessing
- **Model Analytics** – confusion matrix, classification report, accuracy comparison

## 🚀 Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 🛠️ Tech Stack
- **Language:** Python 3.10+
- **ML:** scikit-learn (Naive Bayes, Logistic Regression, TF-IDF, CountVectorizer)
- **NLP:** NLTK (stopwords, tokenization)
- **Visualization:** Plotly, Matplotlib, Seaborn
- **App:** Streamlit

## 📁 Project Structure
```
emotion_app/
├── app.py            # Main Streamlit app (all pages)
├── requirements.txt  # Python dependencies
└── README.md         # This file
```

## 📊 ML Pipeline
1. Text cleaning (lowercase, punctuation, numbers, emojis)
2. Stopword removal
3. Feature extraction (TF-IDF or BoW)
4. Model training & evaluation
5. Live inference with confidence scores
