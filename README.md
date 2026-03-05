AI vs Human Review Detection System

A full-stack Machine Learning web application that classifies product reviews as AI-generated or Human-written using Natural Language Processing (NLP) and Logistic Regression.

Project Overview

With the rapid growth of AI-generated content, detecting synthetic reviews has become increasingly important for maintaining trust in online platforms.

This project builds an intelligent classifier that:

Processes textual review content

Extracts numerical and linguistic features

Applies sentiment analysis

Combines metadata signals like rating & helpfulness ratio

Predicts whether the review is AI-generated or written by a human

The system is deployed using a Flask backend and interactive frontend interface.


Tech Stack

Backend

Python

Flask

Flask-CORS

Scikit-learn

NLTK

spaCy

VADER Sentiment

NumPy

Pandas

Frontend

HTML

CSS

JavaScript (Fetch API)

Model Serialization

Pickle

Joblib

🧠 Machine Learning Pipeline
1️⃣ Text Preprocessing

Lowercasing

Contraction expansion

Stopword removal (NLTK)

Tokenization

Lemmatization (spaCy)

Punctuation removal

2️⃣ Feature Engineering

Text Features

TF-IDF Vectorization

Numerical Features

Review Length

Word Count

Average Word Length

Overall Rating (1–5)

Helpful Ratio (0–1)

Sentiment Score (VADER)

Sentiment Label Encoding

3️⃣ Model

Logistic Regression Classifier

Feature Scaling using preprocessing pipeline

Combined vectorized + numerical feature space

API Endpoints
🔹 GET /

Serves the frontend UI.

🔹 POST /predict