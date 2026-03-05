from flask import Flask, request, send_from_directory, jsonify
import pandas as pd
import numpy as np
import re
import nltk
import spacy
import pickle
import joblib
import os
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer as SIA
from flask_cors import CORS

# Initialize app
app = Flask(__name__, static_folder='.')
CORS(app)

# -- NLTK setup --
nltk.data.path.append(os.path.join(os.getcwd(), 'nltk_data'))
for resource in ['tokenizers/punkt', 'corpora/stopwords']:
    try:
        nltk.data.find(resource)
    except LookupError:
        try:
            nltk.download(resource.split('/')[-1])
        except:
            pass

stop_words = set(nltk.corpus.stopwords.words('english'))

# -- Load models / pipelines --
def load_pickle(path):
    if not os.path.exists(path):
        print(f"Warning: {path} not found.")
        return None
    with open(path, 'rb') as f:
        return pickle.load(f)

scaling_pipeline = load_pickle('scaling_pipeline.pkl')
vectorization_pipeline = load_pickle('vectorization_pipeline.pkl')

try:
    review_classifier_model = joblib.load('Review_classifier_LG.pkl')
except:
    review_classifier_model = None
    print("Warning: Review_classifier_LG.pkl not loaded")

analyzer = SIA()

try:
    nlp = spacy.load('en_core_web_sm')
except:
    nlp = None
    print("Warning: spaCy model not loaded")

contractions = {"can't": "cannot", "won't": "will not", "n't": " not", "'re": " are", "'s": " is", "'d": " would", "'ll": " will", "'t": " not", "'ve": " have", "'m": " am"}
_contractions_pattern = re.compile('({})'.format('|'.join(contractions.keys())), flags=re.IGNORECASE | re.DOTALL)

def expand_contractions(text):
    def expand_match(match):
        return contractions.get(match.group(0).lower(), match.group(0))
    return _contractions_pattern.sub(expand_match, text)

def preprocess_and_lemmatize(text):
    if not text: return ''
    text = expand_contractions(text.lower())
    text = re.sub(r'[^a-zA-Z\s]', '', text).strip()
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if t not in stop_words]
    if nlp:
        doc = nlp(' '.join(tokens))
        tokens = [token.lemma_ for token in doc if not token.is_stop and not token.is_punct]
    return ' '.join(tokens)

@app.route('/', methods=['GET'])
def serve_index():
    return send_from_directory('.', 'index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if review_classifier_model is None:
        return jsonify({'error': 'Model not loaded on server.'}), 500

    data = request.get_json(silent=True) or request.form or {}
    review_text = data.get('review_text', '')
    overall = int(data.get('overall', 5))
    helpful_ratio = float(data.get('helpful_ratio', 0.0))

    # Features
    word_list = review_text.split()
    word_count = len(word_list)
    avg_word_length = np.mean([len(w) for w in word_list]) if word_count > 0 else 0.0
    sentiment_score = analyzer.polarity_scores(review_text)['compound']
    sentiment_label = 2 if sentiment_score >= 0.05 else (0 if sentiment_score <= -0.05 else 1)

    num_df = pd.DataFrame([[len(review_text), helpful_ratio, word_count, avg_word_length, overall]],
                          columns=['reviewLength','helpful_ratio','wordCount','avgWordLength','overall'])

    scaled_features = scaling_pipeline.transform(num_df) if scaling_pipeline else num_df.values
    cleaned = preprocess_and_lemmatize(review_text)
    vectorized_text = vectorization_pipeline.transform([cleaned]).toarray() if vectorization_pipeline else np.zeros((1, 100))

    try:
        final_features = np.hstack((scaled_features, vectorized_text))
    except:
        final_features = np.concatenate([scaled_features.reshape(1, -1), np.array([[overall, sentiment_label]]), vectorized_text.reshape(1, -1)], axis=1)

    try:
        pred_value = int(review_classifier_model.predict(final_features)[0])
        probabilities = review_classifier_model.predict_proba(final_features)[0].tolist() if hasattr(review_classifier_model, "predict_proba") else None
        
        # FIXED: Correct indentation for 'label'
        label = "AI-generated" if pred_value == 1 else "Human-written"
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

    rating_map = {5: "Excellent", 4: "Very Good", 3: "Average", 2: "Poor", 1: "Very Poor"}
    rating_description = f"{rating_map.get(overall, 'Unknown')} Quality"
    helpful_percentage = round(helpful_ratio * 100)

    return jsonify({
        'prediction': label,
        'value': pred_value,
        'probabilities': probabilities,
        'rating_description': rating_description,
        'rating_value': overall,
        'helpful_percentage': helpful_percentage,
        'helpful_description': f"{helpful_percentage} out of 100 people found this helpful."
    }), 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)