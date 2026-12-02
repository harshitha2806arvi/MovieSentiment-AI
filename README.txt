# MovieSentiment AI — NLP Assignment

A small Streamlit web application that classifies a movie review as Positive or Negative.

## Requirements
- Windows 10/11
- Python 3.10 or newer (Python 3.13 is fine)
- Internet connection for the first run (to install packages and download the NLTK corpus)

## Setup on Windows

Open Command Prompt in this folder and run:

```bat
py -3.13 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If `py -3.13` is not available, use `py -3` instead.

The app opens in your browser, usually at http://localhost:8501.

## How it works
- Dataset: NLTK `movie_reviews` corpus (labelled positive and negative reviews).
- Feature extraction: TF-IDF with unigrams and bigrams.
- Classifier: Logistic Regression.
- Evaluation: 20% held-out test split; the displayed accuracy is measured before refitting the model on the complete corpus.
- Interface: Streamlit.

## Important notes for the report
- The displayed accuracy is measured on a held-out split from this corpus; it is not a guarantee of performance on every movie review.
- The confidence value is the model's probability estimate and is not a guarantee of correctness.
- Mention the dataset and its source clearly in your report.
- NLTK corpus information: https://www.nltk.org/howto/corpus.html
