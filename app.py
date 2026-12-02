import re
import nltk
import streamlit as st
from nltk.corpus import movie_reviews
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

st.set_page_config(
    page_title="MovieSentiment AI",
    page_icon="🎬",
    layout="centered"
)

st.markdown("""
<style>
    .main {max-width: 900px; padding-top: 2rem;}
    .hero {
        padding: 1.5rem; border-radius: 18px;
        background: linear-gradient(120deg, #25134b, #56318a);
        color: white; margin-bottom: 1.2rem;
    }
    .hero h1 {color: white; margin-bottom: .25rem;}
    .result {
        padding: 1rem; border-radius: 14px;
        background: rgba(128,128,128,.12);
        border: 1px solid rgba(128,128,128,.25);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Preparing the NLP model from movie reviews...")
def train_model():
    # Download the small, publicly available NLTK movie-review corpus.
    nltk.download("movie_reviews", quiet=True)

    file_ids = movie_reviews.fileids()
    texts = [movie_reviews.raw(file_id) for file_id in file_ids]
    labels = [movie_reviews.categories(file_id)[0] for file_id in file_ids]

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.20, random_state=42, stratify=labels
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=20000,
            sublinear_tf=True
        )),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, y_train)
    test_predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, test_predictions)

    # Refit on all available reviews after measuring held-out test accuracy.
    model.fit(texts, labels)
    return model, accuracy, len(texts)

def clean_for_display(text):
    return re.sub(r"\s+", " ", text).strip()

st.markdown("""
<div class="hero">
    <h1>🎬 MovieSentiment AI</h1>
    <p>Understand the opinion behind a movie review using Natural Language Processing.</p>
</div>
""", unsafe_allow_html=True)

st.write("Enter a movie review below. The model will classify it as **Positive** or **Negative**.")

try:
    model, accuracy, review_count = train_model()
except Exception as error:
    st.error("The model could not be prepared. Check your internet connection and try again.")
    st.exception(error)
    st.stop()

left, right = st.columns(2)
left.metric("Training reviews", f"{review_count:,}")
right.metric("Held-out test accuracy", f"{accuracy * 100:.1f}%")

examples = {
    "Choose an example (optional)": "",
    "Positive example": "The movie was fantastic. The acting was brilliant, the story was engaging, and I enjoyed every minute.",
    "Negative example": "This was a terrible movie. The plot was boring, the acting was weak, and I regret watching it."
}

chosen_example = st.selectbox("Try a sample review", list(examples.keys()))
default_text = examples[chosen_example]

review = st.text_area(
    "Your movie review",
    value=default_text,
    height=160,
    placeholder="Example: The story was wonderful and the performances were excellent..."
)

if st.button("Predict Sentiment", type="primary", use_container_width=True):
    if len(review.strip().split()) < 3:
        st.warning("Please enter a review containing at least three words.")
    else:
        prediction = model.predict([clean_for_display(review)])[0]
        probabilities = model.predict_proba([clean_for_display(review)])[0]
        class_names = list(model.classes_)
        confidence = float(probabilities[class_names.index(prediction)])

        st.markdown("---")
        st.subheader("Prediction")
        if prediction == "pos":
            st.success("😊 Positive sentiment")
        else:
            st.error("☹️ Negative sentiment")

        st.write(f"Model confidence: **{confidence * 100:.1f}%**")
        st.progress(confidence)
        st.caption("Confidence is the classifier's probability estimate, not a guarantee that the prediction is correct.")

with st.expander("How does this model work?"):
    st.markdown("""
    1. **Input:** The user enters a movie review.
    2. **Text preparation:** The review is converted to lowercase and processed by the text vectorizer.
    3. **TF-IDF:** Words and word pairs are converted into numerical features.
    4. **Classification:** Logistic Regression predicts the sentiment.
    5. **Output:** The application displays Positive or Negative with a model confidence estimate.

    The model is trained using NLTK's movie_reviews corpus, which contains labelled positive and negative movie reviews.
    """)
