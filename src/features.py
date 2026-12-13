# This file creates the TF-IDF vectorizer that turns text into numbers.

from sklearn.feature_extraction.text import TfidfVectorizer


def create_vectorizer():
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),     # use single words and pairs of words
        max_features=20000      # keep the 20,000 most common words/pairs
    )
    return vectorizer
