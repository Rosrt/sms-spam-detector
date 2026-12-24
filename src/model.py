import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC


def load(path="data/sms.tsv"):
    """Load messages and drop duplicates, so none appears in both train and test."""
    df = pd.read_csv(path, sep="\t", names=["label", "text"], quoting=3)
    df = df.dropna().drop_duplicates(subset="text").reset_index(drop=True)
    df["spam"] = (df["label"] == "spam").astype(int)
    return df


def candidates():
    def features():
        return make_union(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True))

    return {
        "naive_bayes": make_pipeline(features(), MultinomialNB(alpha=0.1)),
        "logistic_regression": make_pipeline(
            features(), LogisticRegression(C=10, class_weight="balanced", max_iter=2000)),
        "linear_svm": make_pipeline(features(), LinearSVC(class_weight="balanced")),
    }
