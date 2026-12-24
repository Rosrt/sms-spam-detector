"""Select by cross-validation, then test once. Run: python -m src.train"""
import json

import joblib
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from src.model import candidates, load


def main():
    df = load()
    x_train, x_test, y_train, y_test = train_test_split(
        df.text, df.spam, test_size=0.2, stratify=df.spam, random_state=42)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    scores = {n: round(float(cross_val_score(m, x_train, y_train, cv=cv, scoring="f1").mean()), 3)
              for n, m in candidates().items()}
    best = max(scores, key=scores.get)
    model = candidates()[best].fit(x_train, y_train)
    pred = model.predict(x_test)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_test, pred).ravel())
    results = {
        "messages_after_dedup": len(df), "cv_f1": scores, "selected": best,
        "test": {"precision": round(float(precision_score(y_test, pred)), 3),
                 "recall": round(float(recall_score(y_test, pred)), 3),
                 "f1": round(float(f1_score(y_test, pred)), 3),
                 "true_ham": tn, "false_alarms": fp, "missed_spam": fn, "caught_spam": tp},
    }
    with open("reports/metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    joblib.dump(model, "reports/model.joblib")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
