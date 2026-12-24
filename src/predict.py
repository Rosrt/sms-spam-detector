"""Usage: python -m src.predict "your message" """
import sys

import joblib

if __name__ == "__main__":
    model = joblib.load("reports/model.joblib")
    print("spam" if model.predict([" ".join(sys.argv[1:])])[0] else "not spam")
