# SMS Spam Detector

A text classifier that flags spam SMS messages.

## Results
Held-out test set of 1,035 messages (duplicates removed before splitting):

| Precision | Recall | F1 | False alarms | Missed spam |
|---|---|---|---|---|
| 0.968 | 0.924 | 0.945 | 4 of 904 | 10 of 131 |

The model is a linear SVM on word and character TF-IDF features, chosen by 5-fold cross-validation (F1: SVM 0.961, logistic regression 0.960, naive Bayes 0.950).

## Limitations
The data is old and English-only. In a manual check, the model **missed** a modern bank phishing message ("Your bank account is blocked. Update KYC at http://bit.ly/x today"). Do not rely on it as a security filter without recent, local data.

## Run it
Download [sms.tsv](https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv) (SMS Spam Collection) into `data/`, then:

```bash
pip install -r requirements.txt
python -m src.train
python -m src.predict "You won a free prize, call now"
python -m pytest
```
