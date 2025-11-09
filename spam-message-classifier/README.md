# SMS Spam Message Classifier

This project uses the SMS Spam Collection dataset from Kaggle to classify messages as **spam** or **ham (not spam)** using a TF-IDF vectorizer and a Multinomial Naive Bayes model.

## Files
- `spam_classifier_model.pkl` — Trained spam detection model  
- `vectorizer.pkl` — Text feature transformer  
- `Spam_Classifier.ipynb` — Google Colab notebook for training and testing  

## Dataset
[Kaggle: SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)

## Usage
Load the model and vectorizer:
```python
import joblib
model = joblib.load('spam_classifier_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

message = ["You won a free trip!"]
prediction = model.predict(vectorizer.transform(message))
print("SPAM" if prediction[0] == 1 else "HAM")
