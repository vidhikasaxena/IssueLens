
import joblib

from preprocessing import clean_text


model = joblib.load("models/classifier.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")


def predict_issue(title, body):

    text = str(title) + " " + str(body)

    text = clean_text(text)

    
    text_tfidf = vectorizer.transform([text])

    prediction = model.predict(text_tfidf)[0]

    probabilities = model.predict_proba(text_tfidf)[0]

    class_index = list(model.classes_).index(prediction)

    confidence = probabilities[class_index] * 100

    return prediction, confidence, probabilities


if __name__ == "__main__":

    title = "Application crashes when uploading a file"

    body = """
    Whenever I try to upload a PDF file, the application
    crashes unexpectedly. This started happening after
    the latest update.
    """

    prediction, confidence, probabilities = predict_issue(
        title,
        body
    )

    print("\nPredicted Category:", prediction)
    print(f"Confidence: {confidence:.2f}%")

    print("\nAll Category Probabilities:")

    for category, probability in zip(model.classes_, probabilities):
        print(f"{category}: {probability * 100:.2f}%")
