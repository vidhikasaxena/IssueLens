
import joblib

from preprocessing import clean_text


model = joblib.load("models/classifier.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")


def explain_prediction(title, body):

    text = str(title) + " " + str(body)
    text = clean_text(text)

    text_tfidf = vectorizer.transform([text])

    prediction = model.predict(text_tfidf)[0]

    feature_names = vectorizer.get_feature_names_out()

    class_index = list(model.classes_).index(prediction)
    coefficients = model.coef_[class_index]

    contributions = (
        text_tfidf.toarray()[0] * coefficients
    )

    word_contributions = []

    for index, contribution in enumerate(contributions):

        if contribution > 0:
            word_contributions.append(
                (feature_names[index], contribution)
            )


    word_contributions.sort(
        key=lambda x: x[1],
        reverse=True
    )

    return prediction, word_contributions[:5]



if __name__ == "__main__":

    title = "Application crashes when uploading a file"

    body = """
    Whenever I try to upload a PDF file, the application
    crashes unexpectedly. This started happening after
    the latest update.
    """

    prediction, explanations = explain_prediction(
        title,
        body
    )

    print("Predicted Category:", prediction)

    print("\nWords supporting this prediction:")

    for word, contribution in explanations:
        print(f"{word}: {contribution:.4f}")
