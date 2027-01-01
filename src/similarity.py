
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from preprocessing import clean_text


df = pd.read_csv("dataset/duplicates/github_issues_clean.csv")


df["title_clean"] = df["title"].fillna("").apply(clean_text)
df["body_clean"] = df["body"].fillna("").apply(clean_text)


title_vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    min_df=1,
    sublinear_tf=True
)

body_vectorizer = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 2),
    min_df=1,
    sublinear_tf=True
)


title_vectors = title_vectorizer.fit_transform(df["title_clean"])
body_vectors = body_vectorizer.fit_transform(df["body_clean"])


def find_similar_issues(title, body, repo, top_n=5, exclude_url=None):

    new_title = clean_text(str(title))
    new_body = clean_text(str(body))

    new_title_vector = title_vectorizer.transform([new_title])
    new_body_vector = body_vectorizer.transform([new_body])

    repo_indices = df.index[df["repo"] == repo].tolist()

    if exclude_url:
        repo_indices = [
            i for i in repo_indices
            if df.loc[i, "url"] != exclude_url
        ]

    if not repo_indices:
        print(f"No historical issues found for {repo}.")
        return pd.DataFrame()

    title_scores = cosine_similarity(
        new_title_vector,
        title_vectors[repo_indices]
    ).flatten()

    body_scores = cosine_similarity(
        new_body_vector,
        body_vectors[repo_indices]
    ).flatten()

    scores = (
    0.4 * title_scores +
    0.6 * body_scores
)

    top_indices = scores.argsort()[::-1][:top_n]

    results = df.iloc[
        [repo_indices[i] for i in top_indices]
    ][["repo", "issue_number", "title", "url"]].copy()

    results["title_similarity"] = title_scores[top_indices]
    results["body_similarity"] = body_scores[top_indices]
    results["similarity_score"] = scores[top_indices]

    results = results.sort_values(
        by="similarity_score",
        ascending=False
    )

    return results.reset_index(drop=True)


if __name__ == "__main__":

    sample = df[
        (df["repo"] == "pallets/flask") &
        (df["issue_number"] == 6208)
    ].iloc[0]

    title = sample["title"]
    body = sample["body"]
    repo = sample["repo"]

    print("Input issue:")
    print("Title:", title)
    print("URL:", sample["url"])

    results = find_similar_issues(
        title,
        body,
        repo,
        exclude_url=sample["url"]
    )

    print("\nTop similar issues:\n")

    for _, issue in results.iterrows():

        print("Issue:", issue["title"])
        print("Title similarity:",
              f'{issue["title_similarity"]:.2%}')
        print("Body similarity:",
              f'{issue["body_similarity"]:.2%}')
        print("Combined similarity:",
              f'{issue["similarity_score"]:.2%}')
        print("URL:", issue["url"])
        print("-" * 60)
