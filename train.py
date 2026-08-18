import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# =========================
# 1. LOAD DATASET
# =========================

fake = pd.read_csv("data/Fake.csv")
true = pd.read_csv("data/True.csv")


# =========================
# 2. ADD LABELS
# =========================

fake["label"] = 0
true["label"] = 1


# =========================
# 3. COMBINE DATA
# =========================

data = pd.concat([fake, true], ignore_index=True)

data = data[["text", "label"]]

data = data.dropna()

data = data.sample(frac=1, random_state=42).reset_index(drop=True)


# =========================
# 4. SPLIT DATA
# =========================

X = data["text"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# =========================
# 5. TF-IDF
# =========================

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_df=0.7
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("TF-IDF conversion completed.")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# =========================
# 6. DEFINE MODELS
# =========================

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC()
}


# =========================
# 7. TRAIN & COMPARE
# =========================

results = []

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train_tfidf, y_train)

    predictions = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    results.append([
        name,
        accuracy,
        precision,
        recall,
        f1
    ])


# =========================
# 8. DISPLAY RESULTS
# =========================

results_df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ]
)

print("\n==============================")
print("MODEL COMPARISON")
print("==============================")

print(results_df.to_string(index=False))


# =========================
# 9. BEST MODEL
# =========================

best_model_name = results_df.loc[
    results_df["F1 Score"].idxmax(),
    "Model"
]

print("\nBest Model:", best_model_name)