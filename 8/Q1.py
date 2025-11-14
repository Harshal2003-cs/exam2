from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Load a lightweight version (only 3 small categories)
news = fetch_20newsgroups(subset='train',
                          categories=['sci.space', 'rec.sport.baseball', 'talk.politics.misc'],
                          remove=('headers', 'footers', 'quotes'),
                          download_if_missing=True)

print("Loaded categories:", news.target_names)

# Split data
X_train, X_test, y_train, y_test = train_test_split(news.data, news.target,
                                                    test_size=0.25, random_state=0)

# Text preprocessing
vector = CountVectorizer(stop_words='english')
X_train_counts = vector.fit_transform(X_train)

tfidf = TfidfTransformer()
X_train_tfidf = tfidf.fit_transform(X_train_counts)

# Train model
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# Test data transform + prediction
X_test_tfidf = tfidf.transform(vector.transform(X_test))
y_pred = model.predict(X_test_tfidf)

# Results
print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Predict sample text
sample = ["The new rocket launch was successful and reached orbit."]
sample_tfidf = tfidf.transform(vector.transform(sample))
print("Predicted category:", news.target_names[model.predict(sample_tfidf)[0]])
