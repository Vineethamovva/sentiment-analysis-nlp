# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from wordcloud import WordCloud

# Sample dataset
data = {
    'review': [
        "Amazing product, loved it!",
        "Worst experience ever",
        "Very good quality",
        "Not worth the price",
        "Excellent service",
        "Terrible, will not buy again",
        "Great value for money",
        "Bad quality and poor service"
    ],
    'sentiment': [1, 0, 1, 0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    df['review'], df['sentiment'], test_size=0.3, random_state=42
)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train model
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# Predictions
y_pred = model.predict(X_test_vec)

# -------------------------------
# 📊 Accuracy Output
# -------------------------------
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
print(classification_report(y_test, y_pred))

# -------------------------------
# 📊 Confusion Matrix
# -------------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure()
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

for i in range(len(cm)):
    for j in range(len(cm[0])):
        plt.text(j, i, cm[i][j], ha='center', va='center')

plt.show()

# -------------------------------
# ☁️ Word Cloud (Positive Reviews)
# -------------------------------
positive_text = " ".join(df[df['sentiment'] == 1]['review'])
wordcloud_pos = WordCloud().generate(positive_text)

plt.figure()
plt.imshow(wordcloud_pos)
plt.axis("off")
plt.title("Positive Reviews Word Cloud")
plt.show()

# -------------------------------
# ☁️ Word Cloud (Negative Reviews)
# -------------------------------
negative_text = " ".join(df[df['sentiment'] == 0]['review'])
wordcloud_neg = WordCloud().generate(negative_text)

plt.figure()
plt.imshow(wordcloud_neg)
plt.axis("off")
plt.title("Negative Reviews Word Cloud")
plt.show()

# -------------------------------
# 🔍 Test Custom Input
# -------------------------------
sample = ["This product is really good"]
sample_vec = vectorizer.transform(sample)
print("Prediction:", model.predict(sample_vec))