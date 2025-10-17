# Sentiment Analyzer Engine

# 1. Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# 2. Load Dataset
# Replace 'dataset.csv' with your dataset containing 'text' and 'sentiment' columns
df = pd.read_csv('dataset.csv')
print(df.head())

# 3. Preprocessing (if needed)
df['text'] = df['text'].str.lower()  # convert text to lowercase

# 4. Split Dataset
X = df['text']
y = df['sentiment']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Vectorization
vectorizer = TfidfVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 6. Train Model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# 7. Predictions
y_pred = model.predict(X_test_vec)

# 8. Evaluate Model
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 9. Optional: Visualization
sns.countplot(x='sentiment', data=df)
plt.title('Sentiment Distribution')
plt.show()
