import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report
import joblib

print("--- Starting ML Training Process ---")

# ==========================================
# MODEL 1: SENTIMENT CLASSIFIER (Naïve Bayes)
# ==========================================
print("\nLoading Comments data for Model 1...")
comments_df = pd.read_csv('cleaned_comments.csv')

# Use a sample if the dataset is too huge, but 18k rows is fine for Naive Bayes
X_text = comments_df['Comment'].astype(str)
y_sentiment = comments_df['Sentiment']

# 1. Convert text to numbers
print("Vectorizing comment text...")
vectorizer_sentiment = TfidfVectorizer(max_features=5000, stop_words='english')
X_features = vectorizer_sentiment.fit_transform(X_text)

# 2. Split into Training and Testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X_features, y_sentiment, test_size=0.2, random_state=42)

# 3. Train the Naïve Bayes Model
print("Training Naïve Bayes Sentiment Model...")
model_nb = MultinomialNB()
model_nb.fit(X_train, y_train)

# 4. Evaluate
predictions_nb = model_nb.predict(X_test)
print(f"Model 1 (Sentiment) Accuracy: {accuracy_score(y_test, predictions_nb) * 100:.2f}%")

# 5. Save the model and vectorizer for the GUI
joblib.dump(model_nb, 'sentiment_model.pkl')
joblib.dump(vectorizer_sentiment, 'sentiment_vectorizer.pkl')
print("Model 1 saved successfully!")


# ==========================================
# MODEL 2: CATEGORY CLASSIFIER (SVM)
# ==========================================
print("\nLoading Videos data for Model 2...")
videos_df = pd.read_csv('cleaned_videos.csv')

X_title = videos_df['Title'].astype(str)
y_category = videos_df['Keyword']

# 1. Convert text to numbers
print("Vectorizing video titles...")
vectorizer_category = TfidfVectorizer(max_features=3000, stop_words='english')
X_title_features = vectorizer_category.fit_transform(X_title)

# 2. Split data
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_title_features, y_category, test_size=0.2, random_state=42)

# 3. Train the SVM Model
print("Training SVM Category Model...")
model_svm = LinearSVC(random_state=42)
model_svm.fit(X_train_c, y_train_c)

# 4. Evaluate
predictions_svm = model_svm.predict(X_test_c)
print(f"Model 2 (Category) Accuracy: {accuracy_score(y_test_c, predictions_svm) * 100:.2f}%")

# 5. Save the model and vectorizer for the GUI
joblib.dump(model_svm, 'category_model.pkl')
joblib.dump(vectorizer_category, 'category_vectorizer.pkl')
print("Model 2 saved successfully!")
print("\n--- Training Complete! ---")
