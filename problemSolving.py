# Sentiment Analysis on Social Media Feedback Dataset
# ---------------------------------------------------
# This program loads a CSV file, cleans text data, and performs sentiment analysis.

import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from textblob import TextBlob

# Download necessary NLTK resources
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')   # Added to fix LookupError
nltk.download('wordnet')

# Load dataset
data = pd.read_csv("problemSolving/user_complaints.csv")

# Detect the best column containing text (e.g., feedback, comment, tweet)
text_column = None
possible_cols = ['text', 'tweet', 'feedback', 'comment', 'review', 'message']

for col in data.columns:
    if col.lower() in possible_cols:
        text_column = col
        break

if not text_column:
    # Fallback: pick the first object column with long text
    object_cols = data.select_dtypes(include='object').columns
    text_column = max(object_cols, key=lambda c: data[c].astype(str).str.len().mean())

print(f"Using text column: {text_column}")

# Drop missing values in the text column
data = data.dropna(subset=[text_column])

# Initialize tools
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Text preprocessing function
def preprocess(text):
    text = str(text).lower()
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w.isalpha() and w not in stop_words]
    return " ".join(tokens)

# Apply preprocessing
data['clean_text'] = data[text_column].apply(preprocess)

# Sentiment analysis using TextBlob
data['polarity'] = data['clean_text'].apply(lambda x: TextBlob(x).sentiment.polarity)
data['sentiment'] = data['polarity'].apply(
    lambda x: 'Positive' if x > 0 else ('Negative' if x < 0 else 'Neutral')
)

# Show few results
print("\nSample Sentiment Analysis Results:")
print(data[[text_column, 'sentiment']].head())

# Count of sentiment classes
print("\nSentiment Distribution:")
print(data['sentiment'].value_counts())

# Save the output to a new CSV
data.to_csv("social_media_feedback_results.csv", index=False)
print("\n Sentiment analysis completed! Results saved as 'social_media_feedback_results.csv'")
