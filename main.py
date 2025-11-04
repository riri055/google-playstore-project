# main.py
# Google Play Store Apps + User Reviews Analysis

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# -------------------- LOAD DATASETS --------------------
apps = pd.read_csv(r"C:\google_playstore_project\googleplaystore.csv")
reviews = pd.read_csv(r"C:\google_playstore_project\googleplaystore_user_reviews.csv")

print("✅ Apps data loaded:", apps.shape)
print("✅ User reviews data loaded:", reviews.shape)

# -------------------- CLEANING --------------------
# Remove missing apps or categories
apps.dropna(subset=['App', 'Category'], inplace=True)

# Fill missing ratings with the mean
apps['Rating'] = apps['Rating'].fillna(apps['Rating'].mean())

# Clean Installs column (remove commas, plus signs, non-numeric text)
apps['Installs'] = (
    apps['Installs']
    .astype(str)
    .str.replace(',', '', regex=False)
    .str.replace('+', '', regex=False)
    .str.extract('(\d+)')        # extract only digits
    .astype(float)
)

# Clean Price column (remove $ sign, convert to numeric)
apps['Price'] = (
    apps['Price']
    .astype(str)
    .str.replace('$', '', regex=False)
    .replace('Everyone', '0')    # safety replacement
    .astype(float)
)

print("\n✅ Basic cleaning complete!")

# -------------------- EDA ON APPS DATA --------------------
print("\nTop 5 App Categories:")
print(apps['Category'].value_counts().head(5))

plt.figure(figsize=(10, 6))
sns.histplot(apps['Rating'], bins=20, kde=True)
plt.title("Distribution of App Ratings")
plt.xlabel("Rating")
plt.ylabel("Frequency")
plt.show()

plt.figure(figsize=(12, 8))
sns.countplot(y='Category', data=apps, order=apps['Category'].value_counts().index)
plt.title("Number of Apps by Category")
plt.xlabel("Count")
plt.ylabel("Category")
plt.show()

# -------------------- EDA ON USER REVIEWS --------------------
print("\nReview sample:")
print(reviews.head())

print("\nSentiment counts:")
print(reviews['Sentiment'].value_counts())

plt.figure(figsize=(8, 5))
sns.countplot(x='Sentiment', data=reviews, palette=['red', 'gray', 'green'])
plt.title("Sentiment Distribution in User Reviews")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.show()

# -------------------- MERGE DATASETS --------------------
merged = pd.merge(reviews, apps, on='App', how='inner')
print("\n✅ Merged data shape:", merged.shape)

# -------------------- INSIGHT: AVERAGE RATING PER SENTIMENT --------------------
avg_rating_by_sentiment = merged.groupby('Sentiment')['Rating'].mean()
print("\nAverage Rating by Sentiment:\n", avg_rating_by_sentiment)

plt.figure(figsize=(6, 4))
avg_rating_by_sentiment.plot(kind='bar', color=['red', 'gray', 'green'])
plt.title("Average Rating per Sentiment")
plt.ylabel("Average Rating")
plt.xticks(rotation=0)
plt.show()

print("\n🎉 Analysis complete!")

