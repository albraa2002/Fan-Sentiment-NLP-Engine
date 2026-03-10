# 🦅 Fan Sentiment & Social Listening Engine (NLP)

## 📌 Project Overview
Understanding the "Voice of the Customer" (or in this case, the fans) is crucial for any brand. This project demonstrates the extraction of actionable insights from **unstructured social media data**. Using Natural Language Processing (NLP), I built a Social Listening Engine to analyze fan reactions following a major Al Ahly SC match, classifying text data to quantify public sentiment.

## 🚀 Key Business & Analytical Value
* **Unstructured Data Mining:** Processed and cleaned raw text data (tweets/comments), removing noise like URLs, tags, and special characters using Regex.
* **Sentiment Classification:** Deployed **NLTK's VADER** (Valence Aware Dictionary and sEntiment Reasoner) to calculate compound sentiment scores, accurately classifying fan reactions into Positive, Negative, and Neutral buckets.
* **Contextual Insights:** Segmented sentiment by specific topics (e.g., Coach, Referee, Tactics) to identify the exact drivers of public approval or backlash.
* **Virality & Engagement Tracking:** Built an interactive Plotly bubble chart correlating Sentiment Scores with Engagement (Likes/Retweets) to highlight the most "viral" opinions.

## 🛠️ Tech Stack
* **Language:** Python 3.x
* **NLP & Text Mining:** `NLTK`, `VADER Sentiment Analysis`, Regex (`re`)
* **Data Manipulation:** `Pandas`, `NumPy`
* **Data Visualization:** `Plotly` (Donut, Grouped Bars, Bubble Scatter), HTML/CSS Dark UI

## 👤 Author
**Albaraa Ehab**
* **Role:** Data Analyst / BI
