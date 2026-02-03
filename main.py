import streamlit as st
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from googleapiclient.discovery import build
import re
from dotenv import load_dotenv
import os
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from collections import Counter

# Load environment variables
load_dotenv()

# Initialize VADER sentiment analyzer
analyzer = SentimentIntensityAnalyzer()

# YouTube API setup using environment variable
API_KEY = os.getenv("YOUTUBE_API")
youtube = build('youtube', 'v3', developerKey=API_KEY)

def get_video_id(url):
    """Extract video ID from YouTube URL"""
    pattern = r'(?:v=|\/)([0-9A-Za-z_-]{11}).*'
    match = re.search(pattern, url)
    return match.group(1) if match else None

def get_comments(video_id, max_results=100):
    """Fetch comments from YouTube video"""
    comments = []
    try:
        response = youtube.commentThreads().list(
            part='snippet',
            videoId=video_id,
            maxResults=max_results,
            textFormat='plainText'
        ).execute()

        for item in response['items']:
            comment = item['snippet']['topLevelComment']['snippet']['textDisplay']
            comments.append(comment)
            
    except Exception as e:
        st.error(f"Error fetching comments: {str(e)}")
    return comments

def analyze_sentiment(text):
    """Analyze sentiment using VADER"""
    scores = analyzer.polarity_scores(text)
    return scores

def generate_wordcloud(texts):
    """Generate word cloud from comments"""
    all_text = ' '.join(texts)
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(all_text)
    fig, ax = plt.subplots()
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis('off')
    return fig

def get_top_words(comments, n=10):
    """Get most frequent words from comments"""
    all_words = ' '.join(comments).lower().split()
    filtered_words = [word for word in all_words if word.isalpha()]
    word_counts = Counter(filtered_words)
    return word_counts.most_common(n)

def main():
    st.title("YouTube Comments Sentiment Analysis")
    st.write("Analyze the sentiment of comments from any YouTube video using VADER")

    # Sidebar for additional options
    with st.sidebar:
        st.header("Analysis Options")
        max_comments = st.slider("Maximum Comments to Analyze", 10, 500, 100)
        show_wordcloud = st.checkbox("Show Word Cloud", True)
        show_top_words = st.checkbox("Show Most Frequent Words", True)
        show_histogram = st.checkbox("Show Sentiment Histogram", True)

    # Input URL
    youtube_url = st.text_input("Enter YouTube Video URL", "")
    
    if youtube_url:
        video_id = get_video_id(youtube_url)
        
        if video_id:
            st.write(f"Analyzing video: {youtube_url}")
            
            # Get comments
            with st.spinner("Fetching comments..."):
                comments = get_comments(video_id, max_results=max_comments)
            
            if comments:
                st.success(f"Found {len(comments)} comments!")
                
                # Analyze sentiments
                sentiment_data = []
                for comment in comments:
                    scores = analyze_sentiment(comment)
                    sentiment_data.append({
                        'comment': comment,
                        'positive': scores['pos'],
                        'negative': scores['neg'],
                        'neutral': scores['neu'],
                        'compound': scores['compound']
                    })
                
                # Create DataFrame
                df = pd.DataFrame(sentiment_data)
                
                # Display results
                st.subheader("Sentiment Analysis Results")
                
                # Summary statistics
                col1, col2, col3, col4 = st.columns(4)
                avg_positive = df['positive'].mean()
                avg_negative = df['negative'].mean()
                avg_compound = df['compound'].mean()
                total_comments = len(df)
                
                col1.metric("Total Comments", total_comments)
                col2.metric("Average Positive", f"{avg_positive:.2f}")
                col3.metric("Average Negative", f"{avg_negative:.2f}")
                col4.metric("Average Compound", f"{avg_compound:.2f}")
                
                # Sentiment classification
                df['sentiment'] = pd.cut(df['compound'],
                                       bins=[-1, -0.05, 0.05, 1],
                                       labels=['Negative', 'Neutral', 'Positive'])
                
                # Sentiment distribution pie chart
                st.subheader("Sentiment Distribution")
                fig, ax = plt.subplots()
                df['sentiment'].value_counts().plot.pie(autopct='%1.1f%%', ax=ax)
                st.pyplot(fig)
                
                # Histogram of compound scores
                if show_histogram:
                    st.subheader("Sentiment Score Distribution")
                    fig, ax = plt.subplots()
                    df['compound'].hist(bins=20, ax=ax)
                    ax.set_xlabel("Compound Score")
                    ax.set_ylabel("Number of Comments")
                    st.pyplot(fig)
                
                # Word cloud visualization
                if show_wordcloud:
                    st.subheader("Word Cloud of Comments")
                    wordcloud_fig = generate_wordcloud(comments)
                    st.pyplot(wordcloud_fig)
                
                # Most frequent words
                if show_top_words:
                    st.subheader("Most Frequent Words")
                    top_words = get_top_words(comments)
                    word_df = pd.DataFrame(top_words, columns=['Word', 'Count'])
                    st.dataframe(word_df)
                
                # Display all comments with sentiments
                st.subheader("Detailed Comments Analysis")
                st.dataframe(df)
                
            else:
                st.warning("No comments found or error occurred.")
        else:
            st.error("Invalid YouTube URL")

if __name__ == "__main__":
    main()