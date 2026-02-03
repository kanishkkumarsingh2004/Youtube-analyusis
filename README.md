# YouTube Comments Sentiment Analysis

This is a Streamlit-based Python application that analyzes the sentiment of comments from a specified YouTube video using the VADER (Valence Aware Dictionary and sEntiment Reasoner) sentiment analysis tool. It fetches comments via the YouTube Data API and provides a detailed breakdown of sentiment scores, including positive, negative, neutral, and compound metrics.

## Features
- Input a YouTube video URL to fetch its comments.
- Analyze sentiment using VADER.
- Display summary statistics (average positive, negative, and compound scores).
- Show a detailed table of comments with individual sentiment scores.
- Visualize sentiment distribution with a bar chart.

## Prerequisites
- Python 3.7 or higher
- A Google Cloud account with a YouTube Data API key (see [Setup](#setup) below)
- Required Python packages (listed in [Installation](#installation))

## Installation
1. **Clone or Download the Repository**
   - Clone this repository or download the code to your local machine.

2. **Install Dependencies**
   Run the following command to install the required Python packages:
   ```bash
   pip install streamlit pandas vaderSentiment google-api-python-client