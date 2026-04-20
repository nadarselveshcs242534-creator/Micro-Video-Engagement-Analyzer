import streamlit as st
import joblib
import pandas as pd
import plotly.express as px

# 1. Load the trained models and vectorizers
@st.cache_resource
def load_models():
    s_model = joblib.load('sentiment_model.pkl')
    s_vect = joblib.load('sentiment_vectorizer.pkl')
    c_model = joblib.load('category_model.pkl')
    c_vect = joblib.load('category_vectorizer.pkl')
    v_model = joblib.load('virality_model.pkl')
    k_encoder = joblib.load('keyword_encoder.pkl')
    return s_model, s_vect, c_model, c_vect, v_model, k_encoder

sentiment_model, sentiment_vectorizer, category_model, category_vectorizer, virality_model, keyword_encoder = load_models()

# 2. Build the User Interface (Set to wide for better charts)
st.set_page_config(page_title="Video Analytics Pro", layout="wide")
st.title("📈 Micro-Video Engagement Analyzer")

# Create Two Tabs
tab1, tab2 = st.tabs(["🔮 ML Predictor", "📊 Dataset Visualizations"])

# ==========================================
# TAB 1: THE ML PREDICTOR
# ==========================================
with tab1:
    st.markdown("Enter a simulated video title and viewer comment to predict its category, sentiment, and expected virality.")
    
    video_title = st.text_input("Enter Video Title:", placeholder="e.g., The best new smartphone of 2024!")
    video_comment = st.text_area("Enter a Sample Viewer Comment:", placeholder="e.g., I absolutely love this device, the camera is amazing.")

    if st.button("Analyze Content"):
        if video_title and video_comment:
            st.divider()
            
            # --- MODEL 1: SENTIMENT ---
            comment_vectorized = sentiment_vectorizer.transform([video_comment])
            sentiment_pred = sentiment_model.predict(comment_vectorized)[0]
            sentiment_map = {0.0: "🔴 Negative", 1.0: "⚪ Neutral", 2.0: "🟢 Positive"}
            final_sentiment = sentiment_map.get(sentiment_pred, "Unknown")

            # --- MODEL 2: CATEGORY ---
            title_vectorized = category_vectorizer.transform([video_title])
            category_pred = category_model.predict(title_vectorized)[0]
            
            # --- MODEL 3: VIRALITY ---
            title_length = len(video_title.split())
            try:
                encoded_category = keyword_encoder.transform([category_pred])[0]
                input_features = pd.DataFrame({'Title Length': [title_length], 'Keyword_Encoded': [encoded_category]})
                virality_pred = virality_model.predict(input_features)[0]
                expected_views = f"{int(virality_pred):,} Views"
            except ValueError:
                expected_views = "N/A"

            # Display Results
            st.subheader("Analysis Results:")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric(label="Predicted Category", value=category_pred.title())
            with col2:
                st.metric(label="Comment Sentiment", value=final_sentiment)
            with col3:
                st.metric(label="Expected Virality", value=expected_views)
        else:
            st.warning("Please enter both a title and a comment to run the analysis.")

# ==========================================
# TAB 2: DATASET VISUALIZATIONS
# ==========================================
with tab2:
    st.markdown("### Global Trends from Training Data")
    
    # Load the cleaned datasets for visualization
    try:
        videos_df = pd.read_csv('cleaned_videos.csv')
        comments_df = pd.read_csv('cleaned_comments.csv')
        
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            st.subheader("Content Categories")
            # Donut chart of video categories
            fig_pie = px.pie(videos_df, names='Keyword', hole=0.4, color_discrete_sequence=px.colors.sequential.Plasma)
            st.plotly_chart(fig_pie, use_container_width=True)

        with col_chart2:
            st.subheader("Audience Sentiment Distribution")
            # Map sentiment numbers to text for the chart
            sentiment_text_map = {0.0: "Negative", 1.0: "Neutral", 2.0: "Positive"}
            comments_df['Sentiment_Label'] = comments_df['Sentiment'].map(sentiment_text_map)
            
            # Bar chart
            sentiment_counts = comments_df['Sentiment_Label'].value_counts().reset_index()
            sentiment_counts.columns = ['Sentiment', 'Count']
            fig_bar = px.bar(sentiment_counts, x='Sentiment', y='Count', color='Sentiment', 
                             color_discrete_map={"Negative": "#EF553B", "Neutral": "#00CC96", "Positive": "#636EFA"})
            st.plotly_chart(fig_bar, use_container_width=True)

        st.divider()
        st.subheader("Views vs. Likes Correlation")
        st.markdown("This scatter plot shows the direct relationship between video views and likes across all categories.")
        
        # Scatter plot (using log scale because views can be huge)
        fig_scatter = px.scatter(videos_df, x='Views', y='Likes', color='Keyword', 
                                 hover_data=['Title'], log_x=True, log_y=True, opacity=0.7)
        st.plotly_chart(fig_scatter, use_container_width=True)

    except FileNotFoundError:
        st.error("Visualization error: 'cleaned_videos.csv' or 'cleaned_comments.csv' not found. Make sure they are in the same folder as app.py!")
