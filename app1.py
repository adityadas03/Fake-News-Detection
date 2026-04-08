import streamlit as st
import pickle
import re
import matplotlib.pyplot as plt
import numpy as np

# -------------------------------
# Load Models (Cached)
# -------------------------------
@st.cache_resource
def load_models():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

model, vectorizer = load_models()

# -------------------------------
# Text Preprocessing Function
# -------------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)       # Remove URLs
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # Remove special characters
    text = re.sub(r'\s+', ' ', text).strip() # Remove extra spaces
    return text

# -------------------------------
# Streamlit Page Config
# -------------------------------
st.set_page_config(
    page_title="AI Fake News Detector",
    page_icon="🕵️",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stButton > button {
        background: linear-gradient(45deg, #FF6B6B, #4ECDC4);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.5rem 2rem;
        font-weight: bold;
        font-size: 1.1em;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0,0,0,0.3);
    }
    .stTextArea > label {
        font-size: 1.2em;
        color: #1f77b4;
        font-weight: bold;
    }
    .metric-label {
        color: #333 !important;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------
# Enhanced Header & UI Layout
# -------------------------------
# Header container with background
header_col1, header_col2 = st.columns([1, 3])

with header_col1:
    st.image("icons8-fake-news-64(1).png", width=100)

with header_col2:
    st.markdown("""
    <h1 style='color: #1f77b4; font-size: 3.5em; margin-bottom: 0;'>📰 AI Fake News Detector</h1>
    <p style='color: #666; font-size: 1.4em; margin-top: 0;'>Powered by Machine Learning • Instant Analysis</p>
    """, unsafe_allow_html=True)

# Sidebar with info & examples
with st.sidebar:
    st.header("⚙️ App Info")
    st.info("**Model:** Logistic Regression\n**Features:** TF-IDF\n**Status:** Ready")
    
    st.subheader("📝 Quick Examples")
    example1 = st.text_area("Genuine Sample", "Local authorities confirm election results with no irregularities.", height=60, key="ex1")
    example2 = st.text_area("Fake Sample", "BREAKING: Secret government plot exposed by whistleblower!", height=60, key="ex2")
    
    if st.button("🔥 Use Example 1", key="use1"):
        st.session_state.news_input = example1
    if st.button("🚨 Use Example 2", key="use2"):
        st.session_state.news_input = example2

st.divider()

# Enhanced subtitle & input
col1, col2 = st.columns([4, 1])
with col1:
    news_input = st.text_area(
        "📝 News Content", 
        placeholder="Enter title + full article text here for best accuracy...", 
        height=250,
        key="main_input"
    )
# Sync sidebar examples to main input
if 'news_input' in st.session_state:
    news_input = st.session_state.news_input

with col2:
    st.metric("Words", len(news_input.split()) if news_input else 0)
    st.metric("Chars", len(news_input) if news_input else 0)

st.divider()

# Styled Analyze Button
if st.button("🚀 **ANALYZE NEWS** 🚀", type="primary", use_container_width=True, help="Click to detect fake news patterns"):
    
    if not news_input.strip():
        st.warning("⚠️ Please enter some text to analyze.")
        st.stop()

    # Input validation
    word_count = len(news_input.split())
    if word_count < 20:
        st.warning(f"⚠️ Short input ({word_count} words) may reduce accuracy. Aim for 50+ words.")
    
    with st.spinner("🔍 Analyzing linguistic patterns and ML prediction..."):
        # Preprocess
        cleaned_input = clean_text(news_input)
        transformed_input = vectorizer.transform([cleaned_input])
        
        # Prediction
        prediction = model.predict(transformed_input)[0]
        probabilities = model.predict_proba(transformed_input)[0]
        fake_prob = probabilities[0] * 100
        real_prob = probabilities[1] * 100
        confidence_pct = max(fake_prob, real_prob)

        # Confidence Level
        if confidence_pct > 85:
            level = "🟢 High"
        elif confidence_pct > 65:
            level = "🟡 Medium"
        else:
            level = "🔴 Low"

    st.divider()

    # -------------------------------
    # Enhanced Result Display
    # -------------------------------
    st.markdown("## 🎯 **ANALYSIS RESULTS**")

    # Prediction Badge
    if prediction == 1:
        st.success("✅ **GENUINE NEWS**")
        color = "green"
        verdict = "Real"
    else:
        st.error("🚨 **FAKE NEWS**")
        color = "red"
        verdict = "Fake"

    # Probability Pie Chart
    fig, ax = plt.subplots()
    labels = ['Fake', 'Genuine']
    sizes = [fake_prob, real_prob]
    colors = ['#ff9999','#66b3ff']
    explode = (0.1, 0)  
    ax.pie(sizes, explode=explode, labels=labels, colors=colors,
           autopct='%1.1f%%', shadow=True, startangle=90)
    ax.axis('equal')
    st.pyplot(fig)

    # Metrics Row
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Verdict", verdict, delta=None)
    with col2:
        st.metric("Confidence", f"{confidence_pct:.1f}%", delta=None)
    with col3:
        st.metric("Level", level, delta=None)

    st.progress(max(fake_prob, real_prob)/100)

    st.info(f"ℹ️ **{level} confidence**: Model certainty based on linguistic patterns matching training data.")
    st.caption(f"Fake: {fake_prob:.1f}% | Genuine: {real_prob:.1f}%")
    
    # -------------------------------
    # History & Feedback (inside scope)
    # -------------------------------
    if 'history' not in st.session_state:
        st.session_state.history = []
    
    # Save to history
    history_entry = {
        'text': news_input[:100] + "..." if len(news_input) > 100 else news_input,
        'verdict': "Real" if prediction == 1 else "Fake",
        'confidence': f"{confidence_pct:.1f}%",
        'fake_prob': fake_prob,
        'real_prob': real_prob,
        'timestamp': st.session_state.get('run_count', 0)
    }
    st.session_state.history.append(history_entry)
    st.session_state.run_count = st.session_state.get('run_count', 0) + 1
    
    # Feedback buttons
    col_fb1, col_fb2 = st.columns(2)
    with col_fb1:
        if st.button("👍 Helpful", key="helpful"):
            st.session_state.feedback = "helpful"
            st.success("Thanks! 👍")
    with col_fb2:
        if st.button("👎 Not Helpful", key="not_helpful"):
            st.session_state.feedback = "not_helpful"
            st.error("Sorry! 👎")

# -------------------------------
# Explanation Section
# -------------------------------
with st.expander("🔍 How this system works"):
    st.write("""
    - Uses **TF-IDF Vectorization** to convert text into numerical features  
    - Applies **Logistic Regression** for classification  
    - Trained on labeled dataset of real and fake news  
    - Outputs prediction along with confidence score  
    """)

# -------------------------------
# Footer
# -------------------------------
st.divider()
st.caption("🚀 Deployment Ready | Built using Machine Learning")
st.caption("💡 Tip: Use complete news articles (title + content) for best results.")