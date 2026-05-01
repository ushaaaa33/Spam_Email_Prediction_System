import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import re
from predict import predict_spam

# ════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩",
    layout="wide"
)

# ── Clean text helper ─────────────────────────────────────────
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ── Load dataset (cached so it loads only once) ───────────────
@st.cache_data
def load_data():
    df = pd.read_csv("spam.csv", encoding="latin-1")
    df = df[["v1", "v2"]]
    df.columns = ["label", "message"]
    df["clean_text"] = df["message"].apply(clean_text)
    return df

df = load_data()

# ════════════════════════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════════════════════════
st.sidebar.image("https://img.icons8.com/color/96/spam.png", width=80)
st.sidebar.title("📩 SMS Spam Detector")
st.sidebar.markdown("**Model:** SVM (Linear Kernel)")
st.sidebar.markdown("**Vectorizer:** TF-IDF (5000 features)")
st.sidebar.markdown("**Train Accuracy:** 99.54%")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    ["🏠 Predict", "☁️ Word Cloud", "📊 Data Overview", "📈 Model Info"]
)

# ════════════════════════════════════════════════════════════
#  PAGE 1 — PREDICT
# ════════════════════════════════════════════════════════════
if page == "🏠 Predict":

    st.title("📩 SMS Spam Prediction System")
    st.write("Powered by **SVM Algorithm** with **TF-IDF Vectorization**")
    st.markdown("---")

    # -- Top metrics --
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📨 Total Messages", len(df))
    col2.metric("🚫 Spam",  len(df[df["label"] == "spam"]))
    col3.metric("✅ Ham",   len(df[df["label"] == "ham"]))
    col4.metric("🎯 Train Accuracy", "99.54%")

    st.markdown("---")

    # -- Input section --
    st.subheader("🔍 Enter a Message to Check")

    user_input = st.text_area(
        "Type or paste your SMS/Email:",
        placeholder="e.g.  FREE entry! Win FA Cup final tickets. Text FA to 87121 now!",
        height=160
    )

    col_btn1, col_btn2 = st.columns([1, 4])
    predict_btn = col_btn1.button("🚀 Predict", use_container_width=True)
    clear_btn   = col_btn2.button("🗑️ Clear",   use_container_width=False)

    if predict_btn:
        if user_input.strip() == "":
            st.warning("⚠️ Please enter a message first!")
        else:
            with st.spinner("Analyzing your message..."):
                prediction, proba = predict_spam(user_input)

            st.markdown("---")
            # Confidence scores
            spam_conf = round(proba[1] * 100, 2)
            ham_conf  = round(proba[0] * 100, 2)

            if prediction == "spam":
                st.error(f"🚫 **SPAM DETECTED!**  —  Confidence: {spam_conf}%")
                st.progress(int(spam_conf))
                st.markdown("> 💡 Do NOT click any links or share personal details.")
            else:
                st.success(f"✅ **SAFE MESSAGE (Ham)**  —  Confidence: {ham_conf}%")
                st.progress(int(ham_conf))
                st.balloons()

            # Show cleaned text
            with st.expander("🔎 See how your text was preprocessed"):
                st.write(f"**Original :** {user_input}")
                st.write(f"**Cleaned  :** {clean_text(user_input)}")
                c1, c2 = st.columns(2)
                c1.metric("Spam Confidence", f"{spam_conf}%")
                c2.metric("Ham Confidence",  f"{ham_conf}%")

    st.markdown("---")

    # -- Example messages --
    st.subheader("💡 Try These Example Messages")
    col_a, col_b = st.columns(2)
    with col_a:
        st.error(
            "**🚫 Spam Example:**\n\n"
            "FREE entry in 2 a wkly comp to win FA Cup final tkts! "
            "Text FA to 87121 to receive entry question (std txt rate)"
        )
    with col_b:
        st.success(
            "**✅ Ham Example:**\n\n"
            "Ok lar... Joking wif u oni... "
            "Go until jurong point, crazy. Available only in bugis n great world la e buffet"
        )


# ════════════════════════════════════════════════════════════
#  PAGE 2 — WORD CLOUD
# ════════════════════════════════════════════════════════════
elif page == "☁️ Word Cloud":

    st.title("☁️ Word Cloud Visualization")
    st.write("Most frequent words in **Spam** vs **Ham** messages after cleaning")
    st.markdown("---")

    view = st.selectbox(
        "Select view:",
        ["Both Side by Side", "🚫 Spam Only", "✅ Ham Only"]
    )

    spam_text = " ".join(df[df["label"] == "spam"]["clean_text"])
    ham_text  = " ".join(df[df["label"] == "ham"]["clean_text"])

    wc_spam = WordCloud(
        width=800, height=400,
        background_color="black",
        colormap="Reds",
        max_words=100,
        stopwords={"will", "now", "can", "get"}
    ).generate(spam_text)

    wc_ham = WordCloud(
        width=800, height=400,
        background_color="black",
        colormap="Greens",
        max_words=100,
        stopwords={"will", "now", "can", "get"}
    ).generate(ham_text)

    if view == "Both Side by Side":
        fig, axes = plt.subplots(1, 2, figsize=(16, 5))
        axes[0].imshow(wc_spam, interpolation="bilinear")
        axes[0].set_title("🚫 SPAM Messages", fontsize=16,
                           fontweight="bold", color="red")
        axes[0].axis("off")
        axes[1].imshow(wc_ham, interpolation="bilinear")
        axes[1].set_title("✅ HAM Messages",  fontsize=16,
                           fontweight="bold", color="green")
        axes[1].axis("off")
        plt.tight_layout()
        st.pyplot(fig)

    elif view == "🚫 Spam Only":
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.imshow(wc_spam, interpolation="bilinear")
        ax.set_title("🚫 SPAM Word Cloud", fontsize=18,
                     fontweight="bold", color="red")
        ax.axis("off")
        st.pyplot(fig)

    elif view == "✅ Ham Only":
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.imshow(wc_ham, interpolation="bilinear")
        ax.set_title("✅ HAM Word Cloud", fontsize=18,
                     fontweight="bold", color="green")
        ax.axis("off")
        st.pyplot(fig)

    st.markdown("---")
    st.info(
        "💡 **Insight:** Spam words → *free, win, prize, call, txt, claim, urgent, mobile* | "
        "Ham words → *ok, will, come, home, good, day, know, time*"
    )


# ════════════════════════════════════════════════════════════
#  PAGE 3 — DATA OVERVIEW
# ════════════════════════════════════════════════════════════
elif page == "📊 Data Overview":

    st.title("📊 Dataset Overview")
    st.markdown("---")

    # Bar chart
    st.subheader("Spam vs Ham Distribution")
    counts = df["label"].value_counts()

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(
        counts.index, counts.values,
        color=["green", "red"], edgecolor="white", width=0.4
    )
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 10,
            str(bar.get_height()),
            ha="center", fontsize=13, fontweight="bold", color="white"
        )
    ax.set_facecolor("#0e1117")
    fig.patch.set_facecolor("#0e1117")
    ax.tick_params(colors="white")
    ax.set_xlabel("Label", color="white", fontsize=13)
    ax.set_ylabel("Count", color="white", fontsize=13)
    ax.set_title("Ham vs Spam Count", color="white", fontsize=15)
    st.pyplot(fig)

    st.markdown("---")

    # Sample data table
    st.subheader("🔎 Browse Sample Data")
    filter_label = st.radio(
        "Filter:", ["All", "Spam Only", "Ham Only"], horizontal=True
    )

    if filter_label == "Spam Only":
        show_df = df[df["label"] == "spam"][["label","message","clean_text"]].head(10)
    elif filter_label == "Ham Only":
        show_df = df[df["label"] == "ham"][["label","message","clean_text"]].head(10)
    else:
        show_df = df[["label","message","clean_text"]].head(10)

    st.dataframe(show_df, use_container_width=True)


# ════════════════════════════════════════════════════════════
#  PAGE 4 — MODEL INFO
# ════════════════════════════════════════════════════════════
elif page == "📈 Model Info":

    st.title("📈 Model Information")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("⚙️ Model Details")
        st.markdown("""
        | Property | Value |
        |----------|-------|
        | Algorithm | SVM (Support Vector Machine) |
        | Kernel | Linear |
        | Vectorizer | TF-IDF |
        | Max Features | 5000 |
        | Stop Words | English |
        | Train Size | 4135 samples |
        | Test Size | 1034 samples |
        """)

    with col2:
        st.subheader("🎯 Performance")
        st.markdown("""
        | Metric | Score |
        |--------|-------|
        | Training Accuracy | **99.54%** |
        | Labels | ham, spam |
        | Saved Model File | SVM.pkl |
        | Saved Vectorizer | vectorizer.pkl |
        """)

    st.markdown("---")
    st.subheader("🔄 How It Works")
    # st.markdown("""