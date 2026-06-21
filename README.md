# SMS Spam Detector (Streamlit + SVM)

A simple SMS/Email spam classification project using a **Linear SVM** model trained on the classic **SMS Spam Collection** dataset (`spam.csv`).

> Note: `email.ipynb` is currently **empty / 0 bytes** in this repo, so its original training-step content cannot be extracted. This README documents the complete end-to-end workflow that is implemented by the *code* in `app.py` and `predict.py`, and the assets produced (`SVM.pkl`, `vectorizer.pkl`, `wordcloud_spam_ham.png`).

---

## What the project includes

- `app.py` — Streamlit app (UI + navigation + visualization)
- `predict.py` — prediction helper that loads artifacts and returns label + confidence
- `spam.csv` — dataset (columns `v1` = label, `v2` = message)
- `SVM.pkl` — trained SVM model artifact
- `vectorizer.pkl` — trained TF-IDF vectorizer artifact
- `wordcloud_spam_ham.png` — image asset used by the project

---

## End-to-end pipeline (the steps implemented in this project)

### Step 1 — Load and prepare the dataset (`app.py`)
1. Read `spam.csv` using `encoding="latin-1"`.
2. Keep only the two relevant columns: `v1` and `v2`.
3. Rename them to:
   - `label` (from `v1`)
   - `message` (from `v2`)
4. Create a cleaned text column, `clean_text`, by applying `clean_text()` to `message`.
5. Cache the resulting dataframe with `@st.cache_data` so it loads once per session.

### Step 2 — Text cleaning / preprocessing (`app.py` and `predict.py`)
The same cleaning logic is used both for training-time intent and inference-time prediction:
1. Convert the input to lowercase.
2. Replace non-alphanumeric characters with spaces (`[^a-zA-Z0-9\s]`).
3. Collapse repeated whitespace and strip leading/trailing spaces.

Implemented in:
- `app.py` → `clean_text(text)`
- `predict.py` → `clean_text(text)`

### Step 3 — Vectorize text (`predict.py`)
1. Load the saved TF-IDF vectorizer from `vectorizer.pkl`.
2. Apply `vectorizer.transform([cleaned_text])` to convert the cleaned message into a sparse feature vector.

### Step 4 — Classify spam vs ham (`predict.py`)
1. Load the saved SVM model from `SVM.pkl`.
2. Predict the label with `model.predict(vectorized)`.

### Step 5 — Produce a confidence score (`predict.py`)
Because the saved SVM model is not configured with `probability=True`, it does not provide `predict_proba`.

Instead, confidence is derived as:
1. Compute the SVM decision score using `model.decision_function(vectorized)[0]`.
2. Convert the score into a probability-like value with a sigmoid:
   - `sigmoid(x) = 1 / (1 + exp(-x))`
3. Report:
   - **spam_conf** = `sigmoid(score) * 100`
   - **ham_conf**  = `(1 - sigmoid(score)) * 100`

### Step 6 — Present results in the UI (`app.py`)
The Streamlit sidebar routes between multiple pages:

#### Page A: “Predict”
1. User enters a message.
2. On Predict button:
   - call `predict_spam(user_input)` from `predict.py`
   - display the predicted label
   - display spam/ham confidence
3. Show preprocessing details via an expander:
   - Original input
   - Cleaned output

#### Page B: “Word Cloud”
1. Build two text corpora by joining `clean_text` for:
   - spam rows
   - ham rows
2. Generate word clouds using `WordCloud` with separate color maps (Reds/Greens).
3. Display either:
   - both clouds side-by-side, or
   - spam-only, or
   - ham-only

#### Page C: “Data Overview”
1. Plot label distribution (spam vs ham) using Matplotlib.
2. Show a small sample table (10 rows) for:
   - all / spam-only / ham-only (selectable)

#### Page D: “Model Info”
Displays static metadata and expected configuration (algorithm/kernel/vectorizer/settings/performance summary).

---

## How to run

### 1) Install dependencies
```bash
pip install -r requirements.txt
```

### 2) Start the Streamlit app
```bash
streamlit run app.py
```

Open the local URL shown in the terminal (typically `http://localhost:8501`).

---

## Example

- Input: `"Free entry in 2 a wkly comp to win FA Cup final tkts..."`
  - Output: `spam`

- Input: `"Ok lar... Joking wif u oni..."`
  - Output: `ham`

---

## Files to review (where each step lives)

- `app.py`
  - Dataset load + cleaning preview (`load_data()`, `clean_text()`)
  - Word cloud generation
  - Dataset charts and tables
  - Model info display
  - UI wiring that calls `predict_spam()`

- `predict.py`
  - Input cleaning (`clean_text`)
  - Load `vectorizer.pkl`
  - Vectorize input
  - Load `SVM.pkl`
  - Predict label
  - Compute decision score and sigmoid-based confidence

---

## Notes / Safety

This is intended for educational/demo use. Real-world spam detection performance depends on data distribution and retraining strategy.

