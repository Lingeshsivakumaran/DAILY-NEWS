import os
import pickle
import pandas as pd
import nltk
import fitz  # PyMuPDF
import boto3
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

# Download required NLTK data
nltk.download('vader_lexicon', quiet=True)
nltk.download('stopwords',    quiet=True)
nltk.download('punkt',        quiet=True)

MODEL_PATH = 'churn_model.pkl'

# ════════════════════════════════════════
#   SECTION 1 — PDF TEXT EXTRACTION
# ════════════════════════════════════════

def extract_text_from_pdf_local(pdf_path):
    """Extract text from a local PDF file"""
    try:
        doc  = fitz.open(pdf_path)
        text = ""
        for page in doc:
            text += page.get_text()
        print(f"✅ Extracted {len(text)} characters from {pdf_path}")
        return text
    except Exception as e:
        print(f"❌ PDF extraction failed: {e}")
        return ""

def get_latest_pdf_key(bucket_name):
    """Find the most recent PDF in the S3 bucket"""
    s3 = boto3.client('s3', region_name='ap-south-1')
    try:
        response = s3.list_objects_v2(Bucket=bucket_name, Prefix='')
        if 'Contents' not in response:
            return None
        
        # Sort by last modified date descending
        files = sorted(response['Contents'], key=lambda x: x['LastModified'], reverse=True)
        pdf_files = [f['Key'] for f in files if f['Key'].endswith('.pdf')]
        
        return pdf_files[0] if pdf_files else None
    except Exception as e:
        print(f"❌ Error listing bucket: {e}")
        return None

def extract_text_from_s3(bucket_name, pdf_key=None):
    """Download PDF from S3 and extract text. Fallback to latest if key not found."""
    s3 = boto3.client('s3', region_name='ap-south-1')
    local_path = '/tmp/newspaper.pdf'
    
    if not pdf_key:
        print("🔍 No PDF key provided. Searching for latest...")
        pdf_key = get_latest_pdf_key(bucket_name)
    
    if not pdf_key:
        print("❌ No PDF found to extract.")
        return ""

    try:
        s3.download_file(bucket_name, pdf_key, local_path)
        print(f"✅ Downloaded {pdf_key} from S3")
        return extract_text_from_pdf_local(local_path)
    except Exception as e:
        # If specific key fails, try latest as last resort if not already tried
        print(f"⚠️ Failed to download {pdf_key}: {e}")
        latest_key = get_latest_pdf_key(bucket_name)
        if latest_key and latest_key != pdf_key:
            print(f"🔄 Retrying with latest available: {latest_key}")
            try:
                s3.download_file(bucket_name, latest_key, local_path)
                return extract_text_from_pdf_local(local_path)
            except Exception as e2:
                print(f"❌ Fallback also failed: {e2}")
        return ""

# ════════════════════════════════════════
#   SECTION 2 — SENTIMENT ANALYSIS
# ════════════════════════════════════════

def analyze_sentiment(text):
    """
    Analyze overall sentiment of newspaper text
    Returns: sentiment label, score, emoji, detailed report
    """
    if not text:
        return 'neutral', 0.0, '😐', {}

    sia       = SentimentIntensityAnalyzer()
    sentences = [s.strip() for s in text.split('.') 
                 if len(s.strip()) > 20]

    positive_count = 0
    negative_count = 0
    neutral_count  = 0
    scores: list[float] = []

    analyzed_sentences = sentences[:100]
    for sentence in analyzed_sentences:
        score = sia.polarity_scores(str(sentence))
        compound_score = float(score['compound'])
        scores.append(compound_score)

        if compound_score >= 0.05:
            positive_count += 1
        elif score['compound'] <= -0.05:
            negative_count += 1
        else:
            neutral_count += 1

    avg_score = sum(scores) / len(scores) if scores else 0.0

    # Classify overall sentiment
    if avg_score >= 0.05:
        sentiment = 'positive'
        emoji     = '😊'
    elif avg_score <= -0.05:
        sentiment = 'negative'
        emoji     = '😔'
    else:
        sentiment = 'neutral'
        emoji     = '😐'

    report = {
        'sentiment'      : sentiment,
        'score'          : float(round(float(avg_score), 3)),
        'emoji'          : emoji,
        'positive_lines' : positive_count,
        'negative_lines' : negative_count,
        'neutral_lines'  : neutral_count,
        'total_analyzed' : len(analyzed_sentences)
    }

    print(f"✅ Sentiment: {sentiment} {emoji} (score: {avg_score:.3f})")
    return sentiment, avg_score, emoji, report

def get_top_keywords(text, n=5):
    """Extract top N keywords from text"""
    from nltk.corpus import stopwords
    from collections import Counter
    import re

    words      = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
    stop_words = set(stopwords.words('english'))
    keywords   = [w for w in words if w not in stop_words]
    top        = [word for word, _ in Counter(keywords).most_common(n)]

    print(f"✅ Keywords: {top}")
    return top

# ════════════════════════════════════════
#   SECTION 3 — CHURN PREDICTION
# ════════════════════════════════════════

FEATURES = [
    'days_subscribed',
    'emails_opened',
    'emails_delivered',
    'pdfs_downloaded',
    'days_since_open'
]

def generate_training_data(n=300):
    """Generate realistic subscriber behaviour data"""
    np.random.seed(42)

    data = {
        'days_subscribed'  : np.random.randint(1, 365, n),
        'emails_opened'    : np.random.randint(0, 100, n),
        'emails_delivered' : np.random.randint(50, 100, n),
        'pdfs_downloaded'  : np.random.randint(0, 80, n),
        'days_since_open'  : np.random.randint(0, 30, n),
        'churned'          : np.zeros(n, dtype=int)
    }

    df = pd.DataFrame(data)

    # Realistic churn rules
    # High risk — low engagement
    df.loc[(df['emails_opened'] < 10) &
           (df['days_since_open'] > 14), 'churned'] = 1

    # High risk — never downloaded
    df.loc[(df['pdfs_downloaded'] < 3) &
           (df['days_subscribed'] > 30), 'churned'] = 1

    # Low risk — highly engaged
    df.loc[(df['emails_opened'] > 50) &
           (df['pdfs_downloaded'] > 30), 'churned'] = 0

    # Low risk — recent active
    df.loc[df['days_since_open'] < 3, 'churned'] = 0

    return df

def train_churn_model():
    """Train and save the churn prediction model"""
    print("🤖 Training churn model...")

    df = generate_training_data()
    X  = df[FEATURES]
    y  = df['churned']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42
    )
    model.fit(X_train, y_train)

    accuracy = accuracy_score(y_test, model.predict(X_test))
    print(f"✅ Model accuracy: {accuracy * 100:.1f}%")

    # Save model
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    print(f"✅ Model saved to {MODEL_PATH}")

    return model, accuracy

def load_model():
    """Load model from file, train if not found"""
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            return pickle.load(f)
    else:
        model, _ = train_churn_model()
        return model

def predict_churn(subscriber_data):
    """
    Predict churn risk for a subscriber
    Input:  dict with subscriber behaviour fields
    Output: will_churn (bool), probability, risk label, action
    """
    model    = load_model()
    features = pd.DataFrame([{f: subscriber_data.get(f, 0) 
                               for f in FEATURES}])
    prob     = model.predict_proba(features)[0][1]

    if prob > 0.7:
        risk   = '🔴 HIGH RISK'
        action = 'Send retention email immediately'
    elif prob > 0.4:
        risk   = '🟡 MEDIUM RISK'
        action = 'Send re-engagement email this week'
    else:
        risk   = '🟢 LOW RISK'
        action = 'No action needed'

    result = {
        'will_churn'  : bool(prob > 0.5),
        'probability' : float(round(float(prob), 3)),
        'risk_level'  : risk,
        'action'      : action
    }

    print(f"✅ Churn: {risk} ({prob:.1%}) → {action}")
    return result

# ════════════════════════════════════════
#   SECTION 4 — COMBINED REPORT
# ════════════════════════════════════════

def generate_ml_report(bucket_name, pdf_key, subscriber_data):
    """
    Run all ML features and return a combined report
    Call this from Lambda for the full ML pipeline
    """
    print("\n🤖 Running ML Pipeline...")
    print("=" * 40)

    # 1. Extract text
    text = extract_text_from_s3(bucket_name, pdf_key)

    # 2. Sentiment analysis
    sentiment, score, emoji, sentiment_report = analyze_sentiment(text)

    # 3. Keywords
    keywords = get_top_keywords(text, n=5)

    # 4. Churn prediction
    churn_result = predict_churn(subscriber_data)

    # Combined report
    report = {
        'sentiment' : sentiment_report,
        'keywords'  : keywords,
        'churn'     : churn_result
    }

    print("\n📊 ML REPORT SUMMARY")
    print("=" * 40)
    print(f"Sentiment : {sentiment} {emoji} ({score:.3f})")
    print(f"Keywords  : {', '.join(keywords)}")
    print(f"Churn Risk: {churn_result['risk_level']}")
    print(f"Action    : {churn_result['action']}")

    return report

# ════════════════════════════════════════
#   QUICK TEST
# ════════════════════════════════════════

if __name__ == "__main__":
    print("=== TESTING ML UTILS ===\n")

    # Test 1: Sentiment on sample text
    print("--- Test 1: Sentiment Analysis ---")
    sample_text = """
    The government announced new education reforms today bringing
    hope to millions of students. The economy is growing steadily.
    However crime rates in the city increased causing concern.
    New hospital inaugurated serving thousands of patients daily.
    """
    sentiment, score, emoji, report = analyze_sentiment(sample_text)
    keywords = get_top_keywords(sample_text)
    print(f"Result: {sentiment} {emoji} | Keywords: {keywords}\n")

    # Test 2: Churn prediction
    print("--- Test 2: Churn Prediction ---")

    # Engaged subscriber — should NOT churn
    engaged = {
        'days_subscribed'  : 120,
        'emails_opened'    : 80,
        'emails_delivered' : 120,
        'pdfs_downloaded'  : 60,
        'days_since_open'  : 1
    }
    print("Engaged subscriber:")
    predict_churn(engaged)

    # Inactive subscriber — should churn
    inactive = {
        'days_subscribed'  : 60,
        'emails_opened'    : 3,
        'emails_delivered' : 60,
        'pdfs_downloaded'  : 1,
        'days_since_open'  : 25
    }
    print("\nInactive subscriber:")
    predict_churn(inactive)