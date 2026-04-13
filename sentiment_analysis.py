import fitz  
import nltk
import boto3
from nltk.sentiment.vader import SentimentIntensityAnalyzer


nltk.download('vader_lexicon')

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

def extract_text_from_pdf(bucket_name, pdf_key):
    """Extract text from newspaper PDF stored in S3"""
    s3 = boto3.client('s3', region_name='ap-south-1')
    
    try:
        local_path = '/tmp/newspaper.pdf'
        s3.download_file(bucket_name, pdf_key, local_path)
        
        doc = fitz.open(local_path)
        text = ""
        for page in doc:
            text += page.get_text()
        
        if not text:
            print(f"⚠️ Warning: No text extracted from {pdf_key}")
            return ""
            
        print(f"✅ Extracted {len(text)} characters from {pdf_key}")
        return text
    except Exception as e:
        print(f"❌ Error extracting PDF {pdf_key}: {e}")
        return ""

def analyze_sentiment(text):
    """Analyze sentiment of newspaper content"""
    sia = SentimentIntensityAnalyzer()
    

    sentences = text.split('.')
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
    
    scores: list[float] = []
    analyzed_sentences = sentences[:50]
    for sentence in analyzed_sentences:  
        score = sia.polarity_scores(str(sentence))
        scores.append(float(score['compound']))
    
    if not scores:
        return 'neutral', 0.0, '😐'
    
    avg_score = sum(scores) / len(scores)
    

    if avg_score >= 0.05:
        sentiment = 'positive'
        emoji = '😊'
    elif avg_score <= -0.05:
        sentiment = 'negative'
        emoji = '😔'
    else:
        sentiment = 'neutral'
        emoji = '😐'
    
    print(f"✅ Sentiment: {sentiment} (score: {avg_score:.2f})")
    return sentiment, avg_score, emoji

def get_top_keywords(text, n=5):
    """Extract top keywords from newspaper"""
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    from nltk.corpus import stopwords
    from collections import Counter
    import re
    
 
    words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
    stop_words = set(stopwords.words('english'))
    keywords = [w for w in words if w not in stop_words]
    

    top_keywords = [word for word, count 
                   in Counter(keywords).most_common(n)]
    
    print(f"✅ Top keywords: {top_keywords}")
    return top_keywords

if __name__ == "__main__":
    BUCKET = 'daily-newspaper-editions-lingesh' 
    
    # Try today's date first, then fallback to latest
    from datetime import datetime
    today_key = f"{datetime.now().strftime('%Y-%m-%d')}.pdf"
    
    print(f"🔍 Checking for today's edition: {today_key}")
    pdf_key = today_key
    
    # Simple check if today's exists (optional, could just use get_latest)
    latest = get_latest_pdf_key(BUCKET)
    if latest and latest != today_key:
        print(f"ℹ️ Today's edition not found. Using latest: {latest}")
        pdf_key = latest
    elif not latest:
        print("❌ No PDF files found in bucket.")
        exit(1)

    text = extract_text_from_pdf(BUCKET, pdf_key)
    if not text:
        print("❌ Analysis failed: Could not extract text.")
        exit(1)
        
    sentiment, score, emoji = analyze_sentiment(text)
    keywords = get_top_keywords(text)

    print(f"\n📊 SENTIMENT REPORT - {pdf_key}")
    print(f"Sentiment : {sentiment} {emoji}")
    print(f"Score     : {score:.2f}")
    print(f"Keywords  : {', '.join(keywords)}")