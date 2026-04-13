import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle
import boto3

def generate_sample_data():
    """
    Generate sample subscriber behaviour data
    In real system this comes from DynamoDB logs
    """
    np.random.seed(42)
    n = 200

    data = {
        'days_subscribed'  : np.random.randint(1, 365, n),
        'emails_opened'    : np.random.randint(0, 100, n),
        'emails_delivered' : np.random.randint(50, 100, n),
        'pdfs_downloaded'  : np.random.randint(0, 80, n),
        'days_since_open'  : np.random.randint(0, 30, n),
        'churned'          : np.random.randint(0, 2, n)
    }

    df = pd.DataFrame(data)

    # Make churn realistic:
    # Low opens + many days since open = more likely to churn
    df.loc[(df['emails_opened'] < 10) & 
           (df['days_since_open'] > 14), 'churned'] = 1
    df.loc[(df['emails_opened'] > 50) & 
           (df['pdfs_downloaded'] > 30), 'churned'] = 0

    return df

def train_churn_model():
    """Train Random Forest model to predict churn"""
    df = generate_sample_data()

    features = ['days_subscribed', 'emails_opened',
                'emails_delivered', 'pdfs_downloaded',
                'days_since_open']

    X = df[features]
    y = df['churned']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train Random Forest
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"✅ Model Accuracy: {accuracy * 100:.1f}%")

    # Save model
    with open('churn_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    print("✅ Model saved as churn_model.pkl")

    return model

def predict_churn(subscriber_data):
    """
    Predict if a subscriber will churn
    subscriber_data = dict with feature values
    """
    try:
        with open('churn_model.pkl', 'rb') as f:
            model = pickle.load(f)
    except FileNotFoundError:
        print("Model not found — training now...")
        model = train_churn_model()

    features = pd.DataFrame([subscriber_data])
    prob = model.predict_proba(features)[0][1]
    will_churn = prob > 0.5

    risk_level = (
        "🔴 HIGH RISK"   if prob > 0.7 else
        "🟡 MEDIUM RISK" if prob > 0.4 else
        "🟢 LOW RISK"
    )

    print(f"Churn Probability : {prob:.1%}")
    print(f"Risk Level        : {risk_level}")

    return will_churn, prob, risk_level

# Test it
if __name__ == "__main__":
    # Train the model first
    print("=== TRAINING CHURN MODEL ===")
    train_churn_model()

    # Test with a sample subscriber
    print("\n=== PREDICTING CHURN ===")
    sample_subscriber = {
        'days_subscribed'  : 45,
        'emails_opened'    : 5,    # Low opens = risky
        'emails_delivered' : 45,
        'pdfs_downloaded'  : 2,    # Low downloads = risky
        'days_since_open'  : 20    # Long since last open = risky
    }

    will_churn, prob, risk = predict_churn(sample_subscriber)
    print(f"\nResult: {'⚠️ Likely to Churn' if will_churn else '✅ Will Stay'}")