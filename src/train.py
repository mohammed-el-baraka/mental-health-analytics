"""
End-to-End Training & Serialization Pipeline
Trains the VotingClassifier ensembles for Clinical Risk and Logistic Regression for NLP Sentiment Analysis.
"""

import os
import pickle
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
    VotingClassifier
)
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.feature_extraction.text import TfidfVectorizer
from imblearn.over_sampling import RandomOverSampler
from lightgbm import LGBMClassifier

from src.preprocess import clean_text, remove_stopwords

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")


def train_clinical_models():
    """Trains and serializes Anxiety, Stress, and Depression VotingClassifier models."""
    raw_path = os.path.join(DATA_DIR, "Raw Data.csv")
    if not os.path.exists(raw_path):
        print(f"Data file not found at {raw_path}")
        return

    print("Loading Clinical Survey Dataset...")
    df = pd.read_csv(raw_path)
    if '3. University' in df.columns:
        df = df.drop(columns=['3. University'])
    df = df.drop_duplicates()

    column_mapping = {
        "1. Age": "Age",
        "2. Gender": "Gender",
        "4. Department": "Department",
        "5. Academic Year": "Academic Year",
        "6. Current CGPA": "Current CGPA",
        '7. Did you receive a waiver or scholarship at your university?': 'Waiver/Scholarship',
        '1. In a semester, how often you felt nervous, anxious or on edge due to academic pressure? ': 'Nervous/Anxious',
        '4. In a semester, how often have you been easily annoyed or irritated because of academic pressure?': 'Easily Annoyed',
        '5. In a semester, how often have you worried too much about academic affairs? ': 'Excessive Worry ',
        '7. In a semester, how often have you felt afraid, as if something awful might happen?': 'Fearful ',
        'Anxiety Value': 'Anxiety Value',
        'Stress Value': 'Stress Value',
        '2. In a semester, how often have you been feeling down, depressed or hopeless?': 'Feeling Down',
        '3. In a semester, how often have you had trouble falling or staying asleep, or sleeping too much? ': 'Sleep Issues',
        '4. In a semester, how often have you been feeling tired or having little energy? ': 'Fatigue',
        '5. In a semester, how often have you had poor appetite or overeating? ': 'Appetite Issues',
        '6. In a semester, how often have you been feeling bad about yourself - or that you are a failure or have let yourself or your family down? ': 'Self-Doubt',
        "Depression Value": "Depression Value"
    }
    df.rename(columns=column_mapping, inplace=True)

    stress_labels = ["None", "Medium risk", "High risk", "Severe"]
    anxiety_labels = ["None", "Medium risk", "High risk", "Severe"]
    depression_labels = ["None", "Medium risk", "High risk", "Severe"]

    def assign_label(val, ranges, labels):
        for i, (low, high) in enumerate(ranges):
            if low <= val <= high:
                return labels[i]
        return "Unknown"

    depression_ranges = [(0, 6.5), (6.5, 13), (13, 18.5), (18.5, 27)]
    stress_ranges = [(0, 10), (10, 20), (20, 30), (30, 40)]
    anxiety_ranges = [(0, 5), (5, 10), (10, 15), (15, 21)]

    df["Stress Label"] = df["Stress Value"].apply(lambda x: assign_label(x, stress_ranges, stress_labels))
    df["Anxiety Label"] = df["Anxiety Value"].apply(lambda x: assign_label(x, anxiety_ranges, anxiety_labels))
    df["Depression Label"] = df["Depression Value"].apply(lambda x: assign_label(x, depression_ranges, depression_labels))

    conditions_to_drop = (
        (df['Age'] == 'Below 18') |
        (df['Age'] == 'Above 30') |
        (df['Gender'] == 'Prefer not to say') |
        (df['Department'] == 'Engineering - Other') |
        (df['Department'] == 'Pharmacy and Public Health') |
        (df['Department'] == 'Law and Human Rights') |
        (df['Department'] == 'Liberal Arts and Social Sciences')
    )
    df = df[~conditions_to_drop]

    department_mapping = {
        'Engineering - CS / CSE / CSC / Similar to CS': 'CS/IT Engineering',
        'Other': 'Other',
        'Engineering - EEE/ ECE / Similar to EEE': 'EEE/ECE Engineering',
        'Environmental and Life Sciences': 'Env/Life Sciences',
        'Business and Entrepreneurship Studies': 'Business/Entrepreneurship',
        'Biological Sciences': 'Biological Sciences',
        'Engineering - Civil Engineering / Similar to CE': 'Civil Engineering',
        'Engineering - Mechanical Engineering / Similar to ME': 'Mechanical Engineering'
    }
    academic_year_mapping = {
        'Fourth Year or Equivalent': 4,
        'First Year or Equivalent': 1,
        'Third Year or Equivalent': 3,
        'Second Year or Equivalent': 2,
        'Other': -1
    }
    age_mapping = {'18-22': 20, '23-26': 25, '27-30': 28}
    cgpa_mapping = {
        'Below 2.50': 10, '2.50 - 2.99': 13.75, '3.00 - 3.39': 16,
        '3.40 - 3.79': 18, '3.80 - 4.00': 19.5, 'Other': -1
    }
    label_map = {"None": 0, "Medium risk": 1, "High risk": 2, "Severe": 3}

    df["Anxiety Label"] = df["Anxiety Label"].map(label_map)
    df["Stress Label"] = df["Stress Label"].map(label_map)
    df["Depression Label"] = df["Depression Label"].map(label_map)

    df['Department'] = df['Department'].map(department_mapping)
    df['Academic Year'] = df['Academic Year'].map(academic_year_mapping)
    df['Age'] = df['Age'].map(age_mapping)
    df['Current CGPA'] = df['Current CGPA'].map(cgpa_mapping)
    df['Waiver/Scholarship'] = df['Waiver/Scholarship'].map({"Yes": 1, "No": 0})

    df = pd.get_dummies(df, columns=['Gender', 'Department'], drop_first=False)
    bool_cols = df.select_dtypes(include='bool').columns
    df[bool_cols] = df[bool_cols].astype(int)

    drop_cols = [
        'Depression Value', 'Anxiety Value', 'Stress Value',
        'Things Going Well', 'Concentration Issues', 'Trouble Relaxing ',
        'Top Performance', 'Lack of Interest', 'Control Irritations', 'Upset',
        'Movement Issues', 'Confident', 'Worrying', 'Suicidal Thoughts',
        'Angered by Performance', 'Inadequate Coping', 'Nervous/Stress ', 'Overwhelmed',
        'Lack of Control', 'Restless'
    ]
    for col in drop_cols:
        if col in df.columns:
            df = df.drop(columns=[col])

    X = df.drop(columns=["Anxiety Label", "Stress Label", "Depression Label"])
    y_anxiety = df["Anxiety Label"]
    y_stress = df["Stress Label"]
    y_depression = df["Depression Label"]

    ros = RandomOverSampler(random_state=42)

    model = VotingClassifier(estimators=[
        ("logistic", LogisticRegression(max_iter=1000)),
        ("decision_tree", DecisionTreeClassifier(ccp_alpha=0.001)),
        ("random_forest", RandomForestClassifier(random_state=42)),
        ("gradient_boosting", GradientBoostingClassifier(random_state=42)),
        ("ada_boost", AdaBoostClassifier(random_state=42)),
        ("svc", SVC(probability=True, random_state=42)),
        ("gaussian_nb", GaussianNB()),
        ("k_neighbors", KNeighborsClassifier()),
        ("lda", LinearDiscriminantAnalysis()),
        ("qda", QuadraticDiscriminantAnalysis()),
        ("lgbm", LGBMClassifier(verbose=-1, random_state=42))
    ])

    targets = [
        ("anxiety", y_anxiety),
        ("stress", y_stress),
        ("depression", y_depression)
    ]

    os.makedirs(MODELS_DIR, exist_ok=True)

    for name, y_target in targets:
        print(f"Training ensemble model for {name}...")
        X_train, X_test, y_train, y_test = train_test_split(X, y_target, test_size=0.2, random_state=42)
        X_resampled, y_resampled = ros.fit_resample(X_train, y_train)
        model.fit(X_resampled, y_resampled)
        out_path = os.path.join(MODELS_DIR, f"{name}_model.pkl")
        with open(out_path, "wb") as f:
            pickle.dump(model, f)
        print(f"Saved {name} model -> {out_path}")


def train_nlp_sentiment_model():
    """Trains and serializes TF-IDF vectorizer and Logistic Regression sentiment classifier."""
    combined_path = os.path.join(DATA_DIR, "Combined Data.csv")
    if not os.path.exists(combined_path):
        print(f"Data file not found at {combined_path}")
        return

    print("Loading NLP Statements Dataset...")
    df = pd.read_csv(combined_path)
    df['statement'] = df['statement'].fillna('')

    print("Preprocessing NLP statements...")
    df['cleaned'] = df['statement'].apply(clean_text).apply(remove_stopwords)
    df['cleaned'] = df['cleaned'].fillna('')

    X = df['cleaned']
    y = df['status']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Fitting TF-IDF Vectorizer...")
    vectorizer = TfidfVectorizer(max_features=10000)
    X_train_tfidf = vectorizer.fit_transform(X_train)

    os.makedirs(MODELS_DIR, exist_ok=True)
    vec_path = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
    with open(vec_path, "wb") as f:
        pickle.dump(vectorizer, f)
    print(f"Saved vectorizer -> {vec_path}")

    print("Training Logistic Regression Classifier...")
    sentiment_model = LogisticRegression(C=1.0, penalty='l2', solver='lbfgs', max_iter=1000)
    sentiment_model.fit(X_train_tfidf, y_train)

    model_path = os.path.join(MODELS_DIR, "sentiment_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(sentiment_model, f)
    print(f"Saved sentiment model -> {model_path}")


if __name__ == "__main__":
    train_clinical_models()
    train_nlp_sentiment_model()
