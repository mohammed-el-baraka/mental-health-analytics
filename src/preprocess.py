"""
Data Preprocessing Pipeline for Mental Health Analytics
Handles both Tabular Survey Features & NLP Text Statements.
"""

import re
import string
from typing import Dict, Any, List
import pandas as pd

# Standard English stopwords fallback if nltk data is not downloaded
DEFAULT_STOPWORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're",
    "you've", "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he',
    'him', 'his', 'himself', 'she', "she's", 'her', 'hers', 'herself', 'it',
    "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves',
    'what', 'which', 'who', 'whom', 'this', 'that', "that'll", 'these', 'those',
    'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has',
    'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and',
    'but', 'if', 'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by',
    'for', 'with', 'about', 'against', 'between', 'into', 'through', 'during',
    'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out',
    'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here',
    'there', 'when', 'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few',
    'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own',
    'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don',
    "don't", 'should', "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y',
    'ain', 'aren', "aren't", 'couldn', "couldn't", 'didn', "didn't", 'doesn',
    "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't", 'isn',
    "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't",
    'shan', "shan't", 'shouldn', "shouldn't", 'wasn', "wasn't", 'weren', "weren't",
    'won', "won't", 'wouldn', "wouldn't"
}


def clean_text(text: str) -> str:
    """
    Cleans raw textual statements by removing URLs, HTML tags, brackets,
    punctuation, newlines, numbers, and converting to lowercase.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\w*\d\w*', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def remove_stopwords(text: str, custom_stopwords: set = None) -> str:
    """
    Removes common stopwords from the cleaned text statement.
    """
    stopwords_set = custom_stopwords if custom_stopwords is not None else DEFAULT_STOPWORDS
    tokens = text.split()
    filtered = [w for w in tokens if w not in stopwords_set]
    return ' '.join(filtered)


def preprocess_statement(text: str) -> str:
    """
    End-to-end NLP preprocessing pipeline for free-form statements.
    """
    cleaned = clean_text(text)
    return remove_stopwords(cleaned)


def encode_cgpa(cgpa_input: float) -> float:
    """
    Maps continuous CGPA values into representative ordinal bins.
    """
    if cgpa_input < 12.0:
        return 10.0
    elif 12.0 <= cgpa_input < 15.0:
        return 13.75
    elif 15.0 <= cgpa_input < 17.0:
        return 16.0
    elif 17.0 <= cgpa_input < 19.0:
        return 18.0
    else:
        return 19.5


def encode_age(age_input: int) -> int:
    """
    Maps continuous age values into categorical representative bins.
    """
    if 18 <= age_input <= 22:
        return 20
    elif 23 <= age_input <= 26:
        return 25
    else:
        return 28


def prepare_student_features(
    age: int,
    gender: str,
    department: str,
    academic_year: str,
    cgpa: float,
    scholarship: str,
    nervous_anxious: str,
    easily_annoyed: str,
    excessive_worry: str,
    fearful: str,
    feeling_down: str,
    sleep_issues: str,
    fatigue: str,
    appetite_issues: str,
    self_doubt: str
) -> pd.DataFrame:
    """
    Converts raw clinical survey inputs into model-ready encoded DataFrame.
    """
    academic_year_mapping = {
        'Fourth Year or Equivalent': 4,
        'Third Year or Equivalent': 3,
        'Second Year or Equivalent': 2,
        'First Year or Equivalent': 1,
        'Other': -1
    }

    likert_mapping = {
        "Never": 0,
        "Rarely": 1,
        "Often": 2,
        "Always": 3
    }

    feature_dict = {
        "Age": encode_age(age),
        "Academic Year": academic_year_mapping.get(academic_year, 1),
        "Current CGPA": encode_cgpa(cgpa),
        "Waiver/Scholarship": 1 if scholarship.lower() in ["yes", "1", "true"] else 0,
        "Nervous/Anxious": likert_mapping.get(nervous_anxious, 0),
        "Easily Annoyed": likert_mapping.get(easily_annoyed, 0),
        "Excessive Worry ": likert_mapping.get(excessive_worry, 0),
        "Fearful ": likert_mapping.get(fearful, 0),
        "Feeling Down": likert_mapping.get(feeling_down, 0),
        "Sleep Issues": likert_mapping.get(sleep_issues, 0),
        "Fatigue": likert_mapping.get(fatigue, 0),
        "Appetite Issues": likert_mapping.get(appetite_issues, 0),
        "Self-Doubt": likert_mapping.get(self_doubt, 0),
        "Gender_Female": 1 if gender == "Female" else 0,
        "Gender_Male": 1 if gender == "Male" else 0,
        "Department_Biological Sciences": 1 if department == "Biological Sciences" else 0,
        "Department_Business/Entrepreneurship": 1 if department == "Business/Entrepreneurship" else 0,
        "Department_CS/IT Engineering": 1 if department == "CS/IT Engineering" else 0,
        "Department_Civil Engineering": 1 if department == "Civil Engineering" else 0,
        "Department_EEE/ECE Engineering": 1 if department == "EEE/ECE Engineering" else 0,
        "Department_Env/Life Sciences": 1 if department == "Env/Life Sciences" else 0,
        "Department_Mechanical Engineering": 1 if department == "Mechanical Engineering" else 0,
        "Department_Other": 1 if department == "Other" else 0
    }

    return pd.DataFrame([feature_dict])
