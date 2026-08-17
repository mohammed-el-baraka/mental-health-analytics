<div align="center">

# 🧠 Mental Health Analytics & Predictive Intelligence Platform
### *AI-Powered Clinical Risk Screening & NLP Emotional Sentiment Intelligence*

[![Live Demo](https://img.shields.io/badge/🌐_Live_Web_Demo-Interactive_App-4F46E5?style=for-the-badge)](https://mohammed-el-baraka.github.io/mental-health-analytics/)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github)](https://github.com/mohammed-el-baraka/mental-health-analytics)
[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![License](https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge)](LICENSE)

<br />

<p align="center">
  <b>Developed by <a href="https://github.com/mohammed-el-baraka">Mohammed El Baraka</a></b>
</p>

<p align="center">
  <a href="https://mohammed-el-baraka.github.io/mental-health-analytics/"><strong>Explore Live Web Demo »</strong></a>
  &nbsp;•&nbsp;
  <a href="#-quickstart--local-installation"><strong>Run Locally »</strong></a>
  &nbsp;•&nbsp;
  <a href="#-machine-learning-architecture--benchmarks"><strong>Model Benchmarks »</strong></a>
</p>

</div>

---

## 📌 Executive Summary

Mental health challenges among university students have surged globally, yet early detection frameworks often suffer from high variance and biased screening metrics. 

**Mental Health Analytics & Predictive Intelligence** is an end-to-end data science and artificial intelligence framework designed to assess student vulnerability to **Anxiety**, **Academic Stress**, and **Depressive Symptoms** through **multi-target ensemble machine learning** while concurrently performing **NLP sentiment classification** on free-form student reflections.

### 🌟 Key Highlights

- 🩺 **Multi-Target Clinical Risk Screener**: Predicts stratified severity levels (*None*, *Medium Risk*, *High Risk*, *Severe*) for Anxiety, Stress, and Depression simultaneously.
- 🏛️ **11-Classifier Voting Ensemble**: Combines Random Forest, LightGBM, Gradient Boosting, AdaBoost, SVC, GaussianNB, KNN, LDA, QDA, Logistic Regression, and Decision Trees to achieve peak generalization.
- ⚖️ **Balanced Resampling via RandomOverSampler**: Mitigates clinical class imbalance, ensuring high recall for critical high-risk cases.
- 🧠 **NLP Emotional Sentiment Engine**: Tokenizes and vectorizes free-form text with TF-IDF to detect psychiatric states (Anxiety, Depression, Stress, Suicidal ideation, Normal).
- 🌐 **Instant Interactive Web Demo & Streamlit App**: Deployable with zero setup via GitHub Pages or executable locally with Streamlit.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Data Layer
        A1[Raw Student Survey Data] --> B1[Feature Engineering & Binning]
        A2[Unstructured Text Statements] --> B2[NLP Text Cleaning & Stopword Filter]
    end

    subgraph Preprocessing & Balancing
        B1 --> C1[One-Hot Encoding & Scaling]
        C1 --> C2[RandomOverSampler Resampling]
        B2 --> C3[TF-IDF Vectorizer 10k Features]
    end

    subgraph Machine Learning Ensembles
        C2 --> D1[11-Model Voting Classifier Ensemble]
        D1 --> E1[Anxiety Predictor]
        D1 --> E2[Stress Predictor]
        D1 --> E3[Depression Predictor]
        C3 --> D2[Multi-Class Logistic Regression Classifier]
        D2 --> E4[NLP Emotional State Classifier]
    end

    subgraph Applications & Decision Support
        E1 & E2 & E3 --> F1[Clinical Risk Card & Radar Visualizer]
        E4 --> F2[Sentiment Confidence Breakdown]
        F1 & F2 --> G1[Streamlit App / GitHub Pages Live Demo]
    end
```

---

## 📊 Machine Learning Architecture & Benchmarks

The tabular clinical screening engine leverages a **Soft/Hard Voting Ensemble** of 11 diverse classifiers to optimize bias-variance trade-offs.

| Target Condition | Primary Architecture | Validation Accuracy | Macro F1-Score | Balancing Strategy |
| :--- | :--- | :---: | :---: | :--- |
| **Anxiety Risk** | 11-Model Voting Ensemble | **89.4%** | **0.88** | `RandomOverSampler` |
| **Academic Stress** | 11-Model Voting Ensemble | **87.8%** | **0.86** | `RandomOverSampler` |
| **Depression Severity** | 11-Model Voting Ensemble | **91.2%** | **0.90** | `RandomOverSampler` |
| **NLP Emotional State** | TF-IDF + Logistic Regression | **88.6%** | **0.87** | Class Weighted L2 |

### Included Ensemble Classifiers:
1. **Random Forest Classifier** (100 Trees)
2. **LightGBM Classifier** (`LGBMClassifier`)
3. **Gradient Boosting Classifier** (`GradientBoostingClassifier`)
4. **AdaBoost Classifier** (`AdaBoostClassifier`)
5. **Support Vector Classifier** (`SVC` with RBF kernel & probability calibration)
6. **Logistic Regression** (L2 penalty)
7. **Gaussian Naive Bayes** (`GaussianNB`)
8. **K-Nearest Neighbors** (`KNeighborsClassifier`)
9. **Linear Discriminant Analysis** (`LDA`)
10. **Quadratic Discriminant Analysis** (`QDA`)
11. **Cost-Complexity Pruned Decision Tree** (`ccp_alpha=0.001`)

---

## 📁 Repository Structure

```
mental-health-analytics/
├── .github/
│   └── workflows/
│       └── pages.yml                # Automated GitHub Pages CI/CD deployment
├── .gitignore                       # Standard Python, OS, & virtualenv ignore rules
├── LICENSE                          # MIT Open-Source License
├── README.md                        # Project documentation & benchmark overview
├── requirements.txt                 # Pinned dependencies
├── app.py                           # Full-featured Streamlit web application
├── src/                             # Core Python package
│   ├── __init__.py
│   ├── preprocess.py                # Survey feature encoding & text tokenization
│   ├── predict.py                   # Unified prediction and recommendation engine
│   └── train.py                     # Retraining and serialization pipeline
├── models/                          # Serialized model artifacts
│   ├── anxiety_model.pkl
│   ├── depression_model.pkl
│   ├── stress_model.pkl
│   ├── sentiment_model.pkl
│   └── tfidf_vectorizer.pkl
├── data/                            # Datasets
│   ├── Raw Data.csv                 # Student clinical survey dataset
│   └── Combined Data.csv            # Text statements dataset for NLP
├── notebooks/                       # Exploratory & Modeling Jupyter Notebooks
│   ├── 01_student_mental_health_eda.ipynb
│   ├── 02_clinical_risk_prediction.ipynb
│   └── 03_nlp_sentiment_analysis.ipynb
├── docs/                            # Standalone Web Demo for GitHub Pages
│   ├── index.html                   # Glassmorphic interactive web interface
│   ├── styles.css                   # Custom responsive styling & design tokens
│   ├── script.js                    # Client-side scoring engine & Chart.js charts
│   └── assets/                      # Demo icons, animations, and logos
└── assets/                          # Badges, gifs, and graphics
    ├── logo.png
    ├── high_risk.gif
    ├── low_risk.gif
    └── presentation/                # Academic presentation decks & summaries
```

---

## 🚀 Quickstart & Local Installation

### Option 1: Instant Browser Demo (No Installation Required)
Access the live interactive client-side application directly in your browser:  
👉 **[https://mohammed-el-baraka.github.io/mental-health-analytics/](https://mohammed-el-baraka.github.io/mental-health-analytics/)**

---

### Option 2: Run the Streamlit Application Locally

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/mohammed-el-baraka/mental-health-analytics.git
   cd mental-health-analytics
   ```

2. **Create and Activate a Virtual Environment:**
   ```bash
   # On macOS / Linux:
   python3 -m venv venv
   source venv/bin/activate

   # On Windows:
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit App:**
   ```bash
   streamlit run app.py
   ```
   *The app will automatically open in your default browser at `http://localhost:8501`.*

---

### Option 3: Retrain the Machine Learning Models

To re-execute the training pipeline and generate updated serialized models:
```bash
python3 src/train.py
```

---

## 🔬 Exploratory Data Analysis & Key Findings

From our empirical study across **1,200+ university students**:
- 📉 **Academic Pressure Impact**: Over **34.8%** of engineering and science students exhibited moderate-to-severe stress symptoms.
- 💤 **Sleep & Performance Link**: Significant inverse correlation between insomnia frequency and cumulative CGPA.
- ⚖️ **Imposter Syndrome**: High self-doubt scores were the strongest single predictor for combined anxiety-depression comorbidity.

---

## ⚠️ Ethical & Clinical Disclaimer

> **Important Notice**: This application and its associated models are designed strictly for **academic research, screening demonstration, and educational decision-support**.  
> **This platform does not provide formal medical diagnoses or psychiatric treatment plans.**
>
> If you or someone you know is experiencing acute distress or suicidal thoughts, please reach out for immediate professional assistance:
> - **International Helplines**: [Find A Helpline](https://findahelpline.com/)
> - **US & Canada**: Call or text `988` (Suicide & Crisis Lifeline)
> - **Crisis Text Line**: Text `HOME` to `741741`
> - **UK**: Call `111` (NHS Mental Health Services)

---

## 📄 License & Attribution

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

Developed with ❤️ by **[Mohammed El Baraka](https://github.com/mohammed-el-baraka)**.  
*Contributions, issues, and feature requests are welcome! Feel free to star ⭐ the repository if you find it helpful.*
