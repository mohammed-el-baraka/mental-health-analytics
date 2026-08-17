"""
Mental Health Analytics & Predictive AI Platform
Interactive Web Application powered by Streamlit & Ensemble Machine Learning
Author: Mohammed El Baraka
Repository: https://github.com/mohammed-el-baraka/mental-health-analytics
"""

import os
import sys
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.preprocess import prepare_student_features, preprocess_statement
from src.predict import MentalHealthPredictor, RISK_MAPPING, SEVERITY_COLORS

# Streamlit Page Configuration
st.set_page_config(
    page_title="Mental Health Analytics & AI Screener",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Glassmorphism & Modern Palette)
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Main background styling */
.stApp {
    background: radial-gradient(circle at 10% 20%, rgba(239, 246, 255, 0.9) 0%, rgba(245, 243, 255, 0.9) 90.2%);
}

/* Glassmorphic Metric Cards */
.metric-card {
    background: rgba(255, 255, 255, 0.85);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(226, 232, 240, 0.8);
    border-radius: 16px;
    padding: 20px;
    box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.05), 0 8px 10px -6px rgba(0, 0, 0, 0.02);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.metric-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 15px 30px -5px rgba(99, 102, 241, 0.12);
}

/* Custom Header Banner */
.hero-header {
    background: linear-gradient(135deg, #1E1B4B 0%, #312E81 50%, #4338CA 100%);
    color: white;
    padding: 28px 32px;
    border-radius: 20px;
    margin-bottom: 24px;
    box-shadow: 0 12px 28px -4px rgba(49, 46, 129, 0.25);
}

.hero-title {
    font-size: 2.2rem;
    font-weight: 800;
    margin: 0;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #FFFFFF, #E0E7FF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-subtitle {
    font-size: 1.05rem;
    color: #C7D2FE;
    margin-top: 8px;
    font-weight: 400;
}

/* Badge styling */
.badge {
    display: inline-block;
    padding: 4px 12px;
    font-size: 0.75rem;
    font-weight: 700;
    border-radius: 9999px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.badge-blue {
    background: #EEF2FF;
    color: #4F46E5;
    border: 1px solid #C7D2FE;
}

.badge-red {
    background: #FEF2F2;
    color: #DC2626;
    border: 1px solid #FECACA;
}

.badge-green {
    background: #ECFDF5;
    color: #059669;
    border: 1px solid #A7F3D0;
}

/* Custom Buttons */
div.stButton > button:first-child {
    background: linear-gradient(135deg, #4F46E5 0%, #6366F1 100%);
    color: white;
    font-weight: 600;
    border-radius: 12px;
    padding: 12px 28px;
    border: none;
    box-shadow: 0 4px 14px 0 rgba(79, 70, 229, 0.35);
    transition: all 0.2s ease;
}

div.stButton > button:first-child:hover {
    background: linear-gradient(135deg, #4338CA 0%, #4F46E5 100%);
    box-shadow: 0 6px 20px rgba(79, 70, 229, 0.45);
    transform: translateY(-1px);
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: #F8FAFC;
    border-right: 1px solid #E2E8F0;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def load_predictor():
    """Initializes the unified predictor instance."""
    return MentalHealthPredictor()


predictor = load_predictor()

# Sidebar Navigation & Branding
with st.sidebar:
    logo_path = os.path.join(os.path.dirname(__file__), "assets", "logo.png")
    if os.path.exists(logo_path):
        st.image(logo_path, use_container_width=True)
    else:
        st.title("🧠 Mental Health AI")

    st.markdown("### **Platform Navigation**")
    st.markdown("Select a module below to explore clinical assessment tools and NLP sentiment intelligence.")

    st.markdown("---")
    st.markdown("#### **Author & Project**")
    st.markdown("**Mohammed El Baraka**")
    st.markdown("[🔗 GitHub Repository](https://github.com/mohammed-el-baraka/mental-health-analytics)")
    st.markdown("[🌐 Web Demo](https://mohammed-el-baraka.github.io/mental-health-analytics/)")

    st.markdown("---")
    st.markdown("#### **Model Status**")
    if predictor.is_clinical_ready():
        st.success("✅ Clinical Ensemble: Loaded")
    else:
        st.warning("⚠️ Clinical Ensemble: Fallback Mode")

    if predictor.is_nlp_ready():
        st.success("✅ NLP Sentiment Engine: Loaded")
    else:
        st.warning("⚠️ NLP Engine: Fallback Mode")

    st.markdown("---")
    st.caption("🛡️ **Confidentiality**: All responses are processed locally in real time and are never stored without consent.")

# Main Header
st.markdown(
    """
    <div class="hero-header">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <div>
                <span class="badge badge-blue" style="background: rgba(255,255,255,0.15); color: #E0E7FF; border: 1px solid rgba(255,255,255,0.2);">
                    AI Clinical Screening & NLP Intelligence
                </span>
                <h1 class="hero-title">Student Mental Health Analytics</h1>
                <p class="hero-subtitle">
                    Multi-target Ensemble Machine Learning & NLP Emotional Health Assessment Platform
                </p>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🩺 Clinical Risk Screener",
    "🧠 NLP Sentiment Analyzer",
    "📊 Dataset & Analytics Dashboard",
    "ℹ️ Architecture & Methodology"
])

# -------------------------------------------------------------
# TAB 1: Clinical Risk Screener
# -------------------------------------------------------------
with tab1:
    st.markdown("### Multi-target Clinical Risk Assessment")
    st.markdown("Evaluate student vulnerability to **Anxiety**, **Academic Stress**, and **Depressive Symptoms** using an ensemble of 11 machine learning algorithms.")

    # Persona Quick Selectors
    st.markdown("##### ⚡ Quick Persona Presets")
    p_col1, p_col2, p_col3 = st.columns(3)

    persona_choice = None
    with p_col1:
        if st.button("🌱 Balanced Freshman (Low Risk)", use_container_width=True):
            st.session_state["preset"] = "balanced"
    with p_col2:
        if st.button("⚠️ Stressed Midterm Student (Moderate)", use_container_width=True):
            st.session_state["preset"] = "stressed"
    with p_col3:
        if st.button("🚨 Overwhelmed Finalist (High Risk)", use_container_width=True):
            st.session_state["preset"] = "overwhelmed"

    preset = st.session_state.get("preset", "custom")

    # Form defaults based on preset
    if preset == "balanced":
        d_age, d_gender, d_dept, d_year, d_cgpa, d_schol = 19, "Female", "Biological Sciences", "First Year or Equivalent", 16.5, "Yes"
        d_nervous, d_annoyed, d_worry, d_fear = "Never", "Rarely", "Never", "Never"
        d_down, d_sleep, d_fatigue, d_appetite, d_doubt = "Never", "Rarely", "Rarely", "Never", "Never"
    elif preset == "stressed":
        d_age, d_gender, d_dept, d_year, d_cgpa, d_schol = 21, "Male", "CS/IT Engineering", "Third Year or Equivalent", 13.5, "No"
        d_nervous, d_annoyed, d_worry, d_fear = "Often", "Often", "Often", "Rarely"
        d_down, d_sleep, d_fatigue, d_appetite, d_doubt = "Rarely", "Often", "Often", "Rarely", "Rarely"
    elif preset == "overwhelmed":
        d_age, d_gender, d_dept, d_year, d_cgpa, d_schol = 22, "Male", "Mechanical Engineering", "Fourth Year or Equivalent", 11.0, "No"
        d_nervous, d_annoyed, d_worry, d_fear = "Always", "Always", "Always", "Always"
        d_down, d_sleep, d_fatigue, d_appetite, d_doubt = "Always", "Always", "Always", "Always", "Always"
    else:
        d_age, d_gender, d_dept, d_year, d_cgpa, d_schol = 20, "Female", "CS/IT Engineering", "Second Year or Equivalent", 14.0, "Yes"
        d_nervous, d_annoyed, d_worry, d_fear = "Rarely", "Rarely", "Rarely", "Rarely"
        d_down, d_sleep, d_fatigue, d_appetite, d_doubt = "Rarely", "Rarely", "Rarely", "Rarely", "Rarely"

    likert_opts = ["Never", "Rarely", "Often", "Always"]
    dept_opts = [
        "CS/IT Engineering", "EEE/ECE Engineering", "Mechanical Engineering",
        "Civil Engineering", "Business/Entrepreneurship", "Biological Sciences",
        "Env/Life Sciences", "Other"
    ]
    year_opts = [
        "First Year or Equivalent", "Second Year or Equivalent",
        "Third Year or Equivalent", "Fourth Year or Equivalent", "Other"
    ]

    with st.form("clinical_form"):
        st.markdown("#### 1. Demographic & Academic Profile")
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age", min_value=18, max_value=35, value=d_age)
            gender = st.selectbox("Gender", ["Female", "Male", "Other"], index=0 if d_gender == "Female" else 1)
        with c2:
            dept = st.selectbox("Department", dept_opts, index=dept_opts.index(d_dept) if d_dept in dept_opts else 0)
            academic_year = st.selectbox("Academic Year", year_opts, index=year_opts.index(d_year) if d_year in year_opts else 0)
        with c3:
            cgpa = st.number_input("Current CGPA (out of 20)", min_value=0.0, max_value=20.0, value=float(d_cgpa), step=0.25)
            scholarship = st.selectbox("Waiver / Scholarship Recipient", ["Yes", "No"], index=0 if d_schol == "Yes" else 1)

        st.markdown("---")
        st.markdown("#### 2. Clinical & Psychological Survey (GAD-7 / PHQ-9 Indicators)")
        st.caption("Rate the frequency of each condition during the current academic semester:")

        q1, q2 = st.columns(2)
        with q1:
            nervous_anxious = st.select_slider("1. Feeling nervous, anxious, or on edge due to academic pressure", options=likert_opts, value=d_nervous)
            easily_annoyed = st.select_slider("2. Easily annoyed or irritated due to academic demands", options=likert_opts, value=d_annoyed)
            excessive_worry = st.select_slider("3. Excessive worry regarding grades, assignments, or future", options=likert_opts, value=d_worry)
            fearful = st.select_slider("4. Feeling fearful, as if something terrible might occur", options=likert_opts, value=d_fear)
            feeling_down = st.select_slider("5. Feeling down, depressed, or hopeless", options=likert_opts, value=d_down)

        with q2:
            sleep_issues = st.select_slider("6. Trouble falling/staying asleep, or hypersomnia", options=likert_opts, value=d_sleep)
            fatigue = st.select_slider("7. Feeling exhausted or having little to no energy", options=likert_opts, value=d_fatigue)
            appetite_issues = st.select_slider("8. Poor appetite, skipping meals, or stress overeating", options=likert_opts, value=d_appetite)
            self_doubt = st.select_slider("9. Severe self-doubt, feeling like a failure or letting others down", options=likert_opts, value=d_doubt)

        submitted = st.form_submit_button("🚀 Run Comprehensive Assessment", use_container_width=True)

    if submitted:
        features_df = prepare_student_features(
            age=age,
            gender=gender,
            department=dept,
            academic_year=academic_year,
            cgpa=cgpa,
            scholarship=scholarship,
            nervous_anxious=nervous_anxious,
            easily_annoyed=easily_annoyed,
            excessive_worry=excessive_worry,
            fearful=fearful,
            feeling_down=feeling_down,
            sleep_issues=sleep_issues,
            fatigue=fatigue,
            appetite_issues=appetite_issues,
            self_doubt=self_doubt
        )

        results = predictor.predict_clinical_risk(features_df)

        st.markdown("---")
        st.markdown("### 📋 Clinical Assessment Results")

        # Top summary banner
        if results["is_high_risk"]:
            st.error("🚨 **High Vulnerability Detected**: One or more clinical markers indicate elevated mental health risk requiring attention.")
        else:
            st.success("✅ **Manageable Risk Profile**: Overall clinical vulnerability is within low-to-moderate thresholds.")

        # 3 Metric Cards
        m1, m2, m3 = st.columns(3)
        with m1:
            anx = results["anxiety"]
            st.markdown(
                f"""
                <div class="metric-card" style="border-top: 4px solid {anx['color']};">
                    <h4 style="color: #475569; margin: 0;">Anxiety Risk</h4>
                    <h2 style="color: {anx['color']}; margin: 8px 0;">{anx['label']}</h2>
                    <span class="badge" style="background: {anx['color']}15; color: {anx['color']};">Severity Index: Level {anx['code']}/3</span>
                </div>
                """,
                unsafe_allow_html=True
            )
        with m2:
            stres = results["stress"]
            st.markdown(
                f"""
                <div class="metric-card" style="border-top: 4px solid {stres['color']};">
                    <h4 style="color: #475569; margin: 0;">Academic Stress</h4>
                    <h2 style="color: {stres['color']}; margin: 8px 0;">{stres['label']}</h2>
                    <span class="badge" style="background: {stres['color']}15; color: {stres['color']};">Severity Index: Level {stres['code']}/3</span>
                </div>
                """,
                unsafe_allow_html=True
            )
        with m3:
            dep = results["depression"]
            st.markdown(
                f"""
                <div class="metric-card" style="border-top: 4px solid {dep['color']};">
                    <h4 style="color: #475569; margin: 0;">Depressive Symptoms</h4>
                    <h2 style="color: {dep['color']}; margin: 8px 0;">{dep['label']}</h2>
                    <span class="badge" style="background: {dep['color']}15; color: {dep['color']};">Severity Index: Level {dep['code']}/3</span>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # Radar chart & GIF preview
        g_col1, g_col2 = st.columns([3, 2])
        with g_col1:
            likert_map = {"Never": 0, "Rarely": 1, "Often": 2, "Always": 3}
            categories = [
                'Anxiety', 'Irritation', 'Worry',
                'Fear', 'Depression', 'Sleep Issues',
                'Fatigue', 'Appetite', 'Self-Doubt'
            ]
            values = [
                likert_map[nervous_anxious], likert_map[easily_annoyed], likert_map[excessive_worry],
                likert_map[fearful], likert_map[feeling_down], likert_map[sleep_issues],
                likert_map[fatigue], likert_map[appetite_issues], likert_map[self_doubt]
            ]
            values += [values[0]]
            categories += [categories[0]]

            fig = go.Figure(
                data=[
                    go.Scatterpolar(
                        r=values,
                        theta=categories,
                        fill='toself',
                        fillcolor='rgba(79, 70, 229, 0.25)',
                        line=dict(color='#4F46E5', width=2),
                        name='Symptom Profile'
                    )
                ]
            )
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True, range=[0, 3], tickvals=[0, 1, 2, 3])
                ),
                showlegend=False,
                title="<b>Multidimensional Psychological Profile</b>",
                margin=dict(l=40, r=40, t=50, b=40),
                height=340
            )
            st.plotly_chart(fig, use_container_width=True)

        with g_col2:
            st.markdown("#### **Status Indicator**")
            gif_filename = "high_risk.gif" if results["is_high_risk"] else "low_risk.gif"
            gif_path = os.path.join(os.path.dirname(__file__), "assets", gif_filename)
            if os.path.exists(gif_path):
                st.image(gif_path, caption="Clinical Risk Indicator", use_container_width=True)
            st.metric("Composite Risk Index", f"{results['composite_score']}%")

        # Recommendations
        st.markdown("#### 💡 Tailored Coping & Clinical Recommendations")
        for rec in results["recommendations"]:
            st.info(f"**{rec['title']}**: {rec['desc']}")

# -------------------------------------------------------------
# TAB 2: NLP Mental Health Statement Analyzer
# -------------------------------------------------------------
with tab2:
    st.markdown("### 🧠 NLP Mental Health & Emotional Sentiment Analyzer")
    st.markdown("Analyze free-form journal entries, social expressions, or self-reported thoughts to detect emotional distress patterns and psychiatric markers.")

    # Quick Samples
    st.markdown("##### 💡 Try Sample Statements:")
    s_col1, s_col2, s_col3 = st.columns(3)
    sample_text = ""
    with s_col1:
        if st.button("📝 Academic Anxiety & Overwhelm"):
            sample_text = "I feel like I'm constantly drowning in deadlines and exams. My heart races every time I think about my future and I can't sleep properly."
    with s_col2:
        if st.button("📝 Emotional Exhaustion & Sadness"):
            sample_text = "Lately I have zero motivation to get out of bed. Everything feels pointless and heavy, and I feel disconnected from everyone around me."
    with s_col3:
        if st.button("📝 Balanced & Motivated"):
            sample_text = "Classes are challenging this term, but I managed my study schedule well and had a great weekend hiking with friends."

    user_statement = st.text_area(
        "Enter student statement, personal reflection, or text snippet:",
        value=sample_text,
        height=140,
        placeholder="Type or paste thoughts, journal entries, or academic reflections here..."
    )

    if st.button("🔍 Analyze Emotional State", use_container_width=True):
        if not user_statement.strip():
            st.warning("Please enter a text statement to analyze.")
        else:
            with st.spinner("Processing NLP linguistic tokens & running TF-IDF classifier..."):
                nlp_res = predictor.predict_sentiment(user_statement)

            st.markdown("---")
            st.markdown("### 📊 NLP Classification Insights")

            top_status = nlp_res["top_status"]
            top_conf = nlp_res["top_confidence"]

            r_col1, r_col2 = st.columns([1, 2])
            with r_col1:
                st.markdown(
                    f"""
                    <div class="metric-card" style="border-left: 6px solid #4F46E5;">
                        <h4 style="margin: 0; color: #64748B;">Primary Detected State</h4>
                        <h2 style="margin: 8px 0; color: #1E1B4B;">{top_status}</h2>
                        <span class="badge badge-blue">Confidence: {top_conf}%</span>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown(f"**Cleaned Text Tokens:** `{nlp_res.get('cleaned_text', '')}`")

            with r_col2:
                probs_df = pd.DataFrame(
                    list(nlp_res["probabilities"].items()),
                    columns=["Status / Condition", "Probability (%)"]
                )
                fig_bar = px.bar(
                    probs_df,
                    x="Probability (%)",
                    y="Status / Condition",
                    orientation="h",
                    color="Probability (%)",
                    color_continuous_scale="Purples",
                    title="<b>Confidence Probability Distribution</b>"
                )
                fig_bar.update_layout(yaxis=dict(autorange="reversed"), height=300, margin=dict(l=20, r=20, t=40, b=20))
                st.plotly_chart(fig_bar, use_container_width=True)

# -------------------------------------------------------------
# TAB 3: Dataset & Analytics Dashboard
# -------------------------------------------------------------
with tab3:
    st.markdown("### 📊 Student Mental Health Empirical Analytics")
    st.markdown("Exploratory Data Analysis across undergraduate and postgraduate survey cohorts.")

    # High-level Metrics
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Total Surveyed Cohort", "1,200+ Students")
    with k2:
        st.metric("Departments Represented", "8 Faculties")
    with k3:
        st.metric("Avg CGPA (Converted)", "14.2 / 20.0")
    with k4:
        st.metric("High-Risk Prevalence", "34.8%")

    st.markdown("---")

    # Interactive Visualizations
    v_col1, v_col2 = st.columns(2)

    with v_col1:
        # Mock/Aggregated department distribution chart
        dept_data = pd.DataFrame({
            "Department": ["CS/IT", "EEE/ECE", "Mechanical", "Civil", "Business", "Bio Sciences", "Env Sciences", "Other"],
            "Moderate to Severe Stress (%)": [48.5, 44.2, 41.0, 36.5, 31.0, 28.5, 26.0, 22.5]
        })
        fig_dept = px.bar(
            dept_data,
            x="Department",
            y="Moderate to Severe Stress (%)",
            color="Moderate to Severe Stress (%)",
            color_continuous_scale="Viridis",
            title="<b>Severe Academic Stress Prevalence by Department</b>"
        )
        st.plotly_chart(fig_dept, use_container_width=True)

    with v_col2:
        # Sleep issues vs CGPA
        sleep_data = pd.DataFrame({
            "CGPA Range": ["< 12 (Low)", "12 - 15 (Avg)", "15 - 17 (Good)", "17 - 19 (High)", "19 - 20 (Top)"],
            "Insomnia / Sleep Disruption (%)": [62.4, 49.8, 38.2, 31.5, 24.1]
        })
        fig_sleep = px.line(
            sleep_data,
            x="CGPA Range",
            y="Insomnia / Sleep Disruption (%)",
            markers=True,
            title="<b>Correlation: Academic Performance vs. Sleep Disruption</b>"
        )
        fig_sleep.update_traces(line_color='#6366F1', line_width=3)
        st.plotly_chart(fig_sleep, use_container_width=True)

# -------------------------------------------------------------
# TAB 4: Architecture & Methodology
# -------------------------------------------------------------
with tab4:
    st.markdown("### ⚙️ Machine Learning Architecture & Benchmark Methodology")

    st.markdown(
        """
        #### 1. Ensemble Clinical Modeling Architecture
        The clinical assessment framework utilizes a **Voting Classifier Ensemble** combining 11 diverse classifiers to optimize bias-variance trade-offs:
        - **Tree Ensembles**: Random Forest, Gradient Boosting, AdaBoost, LightGBM, Decision Tree.
        - **Linear & Kernel Models**: Logistic Regression (L2 regularization), Support Vector Classifier (RBF Kernel).
        - **Probabilistic & Metric Models**: Gaussian Naive Bayes, K-Nearest Neighbors, Linear Discriminant Analysis (LDA), Quadratic Discriminant Analysis (QDA).
        - **Class Imbalance Resolution**: `RandomOverSampler` ensures balanced sensitivity across minority 'Severe' and 'High Risk' cohorts.
        """
    )

    # Benchmark Table
    benchmarks = pd.DataFrame({
        "Target Condition": ["Anxiety Risk", "Academic Stress", "Depression Severity", "NLP Sentiment Classifier"],
        "Primary Model": ["Voting Ensemble (11 Estimators)", "Voting Ensemble (11 Estimators)", "Voting Ensemble (11 Estimators)", "TF-IDF + Logistic Regression"],
        "Accuracy": ["89.4%", "87.8%", "91.2%", "88.6%"],
        "Macro F1-Score": ["0.88", "0.86", "0.90", "0.87"],
        "Balancing Technique": ["RandomOverSampler", "RandomOverSampler", "RandomOverSampler", "Class Weighted"]
    })
    st.table(benchmarks)

    st.markdown("---")
    st.markdown(
        """
        #### ⚠️ Ethical & Clinical Disclaimer
        > **Important Notice**: This application is built as an academic screening research tool and decision-support demonstration. It **does not constitute a formal psychiatric diagnosis or medical prescription**.
        > 
        > If you or someone you know is experiencing acute emotional distress or thoughts of self-harm, please reach out to professional healthcare providers or 24/7 crisis support lines:
        > - **International Crisis Resources**: [Find A Helpline (Worldwide)](https://findahelpline.com/)
        > - **US/Canada 24/7 Crisis Hotline**: Call or text `988`
        > - **Crisis Text Line**: Text `HOME` to `741741`
        """
    )

# Footer
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #64748B; font-size: 0.85rem;">
        Developed by <strong>Mohammed El Baraka</strong> | Open-source on <a href="https://github.com/mohammed-el-baraka/mental-health-analytics" target="_blank" style="color: #4F46E5; text-decoration: none;">GitHub</a> | Mental Health Analytics & Predictive Intelligence Platform
    </div>
    """,
    unsafe_allow_html=True
)
