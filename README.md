# CareVeda Market Research Dashboard

**AI-Assisted Primary Market Research · WAI Individual Project · Entrepreneurial Marketing**

> Validating core go-to-market assumptions for CareVeda — a zero-to-one eldercare startup targeting urban India's $5.7B home healthcare market.

---

## 🚀 Live Dashboard

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app-url.streamlit.app)

---

## 📊 What This Dashboard Does

This Streamlit dashboard is the **living market intelligence layer** for CareVeda's pre-launch validation study. It runs a 4-stage AI analysis pipeline on 80 survey responses from the target persona (urban professionals, 35–55, Tier-1 Indian cities) and surfaces 7 visual insight panels.

### 7 Insight Panels

| Panel | Title | Key Insight |
|-------|-------|-------------|
| P1 | WTP Distribution | Bimodal WTP confirms need for tiered pricing |
| P2 | Buyer Archetype Clusters | K-Means reveals 3 distinct segments beyond monolithic persona |
| P3 | Feature Importance Heatmap | CNA Certification ranks #1 across ALL segments |
| P4 | Anxiety Radar | "Medical Emergency" is the peak anxiety trigger (4.5/5) |
| P5 | Sentiment Analysis | 'Certified' & 'reliable' drive positive word association |
| P6 | Channel Trust Index | Doctor referral dominates at 62% trust score |
| P7 | Assumption Scorecard | 2 confirmed, 2 refined — core hypothesis holds |

---

## 🛠️ Setup & Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/careveda-dashboard.git
cd careveda-dashboard
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate the dataset (first time only)
```bash
python generate_data.py
```

### 4. Launch the dashboard
```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## 📁 File Structure

```
careveda-dashboard/
├── app.py                    # Main Streamlit dashboard
├── generate_data.py          # Synthetic dataset generator
├── requirements.txt          # Python dependencies
├── README.md                 # This file
└── data/
    └── survey_responses_clean.csv   # Survey dataset (n=80)
```

---

## 🚀 Deploy to Streamlit Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app** → select your repo → set `app.py` as the main file
4. Click **Deploy** — live in ~2 minutes

> **Note:** The app auto-generates the dataset if `data/survey_responses_clean.csv` is not found, so it works immediately after deployment.

---

## 🤖 AI Tools Used

| Stage | Tool | Purpose |
|-------|------|---------|
| Survey Design | Claude (Anthropic) | Question bias review & rewrites |
| Synthetic Data | Claude (Anthropic) | 30 synthetic respondent profiles |
| Segmentation | scikit-learn KMeans | 3-cluster buyer archetype discovery |
| Sentiment | Rule-based NLP | Open-text sentiment classification |
| Strategy Synthesis | Claude (Anthropic) | Recommendation generation |

---

## 📋 Research Context

- **Role:** Market Research Consultant
- **Startup:** CareVeda — Holistic Certified In-Home Eldercare
- **Stage:** Zero-to-One / Idea Phase
- **Market:** India's Urban Eldercare (SAM: $5.7B, SAM CAGR: 19%)
- **Target Persona:** Urban adult child, 35–55, INR 30+ LPA, parents living alone in Tier-1 city

---

## 📚 Academic References

Full references in the accompanying WAI Report (APA format):
- Christensen et al. (2016) — Jobs-to-be-Done Framework
- Mayer et al. (1995) — Integrative Model of Organizational Trust
- HelpAge India (2018) — State of Elderly in India
- WHO (2022) — Ageing and Health

---

*WAI Individual Project · Entrepreneurial Marketing · Confidential — For Academic Submission Only*
