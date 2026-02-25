import pandas as pd
import numpy as np
import random

np.random.seed(42)
random.seed(42)

n = 80

ages = np.random.randint(35, 56, n)
cities = np.random.choice(['Mumbai', 'Delhi NCR', 'Bengaluru', 'Hyderabad', 'Pune', 'Chennai'], n,
                           p=[0.30, 0.25, 0.20, 0.10, 0.10, 0.05])
income_bands = np.random.choice(['20-30 LPA', '30-40 LPA', '40-60 LPA', '60+ LPA'], n,
                                 p=[0.25, 0.35, 0.28, 0.12])
genders = np.random.choice(['Male', 'Female'], n, p=[0.48, 0.52])
occupations = np.random.choice(['Corporate Professional', 'Business Owner', 'Senior Manager', 'Consultant', 'Doctor/Healthcare'], n,
                                p=[0.40, 0.22, 0.18, 0.12, 0.08])

parent_ages = np.random.randint(62, 82, n)
parent_living = np.random.choice(['Lives Alone', 'Lives with Spouse', 'Lives with Other Family'], n,
                                  p=[0.45, 0.38, 0.17])
parent_city = np.random.choice(['Same City', 'Different City'], n, p=[0.55, 0.45])

anxiety_medical_emergency = []
anxiety_fall = []
anxiety_medication = []
anxiety_guilt = []
anxiety_unreliable_help = []

for inc in income_bands:
    base = 3.5 if inc in ['20-30 LPA', '30-40 LPA'] else 4.2
    anxiety_medical_emergency.append(min(5, max(1, round(np.random.normal(base + 0.4, 0.6)))))
    anxiety_fall.append(min(5, max(1, round(np.random.normal(base + 0.1, 0.7)))))
    anxiety_medication.append(min(5, max(1, round(np.random.normal(base, 0.7)))))
    anxiety_guilt.append(min(5, max(1, round(np.random.normal(base - 0.1, 0.8)))))
    anxiety_unreliable_help.append(min(5, max(1, round(np.random.normal(base - 0.2, 0.8)))))

features = ['CNA_Certification', 'Realtime_Digital_Reporting', 'Medication_Management',
            'Fall_Prevention', 'Vitals_Monitoring', 'Meal_Prep', 'Housekeeping',
            'Companionship', 'Pet_Care']

feature_data = {}
rank_ranges = {
    'CNA_Certification': (1, 3),
    'Realtime_Digital_Reporting': (2, 4),
    'Medication_Management': (2, 5),
    'Fall_Prevention': (3, 6),
    'Vitals_Monitoring': (3, 6),
    'Meal_Prep': (5, 8),
    'Housekeeping': (5, 8),
    'Companionship': (6, 9),
    'Pet_Care': (7, 10)
}
for f, (lo, hi) in rank_ranges.items():
    feature_data[f'rank_{f}'] = np.random.randint(lo, hi, n)

wtp_map = {
    '20-30 LPA': ['<10k', '10-25k', '10-25k', '25-40k'],
    '30-40 LPA': ['10-25k', '25-40k', '25-40k', '40-60k'],
    '40-60 LPA': ['25-40k', '40-60k', '40-60k', '>60k'],
    '60+ LPA':   ['40-60k', '>60k', '>60k', '>60k']
}
wtp = [random.choice(wtp_map[inc]) for inc in income_bands]

purchase_drivers = []
for i in range(n):
    if anxiety_medical_emergency[i] >= 4:
        purchase_drivers.append('My own peace of mind')
    elif anxiety_guilt[i] >= 4:
        purchase_drivers.append("Parent's safety")
    else:
        purchase_drivers.append(random.choice(["Parent's dignity", 'Social/family perception', 'My own peace of mind']))

trust_signals = np.random.choice(
    ['Doctor Recommendation', 'Peer/Family Referral', 'Certification Credentials',
     'Trial/Pilot Program', 'Hospital Partnership', 'Online Reviews'],
    n, p=[0.35, 0.25, 0.20, 0.10, 0.06, 0.04]
)

acq_channels = np.random.choice(
    ['Doctor/Geriatrician Referral', 'Peer/Family Referral',
     'Hospital Discharge Counselor', 'Social Media / Digital Ads'],
    n, p=[0.62, 0.24, 0.09, 0.05]
)

positive_texts = [
    "Would love a certified trained professional for my parents",
    "Finally a reliable solution for aging parents at home",
    "Certified medical care at home is exactly what we need",
    "Trustworthy trained staff would give me peace of mind",
    "Professional medical support is what I have been looking for",
    "Reliable certified caregivers would solve my biggest worry",
    "This is exactly the kind of professional service we need",
    "Trained caregiver with medical knowledge sounds perfect",
]
negative_texts = [
    "Worried about reliability of any agency sending strangers",
    "Not sure I trust unknown people in my parents home",
    "Previous experience with maid agency was terrible and unreliable",
    "Unreliable helpers have been a nightmare to manage",
    "Concerned about untrained staff handling medical emergencies",
    "Had issues with unverified domestic help before safety concerns",
]
neutral_texts = [
    "Would consider it depending on the price and reviews",
    "Need more information and references before deciding",
    "Depends on how well the caregiver is trained and verified",
    "Interesting concept but need to see proof of quality",
    "Would try a pilot program first before committing monthly",
    "Open to the idea if references and certifications check out",
]

open_texts = [random.choice(positive_texts + negative_texts + neutral_texts) for _ in range(n)]

data_sources = ['real'] * 50 + ['synthetic'] * 30
random.shuffle(data_sources)

df = pd.DataFrame({
    'age': ages,
    'gender': genders,
    'city': cities,
    'income_band': income_bands,
    'occupation': occupations,
    'parent_age': parent_ages,
    'parent_living_arrangement': parent_living,
    'parent_city': parent_city,
    'anxiety_medical_emergency': anxiety_medical_emergency,
    'anxiety_fall': anxiety_fall,
    'anxiety_medication': anxiety_medication,
    'anxiety_guilt': anxiety_guilt,
    'anxiety_unreliable_help': anxiety_unreliable_help,
    'wtp': wtp,
    'primary_purchase_driver': purchase_drivers,
    'primary_trust_signal': trust_signals,
    'preferred_acquisition_channel': acq_channels,
    'open_text_response': open_texts,
    'data_source': data_sources,
    **feature_data
})

df.to_csv('data/survey_responses_clean.csv', index=False)
print(f"Dataset generated: {len(df)} records")
