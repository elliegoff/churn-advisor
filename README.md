# Telecom Churn Risk Advisor

QM 38900 individual project (Ellie Goff). Streamlit app that scores how likely a telecom customer is to cancel,
explains why in plain language, shows which customer groups are most at risk, and writes a short retention brief.

Files: `app.py` (the app), `requirements.txt`, `telco_churn_cleaned.csv` (cleaned IBM Telco Customer Churn data),
`final_prompt.txt` (the prompt used by the AI retention advisor).

Optional AI advisor: add `GROQ_API_KEY` (and optionally `GROQ_MODEL`) in the app's Secrets. The rest of the app works without it.
