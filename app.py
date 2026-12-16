"""Telecom Churn Risk Advisor
QM 38900 Individual Project - Ellie Goff

Streamlit app that (1) scores how likely a telecom customer is to cancel,
(2) explains the main reasons in plain language, (3) shows which customer groups
carry the most risk, and (4) writes a short retention brief for a non-technical manager.
"""
import os
import re

import matplotlib
import numpy as np
import pandas as pd
import requests
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ----------------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------------
DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "telco_churn_cleaned.csv")
RANDOM_STATE = 42
DROP_TOTAL = False  # decided from the collinearity check (see analysis); True removes TotalCharges
NAVY, TEAL, CORAL, GRAY = "#1F3A5F", "#2A9D8F", "#E76F51", "#6B7280"

CAT = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
       "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
       "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]

# ----------------------------------------------------------------------------------
# Prompt engineered for the AI retention advisor (also saved as final_prompt.txt)
# ----------------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a customer-retention advisor for a telecom company. You write short, practical guidance for a non-technical retention manager.

Rules:
- Use ONLY the customer facts and model factors provided. Do not invent offers, prices, discounts, or customer details.
- Explain the risk in plain language. No statistics jargon.
- The risk score is a ranking tool, not a certainty. Never say the customer "will" leave; say "is more likely" or "is less likely" to leave.
- Recommend exactly 3 specific actions, each tied to one of the factors provided.
- If the risk tier is Low, focus on keeping the customer happy instead of urgent retention offers.
- Keep the whole answer under 150 words.
- Format: one summary sentence, then a numbered list of 3 actions, then one final line starting with "Why this matters:"."""

USER_TEMPLATE = """Customer profile:
{profile}

Model output:
- Churn risk tier: {tier} (risk score {score} out of 100)
- Historical cancellation rate for customers in this tier: {rate}

Factors raising this customer's risk:
{up}

Factors lowering this customer's risk:
{down}

Write the retention brief."""

# ----------------------------------------------------------------------------------
# Data and models
# ----------------------------------------------------------------------------------
def add_scaled(df):
    d = df.copy()
    d["tenure_years"] = d["tenure"] / 12.0
    d["monthly_per10"] = d["MonthlyCharges"] / 10.0
    d["total_per1000"] = d["TotalCharges"] / 1000.0
    return d


def num_cols(drop_total=DROP_TOTAL):
    return ["tenure_years", "monthly_per10"] + ([] if drop_total else ["total_per1000"])


def make_pre(drop_total=DROP_TOTAL):
    return ColumnTransformer([
        ("num", "passthrough", num_cols(drop_total)),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), CAT),
    ])


def make_lr(drop_total=DROP_TOTAL):
    return Pipeline([("pre", make_pre(drop_total)),
                     ("clf", LogisticRegression(class_weight="balanced", max_iter=3000))])


def make_rf(drop_total=DROP_TOTAL):
    return Pipeline([("pre", make_pre(drop_total)),
                     ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                    class_weight="balanced_subsample",
                                                    random_state=RANDOM_STATE, n_jobs=-1))])


def load_data():
    return pd.read_csv(DATA_FILE)


def metrics_at(y_true, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    return {"AUC": roc_auc_score(y_true, proba), "Recall": recall_score(y_true, pred),
            "Precision": precision_score(y_true, pred), "F1": f1_score(y_true, pred),
            "Accuracy": accuracy_score(y_true, pred)}


def odds_table(lr):
    pre, clf = lr.named_steps["pre"], lr.named_steps["clf"]
    enc = pre.named_transformers_["cat"]
    names, groups = [], []
    pretty_num = {"tenure_years": "Each extra year of tenure",
                  "monthly_per10": "Each extra $10 of monthly bill",
                  "total_per1000": "Each extra $1,000 paid in total"}
    for n in pre.transformers_[0][2]:
        names.append(pretty_num[n]); groups.append(n)
    for i, feat in enumerate(CAT):
        cats = list(enc.categories_[i])
        ref = cats[enc.drop_idx_[i]]
        for c in cats:
            if c != ref:
                names.append(f"{LABELS.get(feat, feat)}: {c} (vs {ref})"); groups.append(feat)
    assert len(names) == len(clf.coef_[0])
    return pd.DataFrame({"factor": names, "group": groups, "coef": clf.coef_[0],
                         "odds_ratio": np.exp(clf.coef_[0])})


def rf_importance(rf):
    pre, clf = rf.named_steps["pre"], rf.named_steps["clf"]
    enc = pre.named_transformers_["cat"]
    groups = list(pre.transformers_[0][2])
    for i, feat in enumerate(CAT):
        cats = list(enc.categories_[i])
        groups += [feat] * (len(cats) - 1)
    s = pd.Series(clf.feature_importances_, index=groups).groupby(level=0).sum()
    return s.sort_values(ascending=False)


@st.cache_resource(show_spinner="Training the models (about 10 seconds)...")
def build_bundle(drop_total=DROP_TOTAL):
    df = load_data()
    X = add_scaled(df.drop(columns=["customerID", "Churn"]))
    y = df["Churn"].values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    lr, rf = make_lr(drop_total), make_rf(drop_total)
    cv_auc = {"Logistic regression": cross_val_score(make_lr(drop_total), Xtr, ytr, cv=cv, scoring="roc_auc"),
              "Random forest": cross_val_score(make_rf(drop_total), Xtr, ytr, cv=cv, scoring="roc_auc")}
    oof = cross_val_predict(make_lr(drop_total), Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
    lr.fit(Xtr, ytr); rf.fit(Xtr, ytr)
    p_lr, p_rf = lr.predict_proba(Xte)[:, 1], rf.predict_proba(Xte)[:, 1]

    # Risk tiers: cut points from out-of-sample training scores (bottom 40% / middle 35% / top 25%)
    cut_low, cut_high = np.percentile(oof, [40, 75])

    def tier_of(p):
        return "Low" if p < cut_low else ("Medium" if p < cut_high else "High")

    tiers_te = np.array([tier_of(p) for p in p_lr])
    tier_stats = {t: {"share": float((tiers_te == t).mean()), "churn_rate": float(yte[tiers_te == t].mean())}
                  for t in ["Low", "Medium", "High"]}

    # Out-of-sample score for every customer (train = cross-validated, test = held out)
    scores = pd.Series(index=X.index, dtype=float)
    scores.loc[Xtr.index] = oof
    scores.loc[Xte.index] = p_lr

    pre = lr.named_steps["pre"]
    xmean = pre.transform(Xtr).mean(axis=0)
    return {"df": df, "X": X, "Xtr": Xtr, "Xte": Xte, "ytr": ytr, "yte": yte, "lr": lr, "rf": rf,
            "p_lr": p_lr, "p_rf": p_rf, "cv_auc": cv_auc, "cut_low": cut_low, "cut_high": cut_high,
            "tier_of": tier_of, "tier_stats": tier_stats, "scores": scores, "xmean": xmean,
            "metrics": {"Logistic regression": metrics_at(yte, p_lr), "Random forest": metrics_at(yte, p_rf)},
            "odds": odds_table(lr), "imp": rf_importance(rf)}


# ----------------------------------------------------------------------------------
# Explaining one customer
# ----------------------------------------------------------------------------------
LABELS = {"gender": "Gender", "PhoneService": "Phone service", "MultipleLines": "Multiple lines",
          "OnlineBackup": "Online backup", "DeviceProtection": "Device protection", "StreamingTV": "Streaming TV",
          "StreamingMovies": "Streaming movies", "InternetService": "Internet service", "PaymentMethod": "Payment method", "TechSupport": "Tech support",
          "OnlineSecurity": "Online security", "PaperlessBilling": "Paperless billing", "SeniorCitizen": "Senior citizen",
          "Partner": "Has a partner", "Dependents": "Has dependents", "Contract": "Contract"}


def describe(feat, row):
    if feat == "tenure_years": return f"Tenure: {int(row['tenure'])} months"
    if feat == "monthly_per10": return f"Monthly bill: ${row['MonthlyCharges']:.0f}"
    if feat == "total_per1000": return f"Total paid so far: ${row['TotalCharges']:,.0f}"
    return f"{LABELS.get(feat, feat)}: {row[feat]}"


# Pricing and streaming columns overlap with each other (the bill mostly reflects the services chosen),
# so their individual effects are unstable. The customer explanation sticks to the clearer factors.
EXPLAIN_FACTORS = {"tenure_years", "Contract", "InternetService", "PaymentMethod", "TechSupport",
                   "OnlineSecurity", "PaperlessBilling", "SeniorCitizen", "Partner", "Dependents"}


def explain(bundle, row_df):
    """Contribution of each original factor versus the average customer (logistic regression)."""
    lr = bundle["lr"]
    pre, clf = lr.named_steps["pre"], lr.named_steps["clf"]
    x = pre.transform(row_df)[0]
    contrib = clf.coef_[0] * (x - bundle["xmean"])
    groups = bundle["odds"]["group"].values
    s = pd.Series(contrib, index=groups).groupby(level=0).sum()
    s = s[s.index.isin(EXPLAIN_FACTORS)].sort_values()
    row = row_df.iloc[0]
    up = [(g, describe(g, row), v) for g, v in s[::-1].items() if v > 0.05][:3]
    down = [(g, describe(g, row), v) for g, v in s.items() if v < -0.05][:3]
    return up, down


ACTIONS = {
    "Contract": "Offer an incentive to move from month-to-month to a one- or two-year contract.",
    "tenure_years": "Add a check-in call or onboarding follow-up, since newer customers leave most often.",
    "InternetService": "Check fiber service quality and whether the plan fits what the customer actually uses.",
    "PaymentMethod": "Encourage automatic payment (bank or card) with a small perk, since electronic-check payers leave more.",
    "TechSupport": "Offer a free trial of tech support, which customers with it are less likely to leave.",
    "OnlineSecurity": "Offer a trial of online security, a service tied to staying longer.",
    "monthly_per10": "Review the plan for a better price-to-value fit; high monthly bills are tied to leaving.",
    "total_per1000": "Reward their loyalty so far with a personal thank-you or loyalty perk.",
    "PaperlessBilling": "Make sure billing is clear and easy to understand; billing friction can push customers away.",
    "SeniorCitizen": "Offer a simple, assisted way to review the plan, such as a phone call from a support agent.",
    "StreamingTV": "Check whether the streaming add-ons match what the customer uses.",
    "StreamingMovies": "Check whether the streaming add-ons match what the customer uses.",
}


def rule_based_actions(up):
    out = []
    for g, _, _ in up:
        if g in ACTIONS and ACTIONS[g] not in out:
            out.append(ACTIONS[g])
    generic = ["Reach out personally to ask how their service is going.",
               "Review whether their current plan still fits their needs.",
               "Thank them for their loyalty and make sure they know their support options."]
    for g in generic:
        if len(out) >= 3: break
        out.append(g)
    return out[:3]


def get_secret(name, default=None):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name, default)


def call_llm(system, user, key, model):
    payload = {"model": model, "temperature": 0.3, "max_tokens": 1500,
               "messages": [{"role": "system", "content": system},
                            {"role": "user", "content": user}]}
    if model.startswith("openai/gpt-oss"):
        payload["reasoning_effort"] = "low"  # keeps the model from spending its token budget on hidden reasoning
    r = requests.post("https://api.groq.com/openai/v1/chat/completions",
                      headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                      json=payload, timeout=45)
    r.raise_for_status()
    text = (r.json()["choices"][0]["message"].get("content") or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if not text:
        raise ValueError("the model returned an empty answer")
    return text


# ----------------------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------------------
def style_ax(ax):
    ax.spines[["top", "right"]].set_visible(False)


def fig_odds(bundle, n=7):
    o = bundle["odds"].copy()
    o = o[o["group"].isin(CAT) | o["group"].isin(num_cols())]
    top = pd.concat([o.nlargest(n, "odds_ratio"), o.nsmallest(n, "odds_ratio")]).drop_duplicates("factor")
    top = top.sort_values("odds_ratio")
    fig, ax = plt.subplots(figsize=(9, 5.6))
    cols = [CORAL if v > 1 else TEAL for v in top["odds_ratio"]]
    ax.barh(top["factor"], top["odds_ratio"] - 1, left=1, color=cols)
    ax.axvline(1, color=GRAY, lw=1)
    for y, v in enumerate(top["odds_ratio"]):
        ax.text(v + (0.05 if v > 1 else -0.05), y, f"{v:.2f}x", va="center", ha="left" if v > 1 else "right", fontsize=9)
    ax.set_xlabel("Odds ratio (above 1 = more likely to cancel, below 1 = less likely)")
    ax.set_xlim(-0.2, top["odds_ratio"].max() + 0.6)
    ax.set_xticks([t for t in [0, 0.5, 1, 2, 3, 4] if t <= top["odds_ratio"].max() + 0.5])
    style_ax(ax); fig.tight_layout()
    return fig


def fig_importance(bundle, n=8):
    s = bundle["imp"].head(n)[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.barh(s.index, s.values, color=NAVY)
    ax.set_xlabel("Share of the forest's decision-making"); style_ax(ax); fig.tight_layout()
    return fig


def fig_roc(bundle):
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    for name, p, c in [("Logistic regression", bundle["p_lr"], NAVY), ("Random forest", bundle["p_rf"], CORAL)]:
        fpr, tpr, _ = roc_curve(bundle["yte"], p)
        ax.plot(fpr, tpr, color=c, lw=2.2, label=f"{name} (AUC {roc_auc_score(bundle['yte'], p):.2f})")
    ax.plot([0, 1], [0, 1], "--", color=GRAY, lw=1, label="Coin flip (0.50)")
    ax.set_xlabel("Loyal customers wrongly flagged"); ax.set_ylabel("Real churners caught")
    ax.legend(loc="lower right", frameon=False, fontsize=9); style_ax(ax); fig.tight_layout()
    return fig


def fig_confusion(bundle):
    cm = confusion_matrix(bundle["yte"], (bundle["p_lr"] >= 0.5).astype(int))
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=15, fontweight="bold",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Predicted stay", "Predicted cancel"]); ax.set_yticks([0, 1], ["Actually stayed", "Actually canceled"])
    fig.tight_layout()
    return fig


def segment_table(bundle):
    d = bundle["df"].copy()
    d["Tenure"] = pd.cut(d["tenure"], [-1, 12, 24, 48, 72], labels=["0-12 mo", "13-24 mo", "25-48 mo", "49-72 mo"])
    d["score"] = bundle["scores"]
    g = d.groupby(["Contract", "Tenure"], observed=True).agg(
        Customers=("Churn", "size"), Cancel_rate=("Churn", "mean"), Avg_risk_score=("score", "mean")).reset_index()
    return g


def fig_segments(seg):
    piv = seg.pivot(index="Contract", columns="Tenure", values="Cancel_rate").reindex(
        ["Month-to-month", "One year", "Two year"])
    cnt = seg.pivot(index="Contract", columns="Tenure", values="Customers").reindex(piv.index)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    im = ax.imshow(piv.values * 100, cmap="Reds", vmin=0, vmax=60)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v, n = piv.values[i, j], cnt.values[i, j]
            if np.isnan(v): continue
            ax.text(j, i, f"{v:.0%}\n(n={int(n):,})", ha="center", va="center", fontsize=10,
                    color="white" if v * 100 > 35 else "black")
    ax.set_xticks(range(piv.shape[1]), piv.columns); ax.set_yticks(range(piv.shape[0]), piv.index)
    ax.set_xlabel("How long they've been a customer"); fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------------
EXAMPLES = {
    "Custom customer": dict(Contract="Month-to-month", tenure=24, InternetService="DSL", MonthlyCharges=60.0,
                            PaymentMethod="Mailed check", TechSupport="No", OnlineSecurity="No",
                            PaperlessBilling="No", SeniorCitizen="No", Partner="No", Dependents="No"),
    "High-risk example": dict(Contract="Month-to-month", tenure=2, InternetService="Fiber optic", MonthlyCharges=85.0,
                              PaymentMethod="Electronic check", TechSupport="No", OnlineSecurity="No",
                              PaperlessBilling="Yes", SeniorCitizen="No", Partner="No", Dependents="No"),
    "Loyal customer example": dict(Contract="Two year", tenure=60, InternetService="DSL", MonthlyCharges=55.0,
                                   PaymentMethod="Credit card (automatic)", TechSupport="Yes", OnlineSecurity="Yes",
                                   PaperlessBilling="No", SeniorCitizen="No", Partner="Yes", Dependents="Yes"),
}


def tab_check(bundle):
    df = bundle["df"]
    opts = {c: sorted(df[c].unique()) for c in CAT}
    st.subheader("Check a customer")
    st.caption("Pick an example or enter a customer's details. The app shows how likely they are to cancel, why, and what to do about it.")
    ex = st.selectbox("Start from", list(EXAMPLES), key="example")
    d = EXAMPLES[ex]
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        k = lambda n: f"{n}_{ex}"
        contract = st.selectbox("Contract", opts["Contract"], index=opts["Contract"].index(d["Contract"]), key=k("c"))
        tenure = st.slider("Months as a customer", 0, 72, d["tenure"], key=k("t"))
        internet = st.selectbox("Internet service", opts["InternetService"], index=opts["InternetService"].index(d["InternetService"]), key=k("i"))
        monthly = st.slider("Monthly bill ($)", 18.0, 120.0, float(d["MonthlyCharges"]), 0.5, key=k("m"))
        pay = st.selectbox("Payment method", opts["PaymentMethod"], index=opts["PaymentMethod"].index(d["PaymentMethod"]), key=k("p"))
        c1, c2 = st.columns(2)
        tech = c1.selectbox("Tech support", ["No", "Yes"], index=["No", "Yes"].index(d["TechSupport"]), key=k("ts"))
        sec = c2.selectbox("Online security", ["No", "Yes"], index=["No", "Yes"].index(d["OnlineSecurity"]), key=k("os"))
        paperless = c1.selectbox("Paperless billing", ["No", "Yes"], index=["No", "Yes"].index(d["PaperlessBilling"]), key=k("pb"))
        senior = c2.selectbox("Senior citizen", ["No", "Yes"], index=["No", "Yes"].index(d["SeniorCitizen"]), key=k("sc"))
        partner = c1.selectbox("Has a partner", ["No", "Yes"], index=["No", "Yes"].index(d["Partner"]), key=k("pa"))
        deps = c2.selectbox("Has dependents", ["No", "Yes"], index=["No", "Yes"].index(d["Dependents"]), key=k("de"))
        with st.expander("More details (optional)"):
            gender = st.selectbox("Gender", opts["gender"], key=k("g"))
            phone = st.selectbox("Phone service", ["Yes", "No"], key=k("ph"))
            multi = st.selectbox("Multiple lines", ["No", "Yes"], key=k("ml"))
            backup = st.selectbox("Online backup", ["No", "Yes"], key=k("ob"))
            device = st.selectbox("Device protection", ["No", "Yes"], key=k("dp"))
            stv = st.selectbox("Streaming TV", ["No", "Yes"], key=k("tv"))
            smov = st.selectbox("Streaming movies", ["No", "Yes"], key=k("mv"))

    if internet == "No":
        sec = tech = backup = device = stv = smov = "No"
    if phone == "No":
        multi = "No"
    row = {"gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": deps, "tenure": tenure,
           "PhoneService": phone, "MultipleLines": multi, "InternetService": internet, "OnlineSecurity": sec,
           "OnlineBackup": backup, "DeviceProtection": device, "TechSupport": tech, "StreamingTV": stv,
           "StreamingMovies": smov, "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": pay,
           "MonthlyCharges": monthly, "TotalCharges": round(tenure * monthly, 2)}
    row_df = add_scaled(pd.DataFrame([row]))
    p = float(bundle["lr"].predict_proba(row_df)[0, 1])
    score = int(round(p * 100))
    tier = bundle["tier_of"](p)
    rate = bundle["tier_stats"][tier]["churn_rate"]
    up, down = explain(bundle, row_df)

    with right:
        st.markdown("#### Result")
        m1, m2 = st.columns(2)
        m1.metric("Churn risk score (0-100)", score)
        m2.metric("Risk tier", tier)
        msg = (f"In the historical data, **{rate:.0%}** of customers in the **{tier}** tier canceled.")
        {"High": st.error, "Medium": st.warning, "Low": st.success}[tier](msg)
        st.caption("The score ranks customers by risk. It is a guide for prioritizing, not a prediction that someone will definitely leave.")
        cu, cd = st.columns(2)
        cu.markdown("**Raising their risk**")
        cu.write("\n".join(f"- {t}" for _, t, _ in up) or "- Nothing stands out")
        cd.markdown("**Lowering their risk**")
        cd.write("\n".join(f"- {t}" for _, t, _ in down) or "- Nothing stands out")
        st.markdown("**Suggested actions**")
        for a in rule_based_actions(up):
            st.markdown(f"- {a}")

        st.markdown("#### AI retention brief")
        key = get_secret("GROQ_API_KEY")
        model = get_secret("GROQ_MODEL", "openai/gpt-oss-120b")
        st.caption("AI advisor connected." if key else "AI advisor not connected (no API key). The rule-based actions above still work.")
        if st.button("Write a retention brief", disabled=not key):
            profile = "\n".join(f"- {k_}: {v}" for k_, v in {
                "Contract": contract, "Months as customer": tenure, "Internet service": internet,
                "Monthly bill": f"${monthly:.0f}", "Payment method": pay, "Tech support": tech,
                "Online security": sec, "Senior citizen": senior}.items())
            user = USER_TEMPLATE.format(profile=profile, tier=tier, score=score, rate=f"{rate:.0%}",
                                        up="\n".join(f"- {t}" for _, t, _ in up) or "- None",
                                        down="\n".join(f"- {t}" for _, t, _ in down) or "- None")
            try:
                with st.spinner("Writing the brief..."):
                    st.info(call_llm(SYSTEM_PROMPT, user, key, model))
            except Exception as e:
                st.warning("The AI advisor could not be reached, so here are the rule-based actions above instead. "
                           f"({type(e).__name__}: {str(e)[:140]})")


def tab_drivers(bundle):
    st.subheader("What drives customers to cancel")
    st.write("Each bar compares a customer to a similar one with everything else held equal. "
             "Red bars raise the odds of canceling; teal bars lower them. For example, 0.10x means one-tenth the odds.")
    st.pyplot(fig_odds(bundle))
    st.caption("Some factors overlap. For example, the monthly bill largely reflects which services a customer chose, "
               "so read the internet, streaming, and pricing bars together rather than one by one.")
    st.markdown("**A second opinion: the random forest.** Different model, similar story about what matters most.")
    st.pyplot(fig_importance(bundle))


def tab_segments(bundle):
    st.subheader("Which groups of customers are at the highest risk")
    seg = segment_table(bundle)
    st.pyplot(fig_segments(seg))
    st.write("Each box shows the share of customers in that group who canceled, and how many customers are in it. "
             "New month-to-month customers are the group to focus on.")
    show = seg.copy()
    show["Cancel_rate"] = (show["Cancel_rate"] * 100).round(1).astype(str) + "%"
    show["Avg_risk_score"] = (show["Avg_risk_score"] * 100).round(0).astype(int)
    st.dataframe(show.rename(columns={"Cancel_rate": "Actual cancel rate", "Avg_risk_score": "Average risk score"}))
    ts = bundle["tier_stats"]
    st.markdown("**Do the risk tiers work?** On customers the model had never seen:")
    st.table(pd.DataFrame({"Share of customers": [f"{ts[t]['share']:.0%}" for t in ts],
                           "Actually canceled": [f"{ts[t]['churn_rate']:.0%}" for t in ts]}, index=list(ts)))


def tab_performance(bundle):
    st.subheader("How well does it work")
    st.write("The models learned from 80% of customers and were graded on the other 20%, which they had never seen.")
    m = pd.DataFrame(bundle["metrics"]).T.round(3)
    st.dataframe(m)
    st.caption("AUC: how well the model ranks cancelers above stayers (0.5 = coin flip, 1.0 = perfect). "
               "Recall: share of real cancelers caught. Precision: of those flagged, share who really canceled.")
    cv = pd.DataFrame({k: {"Average AUC (5 tests)": round(v.mean(), 3), "Spread": round(v.std(), 3)} for k, v in bundle["cv_auc"].items()}).T
    st.markdown("**Stability check:** the same models tested five different ways on the training data.")
    st.dataframe(cv)
    c1, c2 = st.columns(2)
    c1.pyplot(fig_roc(bundle)); c2.pyplot(fig_confusion(bundle))
    st.caption("Confusion matrix is for logistic regression, the model behind the risk score.")


def main():
    st.set_page_config(page_title="Telecom Churn Risk Advisor", layout="wide")
    st.title("Telecom Churn Risk Advisor")
    st.write("Find out which customers are most likely to cancel, why, and what to do about it. "
             "Built on 7,043 telecom customers (IBM Telco Customer Churn sample data).")
    bundle = build_bundle()
    t1, t2, t3, t4 = st.tabs(["Check a customer", "What drives churn", "Which groups are at risk", "How well does it work"])
    with t1: tab_check(bundle)
    with t2: tab_drivers(bundle)
    with t3: tab_segments(bundle)
    with t4: tab_performance(bundle)
    st.caption("Sample data from a single snapshot. Results demonstrate the method, not a real company. QM 38900 individual project, Ellie Goff.")


if __name__ == "__main__":
    main()
