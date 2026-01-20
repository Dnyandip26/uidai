from PIL import Image
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# ================= PAGE CONFIG =================
st.set_page_config(page_title="Aadhaar Fraud Detection", layout="wide")

# ================= NEON UI =================
st.markdown("""
<style>
body { background-color: #0b0b0b; }
.neon-title {
    font-size: 42px;
    font-weight: bold;
    color: #00ffff;
    text-align: center;
    animation: glow 1.5s infinite alternate;
}
@keyframes glow {
    from { text-shadow: 0 0 10px #00ffff; }
    to { text-shadow: 0 0 30px #00ffff; }
}
</style>
<div class="neon-title">🚨 Aadhaar AI-Powered Fraud Detection Dashboard 🚨</div>
<p style="text-align:center;color:#bbbbbb;">
Explainable AI system for monitoring Aadhaar enrollment & demographic update anomalies
</p>
""", unsafe_allow_html=True)

# ================= FILE UPLOAD =================
c1, c2 = st.columns(2)
with c1:
    enroll_file = st.file_uploader("Upload Aadhaar Enrollment Dataset", type="csv")
with c2:
    update_file = st.file_uploader("Upload Aadhaar Demographic Update Dataset", type="csv")

# ================= AI FUNCTIONS =================
def detect_fraud_type(row):
    fraud_types, reasons = [], []

    if row["age_0_5"] > 3:
        fraud_types.append("Child Identity Misuse")
        reasons.append("Unusually high 0–5 age enrollments")

    if row["total_updates"] > 2 * row["total_enrollment"]:
        fraud_types.append("Repeated Demographic Updates")
        reasons.append("Updates significantly exceed enrollments")

    if row["total_enrollment"] > 50:
        fraud_types.append("Bulk Enrollment Pattern")
        reasons.append("Very high enrollment volume")

    if not fraud_types:
        fraud_types.append("General Data Quality Anomaly")
        reasons.append("Deviation from district baseline")

    return ", ".join(fraud_types), "; ".join(reasons)


def ai_explanation(row):
    return f"""
🧠 **AI Explanation**

• District: {row['district']}
• Time: {row['month']}-{row['year']}

• Total Enrollments: {row['total_enrollment']}
• Total Updates: {row['total_updates']}

🔍 Reason:
{row['fraud_reason']}

⚠️ Indicates potential Aadhaar data misuse or quality issue (not criminal allegation).
"""


def ai_recommendation(row):
    actions = []
    if "Child Identity" in row["fraud_type"]:
        actions += [
            "Verify child enrollments with hospital birth records",
            "Limit daily child enrollments per CSC"
        ]
    if "Repeated Demographic" in row["fraud_type"]:
        actions.append("Introduce cooldown period for demographic updates")
    if "Bulk Enrollment" in row["fraud_type"]:
        actions.append("Audit CSC operators")

    return actions or ["Continue monitoring"]

# ================= MAIN =================
if enroll_file and update_file:

    df_enroll = pd.read_csv(enroll_file)
    df_update = pd.read_csv(update_file)

    # ---- STANDARDIZE COLUMNS ----
    df_enroll.columns = df_enroll.columns.str.strip().str.lower()
    df_update.columns = df_update.columns.str.strip().str.lower()

    # ---- DATE PARSING (INDIAN FORMAT SAFE) ----
    df_enroll["date"] = pd.to_datetime(df_enroll["date"], dayfirst=True, errors="coerce")
    df_update["date"] = pd.to_datetime(df_update["date"], dayfirst=True, errors="coerce")

    df_enroll = df_enroll.dropna(subset=["date"])
    df_update = df_update.dropna(subset=["date"])

    # ---- FEATURE ENGINEERING (MATCH MODEL TRAINING) ----
    df_enroll["total_enrollment"] = (
        df_enroll["age_0_5"] +
        df_enroll["age_5_17"] +
        df_enroll["age_18_greater"]
    )

    df_update["total_updates_5_17"] = df_update["demo_age_5_17"]
    df_update["total_updates_17+"] = df_update["demo_age_17_"]

    df_update["total_updates"] = (
        df_update["total_updates_5_17"] +
        df_update["total_updates_17+"]
    )

    # ---- SAFE MERGE ----
    merge_keys = ["date", "district"]
    if "pincode" in df_enroll.columns and "pincode" in df_update.columns:
        merge_keys.append("pincode")

    df = pd.merge(df_enroll, df_update, on=merge_keys, how="inner")

    # ---- YEAR & MONTH ----
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month

    # ---- MODEL FEATURES (EXACT MATCH) ----
    features = [
        "total_enrollment",
        "total_updates",
        "total_updates_17+",
        "total_updates_5_17"
    ]
    X = df[features]

    # ---- RUN MODEL ----
    if "predicted" not in st.session_state:
        if st.button("🚀 Run AI Fraud Detection"):
            model = joblib.load("model.pkl")
            df["prediction"] = model.predict(X)
            df["status"] = df["prediction"].map({1: "Fraud", 0: "Normal"})
            df["fraud_type"], df["fraud_reason"] = zip(
                *df.apply(detect_fraud_type, axis=1)
            )
            st.session_state["df"] = df
            st.session_state["predicted"] = True
            st.success("AI Fraud Detection Completed")
    else:
        df = st.session_state["df"]

    # ================= FILTERS =================
    st.sidebar.header("🔍 Filters")

    year_list = sorted(df["year"].dropna().unique().tolist())
    month_list = sorted(df["month"].dropna().unique().tolist())
    district_list = sorted(df["district"].unique().tolist())

    year_opt = st.sidebar.selectbox("Year", ["All"] + year_list)
    month_opt = st.sidebar.selectbox("Month", ["All"] + month_list)
    district_opt = st.sidebar.selectbox("District", ["All"] + district_list)

    df_f = df.copy()
    if year_opt != "All":
        df_f = df_f[df_f["year"] == year_opt]
    if month_opt != "All":
        df_f = df_f[df_f["month"] == month_opt]
    if district_opt != "All":
        df_f = df_f[df_f["district"] == district_opt]

    # ================= KPIs =================
    k1, k2, k3 = st.columns(3)
    k1.metric("Total Enrollments", int(df_f["total_enrollment"].sum()))

    if "predicted" in st.session_state:
        fraud_count = (df_f["status"] == "Fraud").sum()
        k2.metric("Fraud Records", int(fraud_count))
        k3.metric(
            "Fraud %",
            round((fraud_count / len(df_f)) * 100, 2) if len(df_f) else 0
        )
    else:
        k2.metric("Fraud Records", "Run Model")
        k3.metric("Fraud %", "Run Model")

    # ================= GRAPHS =================
    if "predicted" in st.session_state:

        # District-wise Fraud
        st.subheader("🔥 District-wise Fraud Count")
        dfd = (
            df_f[df_f["status"] == "Fraud"]
            .groupby("district")
            .size()
            .reset_index(name="Fraud_Count")
        )
        fig1 = px.bar(dfd, x="district", y="Fraud_Count", color="Fraud_Count")
        st.plotly_chart(fig1, use_container_width=True)

        # Month-wise Trend
        st.subheader("📊 Month-wise Fraud vs Normal")
        trend = (
            df_f.groupby(["year", "month", "status"])
            .size()
            .reset_index(name="count")
        )
        fig2 = px.bar(
            trend, x="month", y="count", color="status", barmode="group"
        )
        st.plotly_chart(fig2, use_container_width=True)

        # Age-wise Distribution
        st.subheader("🧒 Age-wise Enrollment Distribution")
        age_df = pd.DataFrame({
            "Age Group": ["0-5", "5-17", "18+"],
            "Count": [
                df_f["age_0_5"].sum(),
                df_f["age_5_17"].sum(),
                df_f["age_18_greater"].sum()
            ]
        })
        fig3 = px.pie(age_df, names="Age Group", values="Count", hole=0.45)
        st.plotly_chart(fig3, use_container_width=True)

        # Fraud Table
        st.subheader("🚩 Flagged Fraud Records")
        st.dataframe(df_f[df_f["status"] == "Fraud"], use_container_width=True)

        # AI Panel
        st.subheader("🧠 AI Explainability & Government Advisory")
        fraud_df = df_f[df_f["status"] == "Fraud"]
        if not fraud_df.empty:
            row = fraud_df.iloc[0]
            st.info(ai_explanation(row))
            for act in ai_recommendation(row):
                st.success(act)

    # ================= DOWNLOAD =================
    st.download_button(
        "⬇ Download Filtered Results",
        df_f.to_csv(index=False),
        "aadhaar_ai_fraud_results.csv",
        "text/csv"
    )

else:
    st.info("Upload both datasets to start analysis")
