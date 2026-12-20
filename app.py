import streamlit as st
import pandas as pd
from sqlalchemy import create_engine

st.set_page_config(page_title="Telco Churn Dashboard", layout="wide")
st.title("📊 Telco Müşteri Kaybı (Churn) Tahmin Paneli")
st.markdown("Docker üzerinde çalışan **PostgreSQL 16** veritabanından canlı verilerle **Random Forest** model sonuçları.")

DB_URL = "postgresql+psycopg2://postgres:furfatmet123@localhost:5433/proje"
engine = create_engine(DB_URL)

@st.cache_data
def load_data():
    query_stats = "SELECT COUNT(*) as total FROM customers;"
    query_preds = """
        SELECT c.customer_id, c.contract, c.tenure, c.monthly_charges, 
               p.actual_churn, p.predicted_churn, p.churn_probability
        FROM customers c
        INNER JOIN churn_predictions p ON c.customer_id = p.customer_id
        ORDER BY p.churn_probability DESC;
    """
    total_customers = pd.read_sql(query_stats, engine).iloc[0]["total"]
    df_preds = pd.read_sql(query_preds, engine)
    return total_customers, df_preds

try:
    total_customers, df_preds = load_data()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Toplam Müşteri", f"{total_customers:,}")
    col2.metric("Test Tahmin Sayısı", f"{len(df_preds):,}")
    col3.metric("Model Doğruluğu (Accuracy)", "%80.70")
    col4.metric("F1-Score", "0.5891")

    st.divider()

    st.subheader("🚨 En Yüksek Terk Riskine Sahip Müşteriler")
    limit = st.slider("Gösterilecek Müşteri Sayısı", min_value=5, max_value=100, value=15, step=5)
    min_prob = st.slider("Minimum Terk Olasılığı", min_value=0.0, max_value=1.0, value=0.5, step=0.05)

    filtered_df = df_preds[df_preds["churn_probability"] >= min_prob].head(limit)
    st.dataframe(filtered_df, use_container_width=True)

    st.subheader("📈 Sözleşme Türüne Göre Ortalama Terk Olasılığı")
    contract_risk = df_preds.groupby("contract")["churn_probability"].mean().sort_values(ascending=False)
    st.bar_chart(contract_risk)

except Exception as e:
    st.error(f"Veritabanına bağlanırken hata oluştu: {e}")
    st.info("Docker container'ının (churn_postgres_db) çalıştığından emin olun.")