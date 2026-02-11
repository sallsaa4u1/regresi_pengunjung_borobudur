import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Prediksi Pengunjung Borobudur")

model = joblib.load("model.joblib")

st.title("Prediksi Pengunjung Borobudur")
st.markdown("Aplikasi machine learning *regression* untuk memprediksi Pengunjung Borobudur")

hari = st.selectbox("Hari Type", ["weekend", "weekday"], index=0)
musim = st.selectbox("Musim", ["hujan", "kemarau"], index=1)
suhu = st.slider("Suhu Rata-Rata", 22, 34, 29)
event = st.selectbox("Ada Event Budaya", ["ya", "tidak"], index=0)
tiket = st.slider("Harga Tiket (ribu)", 86.8, 99.0, 87.0)
jumlah = st.slider("Jumlah Pengunjung", 24577, 87944, 65766)

if st.button("Prediksi", type="primary"):
    
    data_baru = pd.DataFrame([[hari, musim, suhu, event, tiket, jumlah]],columns=["hari_type","musim","suhu_rata_rata","ada_event_budaya","harga_tiket_ribu","jumlah_pengunjung"])
    prediksi = model.predict(data_baru)[0]
    st.success(f"Model memprediksi pengunjung Borobudur: **{prediksi:.0f}** orang")
    st.balloons()

st.divider()
st.caption("Dibuat oleh Aulia Sallsa")
