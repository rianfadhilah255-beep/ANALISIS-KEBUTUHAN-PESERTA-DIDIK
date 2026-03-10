import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==========================================================
# KONFIGURASI HALAMAN
# ==========================================================
st.set_page_config(page_title="Dashboard Analisis Kebutuhan Peserta Didik", layout="wide")

st.title("📊 Dashboard Analisis Kebutuhan Peserta Didik")

# ==========================================================
# LOAD DATA
# ==========================================================
df = pd.read_excel("ANGKET ANALISIS KEBUTUHAN PESERTA DIIDIK.xlsx")

# ambil hanya data numerik
indikator = df.select_dtypes(include=np.number)

# ==========================================================
# KPI UTAMA
# ==========================================================
jumlah_responden = len(df)
jumlah_pertanyaan = indikator.shape[1]
rata_kebutuhan = indikator.mean().mean()

col1, col2, col3 = st.columns(3)

col1.metric("👥 Jumlah Responden", jumlah_responden)
col2.metric("📝 Jumlah Pertanyaan", jumlah_pertanyaan)
col3.metric("📈 Rata-rata Skor", f"{rata_kebutuhan:.2f}")

st.divider()

# ==========================================================
# DISTRIBUSI JAWABAN
# ==========================================================
st.header("1️⃣ Distribusi Jawaban Responden")

total_skor = indikator.sum(axis=1)

fig1, ax1 = plt.subplots()

ax1.hist(total_skor, bins=10)
ax1.set_xlabel("Total Skor")
ax1.set_ylabel("Jumlah Responden")

st.pyplot(fig1)

st.divider()

# ==========================================================
# ANALISIS PER INDIKATOR
# ==========================================================
st.header("2️⃣ Rata-rata Setiap Indikator")

mean_indikator = indikator.mean()

fig2, ax2 = plt.subplots(figsize=(10,4))

ax2.bar(mean_indikator.index, mean_indikator.values)

ax2.set_xticklabels(mean_indikator.index, rotation=90)
ax2.set_ylabel("Rata-rata Skor")

st.pyplot(fig2)

st.divider()

# ==========================================================
# ANALISIS GAP
# ==========================================================
st.header("3️⃣ Analisis GAP")

target = 5
gap = target - mean_indikator

prioritas = gap.idxmax()

fig_gap, ax_gap = plt.subplots(figsize=(10,4))

ax_gap.bar(gap.index, gap.values)

ax_gap.set_ylabel("Nilai GAP")
ax_gap.set_xticklabels(gap.index, rotation=90)

st.pyplot(fig_gap)

st.info(f"📌 Indikator prioritas pengembangan: **{prioritas}**")

st.divider()

# ==========================================================
# KORELASI
# ==========================================================
st.header("4️⃣ Korelasi Antar Indikator")

corr = indikator.corr()

fig_corr, ax_corr = plt.subplots(figsize=(8,6))

im = ax_corr.imshow(corr, vmin=-1, vmax=1)
plt.colorbar(im, ax=ax_corr)

ax_corr.set_xticks(range(len(corr.columns)))
ax_corr.set_yticks(range(len(corr.columns)))

ax_corr.set_xticklabels(corr.columns, rotation=90)
ax_corr.set_yticklabels(corr.columns)

st.pyplot(fig_corr)

st.divider()

# ==========================================================
# REGRESI BERGANDA
# ==========================================================
st.header("5️⃣ Analisis Regresi Linear Berganda")

X = sm.add_constant(indikator.iloc[:,0:-1])
y = indikator.iloc[:,-1]

model = sm.OLS(y, X).fit()

coef = model.params[1:]
r2 = model.rsquared

fig_reg, ax_reg = plt.subplots(figsize=(10,4))

ax_reg.bar(coef.index, coef.values)
ax_reg.axhline(0, linestyle="--")

ax_reg.set_xticklabels(coef.index, rotation=90)

st.pyplot(fig_reg)

st.info(f"📈 Nilai R²: **{r2:.2f}**")
st.success(f"🔑 Faktor paling berpengaruh: **{coef.abs().idxmax()}**")

st.divider()

# ==========================================================
# SEGMENTASI RESPONDEN
# ==========================================================
st.header("6️⃣ Segmentasi Kebutuhan Peserta Didik")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(indikator)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

cluster = kmeans.fit_predict(X_scaled)

df_cluster = df.copy()

df_cluster["Cluster"] = cluster

cluster_mean = df_cluster.groupby("Cluster")[indikator.columns].mean()

cluster_mean["Rata-rata"] = cluster_mean.mean(axis=1)

cluster_mean = cluster_mean.sort_values("Rata-rata", ascending=False)

fig_cluster, ax_cluster = plt.subplots()

cluster_mean["Rata-rata"].plot(kind="bar", ax=ax_cluster)

ax_cluster.set_ylabel("Rata-rata Skor")

st.pyplot(fig_cluster)

st.dataframe(cluster_mean)

st.success("✅ Dashboard Analisis Kebutuhan Peserta Didik Berhasil Dibuat")