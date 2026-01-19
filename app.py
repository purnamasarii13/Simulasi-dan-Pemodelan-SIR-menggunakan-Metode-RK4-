import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="SIR (RK4) Simulator", layout="wide")

@st.cache_data
def load_data(csv_path: str):
    df_raw = pd.read_csv(csv_path)
    date_cols = df_raw.columns[4:]
    df_country = df_raw.groupby("Country/Region")[date_cols].sum()
    dates = pd.to_datetime(date_cols, format="%m/%d/%y")
    return df_country, dates

def sir_deriv(t, state, beta, gamma, N):
    S, I, R = state
    dS = -beta * S * I / N
    dI = beta * S * I / N - gamma * I
    dR = gamma * I
    return np.array([dS, dI, dR], dtype=float)

def rk4_step(f, t, y, h, *args):
    k1 = f(t, y, *args)
    k2 = f(t + h/2, y + (h/2)*k1, *args)
    k3 = f(t + h/2, y + (h/2)*k2, *args)
    k4 = f(t + h,   y + h*k3, *args)
    return y + (h/6)*(k1 + 2*k2 + 2*k3 + k4)

def solve_sir_rk4(beta, gamma, N, I0, R0, T, h=1.0):
    S0 = N - I0 - R0
    y0 = np.array([S0, I0, R0], dtype=float)
    steps = int(T / h)
    ts = np.arange(0, steps + 1) * h
    ys = np.zeros((steps + 1, 3), dtype=float)
    ys[0] = y0
    for i in range(steps):
        ys[i + 1] = rk4_step(sir_deriv, ts[i], ys[i], h, beta, gamma, N)
        ys[i + 1] = np.maximum(ys[i + 1], 0)  # jaga non-negatif
    return ts, ys

def fit_sir_grid(y_target, T, N, I0, R0, beta_grid, gamma_grid):
    best_rmse = np.inf
    best_beta, best_gamma = None, None
    for beta in beta_grid:
        for gamma in gamma_grid:
            _, ys = solve_sir_rk4(beta, gamma, N, I0, R0, T=T, h=1.0)
            C = ys[:, 1] + ys[:, 2]
            rmse = np.sqrt(np.mean((C - y_target) ** 2))
            if rmse < best_rmse:
                best_rmse = float(rmse)
                best_beta = float(beta)
                best_gamma = float(gamma)
    return best_beta, best_gamma, best_rmse

st.title("Simulasi dan Pemodelan SIR menggunakan Metode RK4 (COVID-19 Confirmed Global)")
st.caption("Validasi pada C(t)=I+R karena dataset hanya menyediakan confirmed (kumulatif).")

csv_path = st.sidebar.text_input("Path CSV", value="time_series_covid19_confirmed_global.csv")
df_country, dates = load_data(csv_path)

countries = sorted(df_country.index.tolist())
default_idx = countries.index("Indonesia") if "Indonesia" in countries else 0
country = st.sidebar.selectbox("Pilih Negara", options=countries, index=default_idx)

y = df_country.loc[country].values.astype(float)
y = np.maximum.accumulate(y)
daily = np.diff(y, prepend=y[0])

st.sidebar.markdown("---")
thresh = st.sidebar.number_input("Threshold mulai analisis (confirmed >=)", min_value=0, value=50, step=10)
start_idx = int(np.argmax(y >= thresh)) if np.any(y >= thresh) else 0
y_win = y[start_idx:]
daily_win = daily[start_idx:]
dates_win = dates[start_idx:]
T = len(y_win) - 1

# PATCH 1: guard jika window data terlalu sedikit
if len(y_win) < 2:
    st.warning(
        "Data setelah threshold terlalu sedikit untuk simulasi. "
        "Coba turunkan nilai threshold atau pilih negara lain."
    )
    st.stop()

st.sidebar.markdown("### Parameter Model")
beta = st.sidebar.slider("beta (infection rate)", min_value=0.01, max_value=1.50, value=0.25, step=0.01)
gamma = st.sidebar.slider("gamma (recovery rate)", min_value=0.01, max_value=1.00, value=0.08, step=0.01)

st.sidebar.markdown("### Skala Populasi Efektif")
N_mult = st.sidebar.slider("N multiplier (N = max_confirmed * multiplier)", min_value=1.0, max_value=200.0, value=20.0, step=1.0)
N = float(np.max(y_win) * N_mult) if len(y_win) else 1.0

# PATCH 2: pastikan N tidak nol agar tidak pembagian nol
N = max(N, 1.0)

st.sidebar.markdown("### Inisialisasi")
use_daily_i0 = st.sidebar.checkbox("Gunakan I0 dari kasus harian awal (disarankan)", value=True)
I0_default = float(max(1.0, daily_win[0])) if len(daily_win) else 1.0
I0 = st.sidebar.number_input(
    "I0 (awal)",
    min_value=1.0,
    value=I0_default if use_daily_i0 else float(max(1.0, y_win[0] if len(y_win) else 1.0)),
    step=1.0,
)
R0 = st.sidebar.number_input("R0 (awal)", min_value=0.0, value=0.0, step=1.0)

st.sidebar.markdown("### Prediksi")
forecast_days = st.sidebar.slider("Horizon prediksi (hari)", min_value=0, max_value=60, value=14, step=1)
T_pred = T + int(forecast_days)

# Simulasi (data + prediksi)
_, ys = solve_sir_rk4(beta, gamma, N, I0, R0, T=T_pred, h=1.0)
C_sim = ys[:, 1] + ys[:, 2]
dates_sim = pd.date_range(start=dates_win[0], periods=len(C_sim), freq="D")

# RMSE dihitung pada bagian data saja
C_on_data = C_sim[: len(y_win)]
rmse = float(np.sqrt(np.mean((C_on_data - y_win) ** 2))) if len(y_win) else 0.0

col1, col2 = st.columns([2, 1])

with col1:
    fig = plt.figure()
    plt.plot(dates_win, y_win, label="Data confirmed (kumulatif)")
    plt.plot(dates_sim, C_sim, label=f"Simulasi SIR (RK4) + prediksi {forecast_days} hari")
    if len(dates_win):
        plt.axvline(dates_win[-1], linestyle="--")
    plt.title(f"{country} | RMSE (data)={rmse:.2f}")
    plt.xlabel("Tanggal")
    plt.ylabel("Kasus kumulatif")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    st.pyplot(fig)

with col2:
    st.metric("RMSE (pada data)", f"{rmse:.2f}")
    st.metric("Kasus terakhir (data)", f"{int(y[-1])}")
    st.metric("Kasus terakhir (sim)", f"{int(C_on_data[-1]) if len(C_on_data) else 0}")
    if forecast_days > 0:
        st.metric(f"Prediksi +{forecast_days} hari", f"{int(C_sim[-1])}")

st.markdown("## Kompartemen SIR (skala N efektif)")
fig2 = plt.figure()
plt.plot(dates_sim, ys[:, 0], label="S")
plt.plot(dates_sim, ys[:, 1], label="I")
plt.plot(dates_sim, ys[:, 2], label="R")
plt.title(f"Kompartemen SIR — {country}")
plt.xlabel("Tanggal")
plt.ylabel("Jumlah (skala N efektif)")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
st.pyplot(fig2)

st.markdown("## Auto-fit sederhana (grid search)")
st.write("Klik tombol untuk mencari beta & gamma terbaik (grid search sederhana).")

if st.button("Jalankan Auto-fit"):
    beta_grid = np.linspace(0.05, 1.2, 50)
    gamma_grid = np.linspace(0.02, 0.6, 40)
    with st.spinner("Mencari parameter terbaik..."):
        b_best, g_best, rmse_best = fit_sir_grid(y_win, T, N, I0, R0, beta_grid, gamma_grid)

    st.success(f"Selesai! beta={b_best:.3f}, gamma={g_best:.3f}, RMSE={rmse_best:.2f}")

    _, ys_b = solve_sir_rk4(b_best, g_best, N, I0, R0, T=T_pred, h=1.0)
    C_b = ys_b[:, 1] + ys_b[:, 2]
    dates_b = pd.date_range(start=dates_win[0], periods=len(C_b), freq="D")

    fig3 = plt.figure()
    plt.plot(dates_win, y_win, label="Data confirmed (kumulatif)")
    plt.plot(dates_b, C_b, label=f"Best-fit + prediksi {forecast_days} hari")
    if len(dates_win):
        plt.axvline(dates_win[-1], linestyle="--")
    plt.title(f"Auto-fit — {country} | RMSE={rmse_best:.2f}")
    plt.xlabel("Tanggal")
    plt.ylabel("Kasus kumulatif")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    st.pyplot(fig3)

st.markdown("---")
st.caption("Saran laporan: jelaskan asumsi N efektif dan validasi pada C(t)=I+R karena data hanya confirmed kumulatif.")
