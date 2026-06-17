import streamlit as st
import pandas as pd
import numpy as np
import pickle
import requests

# ── Konfigurasi halaman ──────────────────────────────────────────
st.set_page_config(
    page_title="PC Upgrade Recommender",
    layout="wide"
)

# ── Load model bundle ────────────────────────────────────────────
@st.cache_resource
def load_bundle():
    with open('pc_recommender.pkl', 'rb') as f:
        return pickle.load(f)

bundle            = load_bundle()
gpu_model         = bundle['gpu_model']
cpu_model_gaming  = bundle['cpu_model_gaming']
cpu_model_render  = bundle['cpu_model_render']
df_gpu            = bundle['df_gpu']
df_cpu            = bundle['df_cpu']

# ── Currency API ─────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def get_usd_to_idr():
    try:
        response = requests.get(
            "https://api.exchangerate-api.com/v4/latest/USD",
            timeout=5
        )
        return response.json()['rates']['IDR']
    except Exception:
        return 15800.0

def format_idr(usd_price, kurs):
    return f"Rp {usd_price * kurs:,.0f}"

# ── Fungsi Rekomendasi GPU ───────────────────────────────────────
def recommend_gpu(budget_usd, use_case, current_gpu=None, top_n=5):
    if use_case == 'gaming_berat':
        target_vector = np.array([[0.85,
                                   budget_usd / df_gpu['price'].max(),
                                   0.5]])
    else:
        target_vector = np.array([[0.65,
                                   budget_usd / df_gpu['price'].max(),
                                   0.35]])

    distances, indices = gpu_model.kneighbors(target_vector)
    kandidat = df_gpu.iloc[indices[0]].copy()
    kandidat['similarity_score'] = 1 - distances[0]
    kandidat = kandidat[kandidat['price'] <= budget_usd]

    if current_gpu:
        current_data = df_gpu[df_gpu['gpuName'].str.contains(
            current_gpu, case=False, na=False
        )]
        if len(current_data) > 0:
            current_score = current_data['G3Dmark'].values[0]
            kandidat = kandidat[kandidat['G3Dmark'] > current_score]

    return kandidat.sort_values('perf_per_dollar', ascending=False)[
        ['gpuName', 'G3Dmark', 'price', 'TDP', 'perf_per_dollar']
    ].head(top_n)

# ── Fungsi Rekomendasi CPU ───────────────────────────────────────
def recommend_cpu(budget_usd, use_case, current_cpu=None, top_n=5):
    if use_case == 'render_dev':
        model     = cpu_model_render
        score_col = 'score_render'
        target_vector = np.array([[0.75,
                                   budget_usd / df_cpu['price'].max(),
                                   0.4]])
    else:
        model     = cpu_model_gaming
        score_col = 'score_gaming'
        target_vector = np.array([[0.80,
                                   budget_usd / df_cpu['price'].max(),
                                   0.5]])

    distances, indices = model.kneighbors(target_vector)
    kandidat = df_cpu.iloc[indices[0]].copy()
    kandidat['similarity_score'] = 1 - distances[0]
    kandidat = kandidat[kandidat['price'] <= budget_usd]

    if current_cpu:
        current_data = df_cpu[df_cpu['cpuName'].str.contains(
            current_cpu, case=False, na=False
        )]
        if len(current_data) > 0:
            current_score = current_data[score_col].values[0]
            kandidat = kandidat[kandidat[score_col] > current_score]

    return kandidat.sort_values('perf_per_dollar', ascending=False)[
        ['cpuName', 'cpuMark', 'threadMark', 'price', 'TDP', 'socket', 'perf_per_dollar']
    ].head(top_n)

# ── Rule: Rekomendasi RAM ────────────────────────────────────────
def recommend_ram(ram_gb_sekarang, ram_ddr_sekarang, use_case):
    hasil = []

    if use_case == 'gaming_berat':
        target_gb  = 16
        target_ddr = 'DDR4'
        alasan_gb  = "16GB adalah standar minimum untuk gaming modern seperti AC Shadows"
        alasan_ddr = "DDR4 adalah standar untuk gaming — DDR3 sudah bottleneck di bandwidth"
    else:
        target_gb  = 32
        target_ddr = 'DDR4'
        alasan_gb  = "32GB direkomendasikan untuk Unity dengan Shader Graph dan Animation Rigging aktif"
        alasan_ddr = "DDR4 cukup untuk rendering — DDR5 belum memberikan peningkatan signifikan untuk CPU render"

    if ram_gb_sekarang < target_gb:
        hasil.append({
            'aspek'  : 'Kapasitas',
            'status' : 'upgrade',
            'saran'  : f"Upgrade ke minimal {target_gb}GB",
            'alasan' : alasan_gb
        })
    else:
        hasil.append({
            'aspek'  : 'Kapasitas',
            'status' : 'cukup',
            'saran'  : f"RAM {ram_gb_sekarang}GB sudah cukup",
            'alasan' : alasan_gb
        })

    ddr_rank = {'DDR3': 1, 'DDR4': 2, 'DDR5': 3}
    if ddr_rank[ram_ddr_sekarang] < ddr_rank[target_ddr]:
        hasil.append({
            'aspek'  : 'Generasi',
            'status' : 'upgrade',
            'saran'  : f"Upgrade ke {target_ddr}",
            'alasan' : alasan_ddr
        })
    else:
        hasil.append({
            'aspek'  : 'Generasi',
            'status' : 'cukup',
            'saran'  : f"{ram_ddr_sekarang} sudah cukup untuk kebutuhan ini",
            'alasan' : alasan_ddr
        })

    return hasil

# ── Rule: Cek Kompatibilitas ─────────────────────────────────────
def check_compatibility(cpu_name, gpu_name, psu_watt):
    hasil = {
        'psu_ok'          : False,
        'bottleneck_ok'   : False,
        'psu_pesan'       : '',
        'bottleneck_pesan': '',
        'total_tdp'       : 0
    }

    data_cpu = df_cpu[df_cpu['cpuName'].str.contains(cpu_name, case=False, na=False)]
    data_gpu = df_gpu[df_gpu['gpuName'].str.contains(gpu_name, case=False, na=False)]

    if len(data_cpu) == 0 or len(data_gpu) == 0:
        hasil['psu_pesan'] = "Komponen tidak ditemukan di database."
        return hasil

    tdp_cpu   = data_cpu['TDP'].values[0]
    tdp_gpu   = data_gpu['TDP'].values[0]
    total_tdp = tdp_cpu + tdp_gpu + 100
    hasil['total_tdp'] = total_tdp

    if psu_watt >= total_tdp:
        hasil['psu_ok']    = True
        hasil['psu_pesan'] = (
            f"PSU {psu_watt}W cukup. "
            f"Estimasi kebutuhan: {total_tdp}W "
            f"(CPU {tdp_cpu}W + GPU {tdp_gpu}W + 100W overhead)"
        )
    else:
        hasil['psu_ok']    = False
        hasil['psu_pesan'] = (
            f"PSU {psu_watt}W tidak cukup. "
            f"Kebutuhan minimal: {total_tdp}W. "
            f"Upgrade PSU ke minimal {total_tdp + 50}W."
        )

    cpu_score_norm = data_cpu['score_gaming'].values[0] / df_cpu['score_gaming'].max()
    gpu_score_norm = data_gpu['G3Dmark'].values[0] / df_gpu['G3Dmark'].max()
    selisih        = abs(cpu_score_norm - gpu_score_norm)

    if selisih <= 0.25:
        hasil['bottleneck_ok']    = True
        hasil['bottleneck_pesan'] = (
            f"Tidak ada bottleneck signifikan. "
            f"Keseimbangan CPU-GPU: {(1 - selisih) * 100:.1f}%"
        )
    elif gpu_score_norm > cpu_score_norm:
        hasil['bottleneck_ok']    = False
        hasil['bottleneck_pesan'] = (
            f"Potensi CPU bottleneck. GPU lebih kencang dari yang "
            f"bisa diimbangi CPU. Pertimbangkan upgrade CPU juga."
        )
    else:
        hasil['bottleneck_ok']    = True
        hasil['bottleneck_pesan'] = (
            f"CPU lebih kencang dari GPU — tidak ada bottleneck dari sisi CPU."
        )

    return hasil

# ════════════════════════════════════════════════════════════════
# UI
# ════════════════════════════════════════════════════════════════
kurs = get_usd_to_idr()

st.title("Sistem Rekomendasi Upgrade Komponen PC")
st.caption(f"Kurs saat ini: 1 USD = Rp {kurs:,.0f}  |  Sumber: ExchangeRate-API")
st.divider()

# ── Input Spesifikasi Sekarang ───────────────────────────────────
st.subheader("Spesifikasi PC Kamu Sekarang")

col1, col2, col3 = st.columns(3)

with col1:
    current_cpu = st.text_input("CPU", placeholder="contoh: Ryzen 5 3600")
    current_gpu = st.text_input("GPU", placeholder="contoh: GTX 1060")

with col2:
    ram_gb  = st.number_input("RAM (GB)", min_value=2, max_value=256,
                               value=8, step=2)
    ram_ddr = st.selectbox("Generasi RAM", ["DDR3", "DDR4", "DDR5"])

with col3:
    psu_watt = st.number_input("PSU (Watt)", min_value=300, max_value=1600,
                                value=650, step=50)

st.divider()

# ── Input Kebutuhan ──────────────────────────────────────────────
st.subheader("Kebutuhan & Budget")

col4, col5 = st.columns(2)

with col4:
    use_case = st.selectbox(
        "Tujuan penggunaan",
        ["gaming_berat", "render_dev"],
        format_func=lambda x: {
            "gaming_berat": "Gaming Berat",
            "render_dev"  : "Rendering & Modeling"
        }[x]
    )

with col5:
    budget_idr = st.number_input(
        "Budget Total (Rupiah)",
        min_value=1_000_000,
        max_value=100_000_000,
        value=8_000_000,
        step=500_000,
        format="%d"
    )

st.divider()

# ── Tombol ───────────────────────────────────────────────────────
cari = st.button("Cari Rekomendasi Upgrade", use_container_width=True, type="primary")

# ── Output ───────────────────────────────────────────────────────
if cari:
    budget_usd = budget_idr / kurs

    st.divider()
    st.subheader("Hasil Rekomendasi")
    st.caption(
        f"Budget: Rp {budget_idr:,.0f} ≈ ${budget_usd:.2f} USD  |  "
        f"Tujuan: {'Gaming Berat' if use_case == 'gaming_berat' else 'Game Development'}"
    )

    # ── GPU ──────────────────────────────────────────────────────
    st.markdown("### GPU")
    hasil_gpu = recommend_gpu(budget_usd, use_case, current_gpu or None)

    if hasil_gpu.empty:
        st.warning("Tidak ada GPU yang cocok dalam budget ini. Coba naikkan budget.")
    else:
        for i, (_, row) in enumerate(hasil_gpu.iterrows()):
            with st.container(border=True):
                c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
                with c1:
                    label = "Pilihan Terbaik" if i == 0 else f"Alternatif {i}"
                    st.markdown(f"**{row['gpuName']}** `{label}`")
                    st.caption(f"G3D Score: {row['G3Dmark']:,}  |  TDP: {row['TDP']}W")
                with c2:
                    st.metric("Harga USD", f"${row['price']:.0f}")
                with c3:
                    st.metric("Harga IDR", format_idr(row['price'], kurs))
                with c4:
                    st.metric("Value Score", f"{row['perf_per_dollar']:.1f}")

    # ── CPU ──────────────────────────────────────────────────────
    st.markdown("### CPU")
    hasil_cpu = recommend_cpu(budget_usd, use_case, current_cpu or None)

    if hasil_cpu.empty:
        st.warning("Tidak ada CPU yang cocok dalam budget ini. Coba naikkan budget.")
    else:
        for i, (_, row) in enumerate(hasil_cpu.iterrows()):
            with st.container(border=True):
                c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
                with c1:
                    label = "Pilihan Terbaik" if i == 0 else f"Alternatif {i}"
                    st.markdown(f"**{row['cpuName']}** `{label}`")
                    st.caption(
                        f"Multi-thread: {row['cpuMark']:,}  |  "
                        f"Single-thread: {row['threadMark']:,}  |  "
                        f"Socket: {row['socket']}  |  TDP: {row['TDP']}W"
                    )
                with c2:
                    st.metric("Harga USD", f"${row['price']:.0f}")
                with c3:
                    st.metric("Harga IDR", format_idr(row['price'], kurs))
                with c4:
                    st.metric("Value Score", f"{row['perf_per_dollar']:.1f}")

    # ── RAM ──────────────────────────────────────────────────────
    st.markdown("### RAM")
    saran_ram = recommend_ram(ram_gb, ram_ddr, use_case)

    for item in saran_ram:
        with st.container(border=True):
            c1, c2 = st.columns([1, 3])
            with c1:
                if item['status'] == 'upgrade':
                    st.error(item['aspek'])
                else:
                    st.success(item['aspek'])
            with c2:
                st.markdown(f"**{item['saran']}**")
                st.caption(item['alasan'])

    # ── Kompatibilitas ───────────────────────────────────────────
    st.markdown("### Kompatibilitas & Bottleneck")

    if current_cpu and not hasil_gpu.empty:
        best_gpu = hasil_gpu.iloc[0]['gpuName']
        best_cpu = hasil_cpu.iloc[0]['cpuName'] if not hasil_cpu.empty else current_cpu
        cek      = check_compatibility(best_cpu, best_gpu, psu_watt)

        col_psu, col_bn = st.columns(2)
        with col_psu:
            if cek['psu_ok']:
                st.success(f"**PSU**: {cek['psu_pesan']}")
            else:
                st.error(f"**PSU**: {cek['psu_pesan']}")
        with col_bn:
            if cek['bottleneck_ok']:
                st.success(f"**Bottleneck**: {cek['bottleneck_pesan']}")
            else:
                st.warning(f"**Bottleneck**: {cek['bottleneck_pesan']}")
    else:
        st.info("Isi kolom CPU dan GPU saat ini untuk mendapatkan analisis kompatibilitas.")