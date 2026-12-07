import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import RobustScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from theme import apply_theme

st.set_page_config(page_title="Segmentasi Nasabah", page_icon="📊", layout="wide")
apply_theme()

DEFAULT_CSV = Path(__file__).parent / "data" / "Credit_Card_Customer_Data.csv"
FEATURES = ["Avg_Credit_Limit", "Total_Credit_Cards", "Total_visits_bank",
            "Total_visits_online", "Total_calls_made"]
FEATURE_DESC = {
    "Avg_Credit_Limit": "Rata-rata limit kredit nasabah",
    "Total_Credit_Cards": "Jumlah kartu kredit yang dimiliki",
    "Total_visits_bank": "Jumlah kunjungan ke kantor bank",
    "Total_visits_online": "Jumlah kunjungan melalui kanal online",
    "Total_calls_made": "Jumlah panggilan ke layanan bank",
}

# =====================================================================
# SIDEBAR: Pengaturan (tetap seperti semula, dipakai oleh semua halaman)
# =====================================================================
with st.sidebar:
    st.header("Pengaturan")
    uploaded = st.file_uploader("Unggah dataset CSV", type=["csv"])
    st.caption("Tanpa unggahan, aplikasi memakai dataset bawaan (Credit Card Customer Data).")
    st.subheader("K-Means & Agglomerative")
    k = st.slider("Jumlah cluster", 2, 8, 2)
    st.subheader("DBSCAN")
    eps = st.slider("eps", 0.1, 5.0, 0.8, 0.1)
    min_samples = st.slider("min_samples", 2, 20, 5)
    run = st.button("Jalankan perbandingan", type="primary")

# =====================================================================
# Pembacaan data (sekali per rerun, dipakai semua halaman)
# =====================================================================
df = None
load_error = None
if uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
    except Exception as e:
        load_error = f"CSV gagal dibaca: {e}"
elif DEFAULT_CSV.exists():
    try:
        df = pd.read_csv(DEFAULT_CSV)
    except Exception as e:
        load_error = f"Dataset bawaan gagal dibaca: {e}"

# Bila file dataset diganti, buang nasabah baru & hasil lama
_sig = (uploaded.name, uploaded.size) if uploaded is not None else ("default",)
if st.session_state.get("data_sig") != _sig:
    st.session_state["data_sig"] = _sig
    for _k in ("added", "res", "last_added", "run_error", "retrain"):
        st.session_state.pop(_k, None)

# Nasabah baru yang ditambahkan lewat aplikasi digabung otomatis ke dataset
n_added = 0
if df is not None:
    _added = st.session_state.get("added")
    if _added is not None and len(_added):
        n_added = len(_added)
        df = pd.concat([df, _added], ignore_index=True)


# =====================================================================
# Helper
# =====================================================================
def require_data():
    """Hentikan halaman bila dataset belum diunggah / gagal dibaca."""
    if load_error:
        st.error(load_error)
        st.stop()
    if df is None:
        st.info("Unggah CSV pada sidebar untuk memulai.")
        st.stop()


def numeric_columns():
    return df.select_dtypes(include=np.number).columns.tolist()


def current_features():
    """Fitur terpilih (disimpan di session_state agar tidak hilang antar halaman)."""
    cols = numeric_columns()
    default = [x for x in FEATURES if x in cols]
    if not default:
        default = [x for x in cols if x.lower() not in ("id", "customer_id")][:5]
    saved = [x for x in st.session_state.get("features_sel", default) if x in cols]
    return saved or default


def prepare(features):
    X0 = df[features].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(X0).all(axis=1) & X0.notna().all(axis=1)
    X0, src = X0.loc[valid], df.loc[valid].copy()
    if st.session_state.get("drop_dup", False):
        keep = ~X0.duplicated()
        X0, src = X0.loc[keep], src.loc[keep]
    return X0, src


def compute_models():
    """Jalankan ketiga algoritma dan simpan hasilnya di session_state."""
    features = current_features()
    if len(features) < 2:
        st.session_state["run_error"] = "Pilih minimal dua fitur pada halaman Preprocessing."
        return
    X0, source = prepare(features)
    if len(X0) < 4:
        st.session_state["run_error"] = "Minimal empat baris data valid diperlukan."
        return
    if k >= len(X0):
        st.session_state["run_error"] = "Jumlah cluster harus lebih kecil daripada jumlah baris valid."
        return
    scaler = RobustScaler()
    X = scaler.fit_transform(X0)
    models = {
        "K-Means": KMeans(n_clusters=k, random_state=42, n_init=20),
        "Agglomerative": AgglomerativeClustering(n_clusters=k, linkage="ward"),
        "DBSCAN": DBSCAN(eps=eps, min_samples=min_samples),
    }
    labels = {name: model.fit_predict(X) for name, model in models.items()}
    st.session_state["run_error"] = None
    st.session_state["res"] = dict(features=features, X0=X0, source=source, X=X,
                                   scaler=scaler, models=models, labels=labels,
                                   k=k, eps=eps, min_samples=min_samples)


def evaluate(res):
    rows = []
    X = res["X"]
    for name, y in res["labels"].items():
        noise = int(np.sum(y == -1)) if name == "DBSCAN" else 0
        y_eval = y[y != -1] if name == "DBSCAN" else y
        X_eval = X[y != -1] if name == "DBSCAN" else X
        n_clusters = len(set(y_eval))
        score = np.nan
        if len(y_eval) > 2 and 2 <= n_clusters < len(y_eval):
            score = silhouette_score(X_eval, y_eval)
        rows.append({
            "Metode": name,
            "Jumlah cluster": n_clusters,
            "Silhouette Score": score,
            "Data noise": noise,
            "Noise (%)": round(noise / len(y) * 100, 2),
        })
    return pd.DataFrame(rows)


def require_results():
    require_data()
    if st.session_state.get("run_error"):
        st.error(st.session_state["run_error"])
        st.stop()
    if "res" not in st.session_state:
        st.info("Atur parameter pada sidebar, lalu klik Jalankan perbandingan.")
        st.stop()
    return st.session_state["res"]


def predict_labels(res, name, Xs):
    """Tentukan cluster untuk data baru (sudah di-scale) sesuai metode terpilih."""
    model = res["models"][name]
    lab = res["labels"][name]
    if name == "K-Means":
        return model.predict(Xs)
    if name == "Agglomerative":
        ids = sorted(set(lab))
        cents = np.vstack([res["X"][lab == c].mean(axis=0) for c in ids])
        d = ((Xs[:, None, :] - cents[None, :, :]) ** 2).sum(-1)
        return np.array(ids)[d.argmin(axis=1)]
    comp = model.components_
    if len(comp) == 0:
        return np.full(len(Xs), -1)
    d = np.sqrt(((Xs[:, None, :] - comp[None, :, :]) ** 2).sum(-1))
    core_labels = lab[model.core_sample_indices_]
    return np.where(d.min(axis=1) <= res["eps"], core_labels[d.argmin(axis=1)], -1)


def cluster_name(v):
    return "Noise" if v == -1 else f"Cluster {v}"


# Tombol "Jalankan perbandingan" bekerja dari halaman mana pun
_retrain = st.session_state.pop("retrain", False)
if run or _retrain:
    if df is None:
        st.session_state["run_error"] = "Unggah dataset CSV terlebih dahulu."
    else:
        compute_models()
        if not st.session_state.get("run_error"):
            if _retrain and not run:
                st.toast("Nasabah baru diproses, model dilatih ulang otomatis.", icon="🔄")
            else:
                st.toast("Perbandingan selesai. Buka menu Modelling & Evaluasi.", icon="✅")


# =====================================================================
# HALAMAN: Pengantar
# =====================================================================
def page_beranda():
    st.markdown("""
<div class="hero">
  <h1>Perbandingan Metode Clustering Nasabah Kartu Kredit</h1>
  <p>Menguji tiga algoritma clustering pada dataset nasabah kartu kredit.</p>
  <div class="chips"><span class="chip">K-Means</span><span class="chip">Agglomerative</span><span class="chip">DBSCAN</span></div>
</div>
<div class="steps">
  <div class="step"><b>1. Data</b><span>Dataset bawaan sudah dimuat, atau unggah CSV sendiri di sidebar.</span></div>
  <div class="step"><b>2. Eksplorasi</b><span>Tinjau <i>Tentang Dataset</i> dan <i>Eksplorasi Data (EDA)</i>.</span></div>
  <div class="step"><b>3. Preprocessing</b><span>Pilih fitur dan lihat proses scaling, lalu PCA untuk proyeksi.</span></div>
  <div class="step"><b>4. Modelling</b><span>Atur parameter, klik <i>Jalankan perbandingan</i>.</span></div>
  <div class="step"><b>5. Penerapan</b><span>Prediksi pelanggan baru (satu atau massal) dan baca kesimpulan.</span></div>
</div>
""", unsafe_allow_html=True)
    if df is None:
        st.info("Unggah CSV untuk memulai.")
        st.write("Fitur dataset yang direkomendasikan:")
        st.dataframe(pd.DataFrame({"Fitur": FEATURES}), use_container_width=True)
    elif load_error:
        st.error(load_error)
    else:
        st.success(f"Dataset terbaca: {len(df)} baris, {len(df.columns)} kolom.")


def page_dataset():
    require_data()
    st.header("1. Data Understanding")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah baris", len(df))
    c2.metric("Jumlah kolom", len(df.columns))
    c3.metric("Nilai kosong", int(df.isna().sum().sum()))
    c4.metric("Data duplikat", int(df.duplicated().sum()))
    if n_added:
        st.caption(f"Termasuk {n_added} nasabah baru yang ditambahkan lewat aplikasi.")
    with st.expander("Preview dan informasi dataset", expanded=True):
        st.dataframe(df.head(10), use_container_width=True)
        st.dataframe(pd.DataFrame({
            "Kolom": df.columns,
            "Tipe data": df.dtypes.astype(str).values,
            "Nilai kosong": df.isna().sum().values,
        }), use_container_width=True)

    st.subheader("Data Duplikat")
    _feat = current_features()
    d1, d2 = st.columns(2)
    d1.metric("Duplikat (seluruh kolom)", int(df.duplicated().sum()))
    d2.metric("Duplikat (fitur terpilih)", int(df.duplicated(subset=_feat).sum()))
    with st.expander("Lihat baris duplikat (seluruh kolom)"):
        dup_rows = df[df.duplicated(keep=False)]
        if dup_rows.empty:
            st.write("Tidak ada baris duplikat.")
        else:
            st.dataframe(dup_rows.sort_values(list(df.columns)), use_container_width=True)
    st.caption("Penghapusan duplikat dapat diatur pada menu Preprocessing.")

    st.subheader("Deskripsi fitur yang direkomendasikan")
    st.dataframe(pd.DataFrame({
        "Fitur": FEATURES,
        "Keterangan": [FEATURE_DESC[f] for f in FEATURES],
        "Ada di dataset": [f in df.columns for f in FEATURES],
    }), use_container_width=True)


def page_eda():
    require_data()
    cols = numeric_columns()
    if not cols:
        st.error("Tidak ditemukan kolom numerik.")
        st.stop()
    st.header("Eksplorasi Data (EDA)")
    features = current_features()

    st.subheader("Statistik deskriptif")
    st.dataframe(df[features].describe().T.round(2), use_container_width=True)

    st.subheader("Distribusi fitur")
    cols_per_row = 3
    for i in range(0, len(features), cols_per_row):
        row = st.columns(cols_per_row)
        for col_ui, f in zip(row, features[i:i + cols_per_row]):
            with col_ui:
                fig, ax = plt.subplots(figsize=(4, 3))
                ax.hist(pd.to_numeric(df[f], errors="coerce").dropna(), bins=20, alpha=0.8)
                ax.set_title(f)
                ax.grid(alpha=0.2)
                st.pyplot(fig)
                plt.close(fig)

    st.subheader("Boxplot (deteksi outlier)")
    fig, axes = plt.subplots(1, len(features), figsize=(3 * len(features), 3.5))
    axes = np.atleast_1d(axes)
    for ax, f in zip(axes, features):
        ax.boxplot(pd.to_numeric(df[f], errors="coerce").dropna())
        ax.set_title(f, fontsize=9)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Korelasi antar fitur")
    corr = df[features].apply(pd.to_numeric, errors="coerce").corr()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(features)))
    ax.set_yticks(range(len(features)))
    ax.set_xticklabels(features, rotation=45, ha="right")
    ax.set_yticklabels(features)
    for i in range(len(features)):
        for j in range(len(features)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# =====================================================================
# HALAMAN: Pengolahan & Model
# =====================================================================
def page_preprocessing():
    require_data()
    st.header("2. Pemilihan Fitur")
    numeric_cols = numeric_columns()
    if not numeric_cols:
        st.error("Tidak ditemukan kolom numerik.")
        st.stop()
    features = st.multiselect("Pilih fitur numerik (hindari kolom ID)", numeric_cols,
                              default=current_features())
    st.session_state["features_sel"] = features
    if len(features) < 2:
        st.warning("Pilih minimal dua fitur.")
        st.stop()

    X_all = df[features].apply(pd.to_numeric, errors="coerce")
    X_all = X_all.loc[np.isfinite(X_all).all(axis=1)]
    st.subheader("Data Duplikat")
    d1, d2 = st.columns(2)
    d1.metric("Duplikat (fitur terpilih)", int(X_all.duplicated().sum()))
    d2.metric("Duplikat (seluruh kolom)", int(df.duplicated().sum()))
    drop_dup = st.checkbox("Hapus data duplikat sebelum clustering",
                           value=st.session_state.get("drop_dup", False),
                           help="Duplikat dinilai dari nilai fitur terpilih. Klik Jalankan perbandingan lagi setelah mengubah pilihan ini.")
    st.session_state["drop_dup"] = drop_dup

    X0, _ = prepare(features)
    st.write(f"Data valid: {len(X0)} dari {len(df)} baris. Baris dikeluarkan: {len(df)-len(X0)} (termasuk duplikat bila dihapus).")
    if len(X0) < 4:
        st.error("Minimal empat baris data valid diperlukan.")
        st.stop()

    st.subheader("Scaling dengan RobustScaler")
    st.caption("Scaling yang sama dipakai oleh semua algoritma. RobustScaler dipilih karena tahan terhadap outlier.")
    Xs = pd.DataFrame(RobustScaler().fit_transform(X0), columns=features)
    c1, c2 = st.columns(2)
    with c1:
        st.write("Sebelum scaling")
        st.dataframe(X0.describe().T.round(3), use_container_width=True)
    with c2:
        st.write("Sesudah scaling")
        st.dataframe(Xs.describe().T.round(3), use_container_width=True)


def page_pca():
    require_data()
    features = current_features()
    if len(features) < 2:
        st.warning("Pilih minimal dua fitur pada halaman Preprocessing.")
        st.stop()
    X0, _ = prepare(features)
    if len(X0) < 4:
        st.error("Minimal empat baris data valid diperlukan.")
        st.stop()

    st.header("5. Visualisasi PCA")
    st.caption("PCA hanya untuk visualisasi, bukan input clustering.")
    X = RobustScaler().fit_transform(X0)
    pca = PCA(n_components=min(len(features), X.shape[1]))
    pca.fit(X)
    ev = pca.explained_variance_ratio_

    st.subheader("Varians yang dijelaskan")
    st.dataframe(pd.DataFrame({
        "Komponen": [f"PCA {i+1}" for i in range(len(ev))],
        "Explained variance (%)": (ev * 100).round(2),
        "Kumulatif (%)": (np.cumsum(ev) * 100).round(2),
    }), use_container_width=True)

    coords = PCA(n_components=2).fit_transform(X)
    pca_df = pd.DataFrame(coords, columns=["PCA 1", "PCA 2"])

    res = st.session_state.get("res")
    usable = res is not None and len(res["X"]) == len(X) and res["features"] == features
    if not usable:
        st.subheader("Proyeksi 2D")
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(pca_df["PCA 1"], pca_df["PCA 2"], alpha=0.6)
        ax.set_xlabel("PCA 1")
        ax.set_ylabel("PCA 2")
        ax.grid(alpha=0.2)
        st.pyplot(fig)
        plt.close(fig)
        st.info("Klik Jalankan perbandingan untuk melihat proyeksi PCA berwarna per cluster.")
        return

    tabs = st.tabs(list(res["labels"].keys()))
    for tab, (name, y) in zip(tabs, res["labels"].items()):
        with tab:
            fig, ax = plt.subplots(figsize=(8, 5))
            plot = pca_df.copy()
            plot["Cluster"] = [cluster_name(v) for v in y]
            for cluster, group in plot.groupby("Cluster"):
                ax.scatter(group["PCA 1"], group["PCA 2"], label=cluster, alpha=0.7)
            ax.set_title(f"PCA - {name}")
            ax.set_xlabel("PCA 1")
            ax.set_ylabel("PCA 2")
            ax.legend()
            ax.grid(alpha=0.2)
            st.pyplot(fig)
            plt.close(fig)


def page_modelling():
    res = require_results()
    labels, features, source = res["labels"], res["features"], res["source"]
    st.caption(f"Parameter: k = {res['k']}, eps = {res['eps']}, min_samples = {res['min_samples']}")

    st.header("3. Hasil Pemodelan dan Evaluasi")
    result = evaluate(res)
    st.dataframe(result, use_container_width=True)
    st.caption("Silhouette DBSCAN dihitung hanya pada anggota cluster; label noise (-1) dikeluarkan. Skor kosong berarti tidak valid dihitung.")

    valid_scores = result.dropna(subset=["Silhouette Score"])
    if not valid_scores.empty:
        best = valid_scores.loc[valid_scores["Silhouette Score"].idxmax()]
        st.success(f"Skor tertinggi pada percobaan ini: {best['Metode']} ({best['Silhouette Score']:.4f}). Periksa juga noise dan interpretasi cluster.")
    else:
        st.warning("Tidak ada skor Silhouette yang valid. Ubah parameter atau periksa dataset.")

    st.subheader("Perbandingan Silhouette Score")
    if not valid_scores.empty:
        st.bar_chart(valid_scores.set_index("Metode")[["Silhouette Score"]])

    st.header("4. Distribusi Cluster")
    dist = []
    for name, y in labels.items():
        for lab, count in pd.Series(y).value_counts().sort_index().items():
            dist.append({"Metode": name, "Cluster": cluster_name(lab),
                         "Jumlah nasabah": int(count)})
    dist_df = pd.DataFrame(dist)
    st.dataframe(dist_df.pivot(index="Cluster", columns="Metode", values="Jumlah nasabah").fillna(0).astype(int),
                 use_container_width=True)

    st.header("6. Profil Cluster")
    chosen = st.selectbox("Pilih metode", list(labels.keys()))
    profile = source[features].copy()
    profile["Cluster"] = labels[chosen]
    if chosen == "DBSCAN":
        profile = profile[profile["Cluster"] != -1]
    if profile.empty:
        st.warning("Tidak ada anggota cluster selain noise.")
    else:
        st.dataframe(profile.groupby("Cluster")[features].median().round(2), use_container_width=True)

    st.header("7. Unduh Hasil")
    output = source.reset_index(drop=True).copy()
    for name, y in labels.items():
        output["Label_" + name.replace(" ", "_")] = y
    st.download_button("Unduh hasil clustering CSV", output.to_csv(index=False).encode("utf-8"),
                       "hasil_perbandingan_clustering.csv", "text/csv")

    with st.expander("Catatan metodologi"):
        st.write("Semua metode memakai fitur dan RobustScaler yang sama. K-Means dan Agglomerative memakai jumlah cluster yang sama. DBSCAN memakai eps dan min_samples serta dapat menghasilkan noise (-1). PCA hanya untuk visualisasi, bukan input clustering.")
    st.caption("Hasil dihitung dari CSV yang diunggah; aplikasi ini tidak memakai file model K-Means .pkl lama.")


# =====================================================================
# HALAMAN: Penerapan
# =====================================================================
def page_single():
    res = require_results()
    features = res["features"]
    st.header("Prediksi Satu Pelanggan")
    st.caption("Masukkan data satu nasabah, lalu tentukan cluster-nya berdasarkan hasil perbandingan terakhir.")
    method = st.selectbox("Metode", list(res["labels"].keys()), key="single_method")

    vals = {}
    cols = st.columns(3)
    for i, f in enumerate(features):
        med = float(res["X0"][f].median())
        vals[f] = cols[i % 3].number_input(f, value=med, help=FEATURE_DESC.get(f, ""), key=f"single_{f}")

    auto = st.checkbox("Tambahkan ke dataset dan latih ulang model otomatis", value=True, key="single_auto")

    def show_prediction(method, vals):
        row = pd.DataFrame([vals])[features]
        pred = predict_labels(res, method, res["scaler"].transform(row))[0]
        st.success(f"Nasabah ini masuk ke: **{cluster_name(pred)}** ({method})")
        if pred != -1:
            prof = res["source"][features].copy()
            prof["Cluster"] = res["labels"][method]
            med = prof[prof["Cluster"] == pred][features].median().round(2)
            st.write("Median fitur pada cluster tersebut:")
            st.dataframe(med.to_frame("Median").T, use_container_width=True)
        else:
            st.info("Label noise berarti nasabah tidak dekat dengan cluster padat manapun pada DBSCAN.")

    if st.button("Prediksi cluster", type="primary"):
        if auto:
            row = pd.DataFrame([vals])[features]
            old = st.session_state.get("added")
            st.session_state["added"] = row if old is None else pd.concat([old, row], ignore_index=True)
            st.session_state["last_added"] = dict(method=method, vals=vals)
            st.session_state["retrain"] = True
            st.rerun()
        else:
            st.session_state.pop("last_added", None)
            show_prediction(method, vals)

    la = st.session_state.get("last_added")
    if la:
        st.caption("Nasabah baru sudah ditambahkan ke dataset dan model dilatih ulang otomatis.")
        show_prediction(la["method"], la["vals"])

    added = st.session_state.get("added")
    if added is not None and len(added):
        st.subheader("Nasabah baru yang sudah ditambahkan")
        st.dataframe(added, use_container_width=True)
        if st.button("Hapus semua nasabah baru"):
            st.session_state.pop("added", None)
            st.session_state.pop("last_added", None)
            st.session_state["retrain"] = True
            st.rerun()


def page_bulk():
    res = require_results()
    features = res["features"]
    st.header("Prediksi Massal (CSV)")
    st.caption("Unggah CSV nasabah baru. File harus memuat kolom: " + ", ".join(features))
    method = st.selectbox("Metode", list(res["labels"].keys()), key="bulk_method")
    up = st.file_uploader("Unggah CSV nasabah baru", type=["csv"], key="bulk_upload")
    if up is None:
        st.stop()
    try:
        new = pd.read_csv(up)
    except Exception as e:
        st.error(f"CSV gagal dibaca: {e}")
        st.stop()
    missing = [f for f in features if f not in new.columns]
    if missing:
        st.error("Kolom tidak ditemukan: " + ", ".join(missing))
        st.stop()

    Xn = new[features].apply(pd.to_numeric, errors="coerce")
    ok = np.isfinite(Xn).all(axis=1)
    st.write(f"Baris valid: {int(ok.sum())} dari {len(new)}.")
    if ok.sum() == 0:
        st.stop()
    out = new.copy()
    out["Cluster_" + method.replace(" ", "_")] = pd.NA
    preds = predict_labels(res, method, res["scaler"].transform(Xn.loc[ok]))
    out.loc[ok, "Cluster_" + method.replace(" ", "_")] = preds
    st.dataframe(out.head(50), use_container_width=True)
    st.write("Distribusi hasil prediksi:")
    st.dataframe(pd.Series(preds).map(cluster_name).value_counts().rename("Jumlah nasabah").to_frame(),
                 use_container_width=True)
    st.download_button("Unduh hasil prediksi CSV", out.to_csv(index=False).encode("utf-8"),
                       "hasil_prediksi_massal.csv", "text/csv")
    if st.button("Tambahkan baris valid ke dataset dan latih ulang model"):
        rows = Xn.loc[ok][features]
        old = st.session_state.get("added")
        st.session_state["added"] = rows.reset_index(drop=True) if old is None else pd.concat([old, rows], ignore_index=True)
        st.session_state["retrain"] = True
        st.rerun()


def page_conclusion():
    res = require_results()
    st.header("Kesimpulan & Saran")
    result = evaluate(res)
    valid_scores = result.dropna(subset=["Silhouette Score"])
    st.subheader("Kesimpulan")
    if not valid_scores.empty:
        best = valid_scores.loc[valid_scores["Silhouette Score"].idxmax()]
        st.write(f"Pada percobaan terakhir (k = {res['k']}, eps = {res['eps']}, min_samples = {res['min_samples']}), "
                 f"**{best['Metode']}** memperoleh Silhouette Score tertinggi ({best['Silhouette Score']:.4f}).")
    else:
        st.write("Belum ada skor Silhouette yang valid pada percobaan terakhir.")
    db = result[result["Metode"] == "DBSCAN"].iloc[0]
    st.write(f"DBSCAN menghasilkan {int(db['Jumlah cluster'])} cluster dengan {int(db['Data noise'])} data noise ({db['Noise (%)']}%).")
    st.dataframe(result, use_container_width=True)

    st.subheader("Saran")
    st.markdown(
        "- Coba beberapa nilai jumlah cluster dan bandingkan Silhouette Score, bukan hanya satu percobaan.\n"
        "- Sesuaikan eps dan min_samples DBSCAN agar noise tidak terlalu besar.\n"
        "- Periksa profil cluster agar hasil mudah diinterpretasikan untuk strategi pemasaran atau layanan.\n"
        "- Skor tertinggi belum tentu cluster terbaik secara bisnis; gabungkan dengan pengetahuan domain."
    )


# =====================================================================
# NAVIGASI SIDEBAR (dikelompokkan seperti referensi)
# =====================================================================
pages = {
    "Pengantar": [
        st.Page(page_beranda, title="Beranda", icon=":material/home:", default=True, url_path="beranda"),
        st.Page(page_dataset, title="Tentang Dataset", icon=":material/database:", url_path="dataset"),
        st.Page(page_eda, title="Eksplorasi Data (EDA)", icon=":material/bar_chart:", url_path="eda"),
    ],
    "Pengolahan & Model": [
        st.Page(page_preprocessing, title="Preprocessing", icon=":material/tune:", url_path="preprocessing"),
        st.Page(page_pca, title="Reduksi Dimensi (PCA)", icon=":material/bubble_chart:", url_path="pca"),
        st.Page(page_modelling, title="Modelling & Evaluasi", icon=":material/model_training:", url_path="modelling"),
    ],
    "Penerapan": [
        st.Page(page_single, title="Prediksi Satu Pelanggan", icon=":material/person_search:", url_path="prediksi-satu"),
        st.Page(page_bulk, title="Prediksi Massal (CSV)", icon=":material/upload_file:", url_path="prediksi-massal"),
        st.Page(page_conclusion, title="Kesimpulan & Saran", icon=":material/task_alt:", url_path="kesimpulan"),
    ],
}
pg = st.navigation(pages)

with st.sidebar:
    st.divider()
    st.caption("Tugas Machine Learning - Kelompok 2  \nInformatika, Universitas Pamulang")

pg.run()
