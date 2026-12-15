from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA

DIR = Path(__file__).parent
st.set_page_config(page_title='Klaster Pet Legend of Mana', layout='wide')


@st.cache_resource
def muat_model():
    return joblib.load(DIR / 'model_cluster_pet.joblib')


@st.cache_data
def muat_data():
    return pd.read_csv(DIR / 'pets_clustered.csv')


b, pet = muat_model(), muat_data()
FITUR, NAMA = b['fitur'], b['nama_klaster']
LABEL = [f.replace('pet_', '').upper() for f in FITUR]
scaler = b['pipeline'].named_steps['scaler']

st.title('Klaster Pet Legend of Mana')
st.caption(f"Model: {b['metode']} (k={b['k']}) · Silhouette {b['metrik']['silhouette']:.3f} · "
           f"Stabilitas {b['metrik']['stabilitas']:.3f}. Struktur klaster lemah, "
           "jadi pet di perbatasan bisa mirip dua kelompok.")

st.sidebar.header('Statistik pet')
contoh = st.sidebar.selectbox('Isi dari pet yang ada', ['(manual)'] + sorted(pet['name']))
awal = pet.loc[pet['name'] == contoh].iloc[0] if contoh != '(manual)' else None
nilai = {f: st.sidebar.slider(l, 2, 10, int(awal[f]) if awal is not None else 5, key=f'{f}-{contoh}')
         for f, l in zip(FITUR, LABEL)}

x = pd.DataFrame([nilai])[FITUR]
c = b['peta_label'][int(b['pipeline'].predict(x)[0])]
st.subheader(f'Klaster {c}: {NAMA[c]}')

kiri, kanan = st.columns(2)
with kiri:
    st.markdown('**Input vs rata-rata klaster**')
    banding = pd.DataFrame({'Input': x.iloc[0].values,
                            'Rata-rata klaster': pet[pet.cluster == c][FITUR].mean().values},
                           index=LABEL)
    st.bar_chart(banding, stack=False)

with kanan:
    st.markdown('**Posisi pada peta PCA**')
    X = scaler.transform(pet[FITUR])
    pca = PCA(n_components=2, random_state=42).fit(X)
    P, q = pca.transform(X), pca.transform(scaler.transform(x))
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for k in sorted(pet.cluster.unique()):
        m = (pet.cluster == k).values
        ax.scatter(P[m, 0], P[m, 1], label=f'Klaster {k}', alpha=.75)
    ax.scatter(q[:, 0], q[:, 1], marker='*', s=300, c='black', label='Input')
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

st.markdown('**5 pet paling mirip**')
jarak = np.linalg.norm(scaler.transform(pet[FITUR]) - scaler.transform(x), axis=1)
mirip = pet.assign(jarak=jarak.round(3)).nsmallest(5, 'jarak')
st.dataframe(mirip[['name', 'subtype', 'cluster', 'jarak'] + FITUR], hide_index=True)

with st.expander('Profil semua klaster'):
    profil = pet.groupby('cluster')[FITUR].mean().round(2)
    profil.columns = LABEL
    profil.insert(0, 'nama', [NAMA[i] for i in profil.index])
    profil['jumlah'] = pet.cluster.value_counts().sort_index()
    st.dataframe(profil)
