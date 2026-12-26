import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

INPUT = ["indeks_pembangunan_kota","skor_kepuasan_kerja","persentase_kenaikan_gaji",
         "lama_pengalaman_thn","ukuran_perusahaan","tipe_perusahaan","pengalaman_relevan",
         "pendidikan","status_kuliah","jeda_pindah_kerja_thn"]

def rapikan(x):
    d = x[INPUT].copy()
    for c in INPUT[3:]:
        s = d[c].astype("string").str.strip().str.casefold().str.replace(r"\s+", " ", regex=True)
        s = s.mask(s.isin(["","?","-","tidak diisi","tidak diketahui"]))
        d[c] = s.astype(object).where(s.notna(), np.nan)
    d["ukuran_perusahaan"] = d.ukuran_perusahaan.replace({"oct-49":"ukuran belum terverifikasi"})
    s = d.lama_pengalaman_thn.astype("string").str.replace(r"\s*tahun$", "", regex=True)
    d["pengalaman_berupa_rentang"] = s.isin(["<1",">20"]).astype(float)
    d["lama_pengalaman_thn"] = pd.to_numeric(s.replace({"<1":"0.5",">20":"21"}), errors="coerce").astype(float)
    d["perusahaan_tidak_lengkap"] = d[["tipe_perusahaan","ukuran_perusahaan"]].isna().any(axis=1).astype(float)
    for c in INPUT[:4]:
        d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)
    d["indeks_pembangunan_kota"] = d.indeks_pembangunan_kota.where(d.indeks_pembangunan_kota.between(0,1))
    d["lama_pengalaman_thn"] = d.lama_pengalaman_thn.where(d.lama_pengalaman_thn >= 0)
    return d

class OlahProfil(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        d = rapikan(X)[INPUT[:3]]
        self.lo_ = d.quantile(0.005)
        self.hi_ = d.quantile(0.995)
        return self
    def transform(self, X):
        d = rapikan(X)
        for c in self.lo_.index:
            d[c] = d[c].clip(self.lo_[c],self.hi_[c])
        return d
