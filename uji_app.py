from pathlib import Path
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT","2")
from streamlit.testing.v1 import AppTest
import pandas as pd
import joblib
from fitur_bengkod import INPUT, rapikan
base=Path(__file__).resolve().parent
uji=AppTest.from_file(str(base/"app.py"),default_timeout=60).run()
assert not uji.exception, uji.exception
assert len(uji.tabs)==3 and len(uji.number_input)==3 and len(uji.selectbox)==8
models=joblib.load(base/"model.joblib")
for nama in models:
    uji.selectbox[0].select(nama)
    uji.button[0].click().run()
    assert not uji.exception and len(uji.info)==1
    print(nama,"lulus uji prediksi tunggal")
for tahun in ["<1","4",">20","Tidak diketahui"]:
    uji.selectbox[0].select("Bandingkan ketiganya")
    uji.selectbox[3].select(tahun)
    uji.button[0].click().run()
    assert not uji.exception
    hasil=uji.dataframe[0].value
    assert len(hasil)==3
    print(tahun,hasil.Kelas.tolist())
x=pd.DataFrame([[0.7,60,5,t,None,None,"Ada","S1","Tidak kuliah","1"]
                for t in ["<1","4 tahun",">20",None]],columns=INPUT)
d=rapikan(x)
assert d.lama_pengalaman_thn.iloc[:3].tolist()==[0.5,4,21] and pd.isna(d.lama_pengalaman_thn.iloc[3])
assert d.pengalaman_berupa_rentang.tolist()==[1,0,1,0] and d.perusahaan_tidak_lengkap.eq(1).all()
for nama,m in models.items():
    assert m.predict(x).shape==(4,)
print("Lulus uji rentang pengalaman, data kosong, dan perbandingan model.")
