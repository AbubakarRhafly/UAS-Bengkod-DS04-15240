from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import streamlit as st
from threadpoolctl import threadpool_limits
from fitur_bengkod import INPUT

st.set_page_config(page_title="Pindah Kerja | Bengkel Koding",page_icon="📊",layout="wide")
ROOT=Path(__file__).resolve().parent
data=json.loads((ROOT/"ringkasan.json").read_text(encoding="utf-8"))
@st.cache_resource
def muat():
    return joblib.load(ROOT/"model.joblib")

st.markdown("""<style>
.block-container{max-width:1100px;padding-top:2.7rem}
div[data-testid="stMetric"]{padding:14px 18px;border:1px solid #91aaa44d;border-radius:14px}
div[data-testid="stForm"]{border-radius:16px;padding:1.4rem}
</style>""",unsafe_allow_html=True)
st.caption("BENGKEL KODING    /    DATA SCIENCE                                        •    DS04")
st.title("Apakah peserta ingin pindah kerja?")
st.write("Gunakan profil peserta pelatihan untuk memperkirakan minat mencari pekerjaan baru.")
tab,eda,metrik=st.tabs(["Prediksi","Ringkasan EDA","Evaluasi model"])
utama=data["utama"]
with tab:
    nama=st.selectbox("Model",data["model"]+["Bandingkan ketiganya"],
                      format_func=lambda x: x+"  ·  utama" if x==utama else x)
    st.caption("Model utama dipilih dari rata-rata F1 validasi pada tiga pipeline hasil tuning.")
    with st.form("profil"):
        st.subheader("Kondisi pekerjaan")
        a,b=st.columns(2)
        with a:
            kota=st.number_input("Indeks pembangunan kota",0.,1.,0.76,0.001,format="%.3f",
                                 help="Indeks antara 0 dan 1, bukan kode kota.")
            puas=st.number_input("Skor kepuasan kerja",30.,90.,68.,0.5)
            naik=st.number_input("Kenaikan gaji (%)",0.,20.,8.,0.5)
            uk=st.selectbox("Jumlah karyawan",["Tidak diketahui","<10","50-99","100-500","500-999","1000-4999","5000-9999","10000+"],
                            help="Untuk 10–49 pilih Tidak diketahui hingga kategori Oct-49 dikonfirmasi.")
            tipe=st.selectbox("Tipe perusahaan",["Tidak diketahui","Swasta (PT)","Startup berpendanaan","Sektor publik","Startup tahap awal","LSM","Lainnya"])
        with b:
            tahun=st.selectbox("Lama pengalaman (tahun)",["<1"]+list(map(str,range(1,21)))+[">20","Tidak diketahui"],index=5)
            rel=st.selectbox("Pengalaman relevan",["Ada","Tidak ada"])
            jeda=st.selectbox("Jeda pindah kerja (tahun)",["Belum pernah","1","2","3","4",">4","Tidak diketahui"])
            pendidikan=st.selectbox("Pendidikan",["SD","SMA","S1","S2","S3","Tidak diketahui"],index=2)
            kuliah=st.selectbox("Status kuliah",["Tidak kuliah","Kuliah paruh waktu","Kuliah penuh waktu","Tidak diketahui"])
        st.caption("Skor dan kenaikan gaji mengikuti rentang yang teramati. Dua indikator tambahan dihitung dari kelengkapan perusahaan dan rentang pengalaman.")
        hitung=st.form_submit_button("Lihat prediksi",type="primary")
    if hitung:
        x=pd.DataFrame([[kota,puas,naik,tahun,uk,tipe,rel,pendidikan,kuliah,jeda]],columns=INPUT)
        daftar=data["model"] if nama=="Bandingkan ketiganya" else [nama]
        hasil=[]
        with threadpool_limits(limits=2):
            for key in daftar:
                m=muat()[key]
                label=int(m.predict(x)[0])
                hasil.append({"Model":key,"Prediksi":"Ingin pindah" if label else "Tidak ingin pindah","Kelas":label})
        st.subheader("Hasil prediksi")
        if len(hasil)==1:
            st.info(hasil[0]["Prediksi"]+"  ·  "+hasil[0]["Model"])
        else:
            st.dataframe(pd.DataFrame(hasil),hide_index=True,width="stretch")
        st.caption("Kelas 1 berarti ingin pindah kerja. Prediksi ini tidak memastikan peserta akan resign atau menerima tawaran.")
with eda:
    a,b,c=st.columns(3)
    a.metric("Baris awal",f"{data['baris']:,}".replace(",","."))
    b.metric("Profil unik",f"{data['unik']:,}".replace(",","."))
    c.metric("Ingin pindah",f"{data['positif']:.2f}%".replace(".",","))
    a,b=st.columns(2)
    with a:
        st.subheader("Kelas target")
        st.bar_chart(pd.DataFrame({"Profil":data["kelas"]}),color="#187769",height=260)
    with b:
        st.subheader("Nilai kosong terbanyak")
        kosong=pd.Series(data["missing"]).rename("Persen").rename(index=lambda s:s.replace("_"," "))
        st.bar_chart(kosong.to_frame(),horizontal=True,color="#456C9A",height=260)
    st.caption("Kedua grafik memakai profil unik sebelum imputasi. Hanya lima kolom dengan persentase kosong tertinggi yang ditampilkan.")
with metrik:
    st.subheader("Sembilan eksperimen")
    nilai=pd.read_csv(ROOT/"hasil_9_model.csv")
    st.dataframe(nilai[["model","skenario","accuracy","precision","recall","f1"]].round(4),hide_index=True,width="stretch")
    st.write("Direct memuat status resign dan akses lamaran yang waktu pengukurannya belum jelas. Formulir memakai sepuluh masukan yang tersedia untuk prediksi dan dua indikator turunan.")
    st.subheader("Pengaruh fitur pada "+utama)
    st.bar_chart(pd.Series(data["pengaruh"],name="Penurunan F1").rename(index=lambda s:s.replace("_"," ")).to_frame(),
                 horizontal=True,color="#187769",height=340)
    st.caption("Rata-rata penurunan F1 saat satu masukan diacak lima kali pada data uji. Hubungan ini tidak membuktikan sebab akibat.")
