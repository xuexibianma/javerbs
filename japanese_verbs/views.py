import pandas as pd
import pykakasi
import pickle
import requests
from django.shortcuts import render
import os

# **Menentukan Path Model secara Dinamis**
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, 'japanese_verbs', 'model')

DATASET_CSV_PATH = os.path.join(MODEL_DIR, "japanese_verbs_extract.csv")

# **Memuat Model SVM**
with open(os.path.join(MODEL_DIR, "svm_model.pkl"), "rb") as file:
    svm_model = pickle.load(file)

# **Memuat Model RF**
with open(os.path.join(MODEL_DIR, "rf_model.pkl"), "rb") as file2:
    rf_model = pickle.load(file2)

# **Memuat Fitur**
with open(os.path.join(MODEL_DIR, "feature_columns.pkl"), "rb") as f:
    feature_columns = pickle.load(f)
# Konverter Romaji
kakasi = pykakasi.Kakasi()



# Fungsi Pengecekan Apakah Ada dalam Dataset
def cek_verbs_di_dataset(japanese_verb):
    dataset_csv = pd.read_csv(DATASET_CSV_PATH)
    
    # Pastikan Kolom 'Verbs' Ada dalam CSV
    if 'Verbs' in dataset_csv.columns:
        kanji_input = japanese_verb.strip()
        cleaned_verbs = dataset_csv['Verbs'].apply(lambda x: str(x).strip()).values
        
        # Cek Keberadaan dalam Kolom 'Verbs'
        return kanji_input in cleaned_verbs
    else:
        return False

def translate_japanese(word):
    url = f"https://jisho.org/api/v1/search/words?keyword={word}"
    response = requests.get(url).json()
    if response["data"]:
        meaning = response["data"][0]["senses"][0]["english_definitions"]
        return ", ".join(meaning)
    return "Tidak ditemukan"

# **Fungsi Ekstraksi Fitur**
def check_ru(romaji):
    return 1 if romaji.endswith("ru") else 0

def one_char_before_ru(romaji):
    return romaji[-3] if romaji.endswith("ru") and len(romaji) > 2 else "x"

def two_chars_before_ru(romaji):
    return romaji[-4:-2] if romaji.endswith("ru") and len(romaji) > 3 else "xx"

# **View untuk Halaman Prediksi**
def classify_verb(request):
    hasil_svm = None
    hasil_rf = None
    prob_svm = None
    prob_rf = None
    decision_margin_svm = None
    feature_importance_rf = None
    japanese_verb = ""
    romaji = ""
    ada_di_dataset=False
    meaning = ""
    true_class = ""

    if request.method == 'POST':
        japanese_verb = request.POST.get('japanese_verb', '')
        true_class = request.POST.get('true_class', '')

        if japanese_verb:
            meaning = translate_japanese(japanese_verb)
            result = kakasi.convert(japanese_verb)
            romaji = "".join([item['hepburn'] for item in result])
            ada_di_dataset=cek_verbs_di_dataset(japanese_verb)
            # Buat DataFrame untuk Uji Coba
            test_data = pd.DataFrame({
                "Verbs": [japanese_verb],
                "Romaji": [romaji],
                "ContainRU": [check_ru(romaji)],
                "OcbRU": [one_char_before_ru(romaji)],
                "TcbRU": [two_chars_before_ru(romaji)]
            })

            # **One-Hot Encoding**
            test_encoded = pd.get_dummies(test_data, columns=["OcbRU", "TcbRU"])
            test_encoded = test_encoded.reindex(columns=feature_columns, fill_value=0)

            # **Prediksi Model**
            hasil_svm = svm_model.predict(test_encoded)[0]
            hasil_rf = rf_model.predict(test_encoded)[0]


            # **Dapatkan Probabilitas Prediksi**
            prob_svm = max(svm_model.predict_proba(test_encoded)[0]) * 100  # Dalam persen
            prob_rf = max(rf_model.predict_proba(test_encoded)[0]) * 100  # Dalam persen

            # **Dapatkan Margin Keputusan SVM**
            decision_margin_svm = svm_model.decision_function(test_encoded)[0]

            # **Dapatkan Feature Importance dari RF**
            feature_importance_rf = rf_model.feature_importances_

    return render(request, 'classify_verb.html', {
        'japanese_verb': japanese_verb,
        'romaji': romaji,
        'meaning': meaning,
        'true_class': true_class,
        'hasil_svm': hasil_svm,
        'hasil_rf': hasil_rf,
        'prob_svm': prob_svm,
        'prob_rf': prob_rf,
        'ada_di_dataset':ada_di_dataset,
        'decision_margin_svm': decision_margin_svm,
        'feature_importance_rf': feature_importance_rf
    })

# **View untuk Upload dan Prediksi dari Excel**
def upload_excel(request):
    results = []

    if request.method == 'POST' and request.FILES.get('excel_file'):
        excel_file = request.FILES['excel_file']

        # **Baca file Excel**
        df = pd.read_excel(excel_file)

        # **Pastikan kolom yang dibutuhkan ada**
        if 'Verbs' not in df.columns or 'Group' not in df.columns:
            return render(request, 'upload_excel.html', {'error': 'Kolom "Verbs" atau "Group" tidak ditemukan dalam file.'})

        for index, row in df.iterrows():
            verb = row['Verbs']
            true_class = row['Group']  # Ambil class seharusnya

            meaning = translate_japanese(verb)
            result = kakasi.convert(verb)
            romaji = "".join([item['hepburn'] for item in result])
            ada_di_dataset=cek_verbs_di_dataset(verb)

            # Buat DataFrame untuk Prediksi
            test_data = pd.DataFrame({
                "Verbs": [verb],
                "Romaji": [romaji],
                "ContainRU": [check_ru(romaji)],
                "OcbRU": [one_char_before_ru(romaji)],
                "TcbRU": [two_chars_before_ru(romaji)]
            })

            # **One-Hot Encoding**
            test_encoded = pd.get_dummies(test_data, columns=["OcbRU", "TcbRU"])
            test_encoded = test_encoded.reindex(columns=feature_columns, fill_value=0)

            # **Prediksi Model**
            hasil_svm = svm_model.predict(test_encoded)[0]
            hasil_rf = rf_model.predict(test_encoded)[0]

            # **Dapatkan Probabilitas Prediksi**
            prob_svm = max(svm_model.predict_proba(test_encoded)[0]) * 100
            prob_rf = max(rf_model.predict_proba(test_encoded)[0]) * 100

            results.append({
                'verb': verb,
                'romaji': romaji,
                'meaning': meaning,
                'true_class': true_class,  # Tambahkan class seharusnya
                'hasil_svm': hasil_svm,
                'prob_svm': f"{prob_svm:.2f}%",
                'hasil_rf': hasil_rf,
                'ada_di_dataset':ada_di_dataset,
                'prob_rf': f"{prob_rf:.2f}%"
            })

    return render(request, 'upload_excel.html', {'results': results})
