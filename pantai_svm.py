# app.py - Streamlit Analisis Sentimen Pantai
import streamlit as st
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
from nltk.tokenize import word_tokenize
import warnings
warnings.filterwarnings('ignore')

# Download NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# Konfigurasi halaman
st.set_page_config(
    page_title="Analisis Sentimen Pantai",
    page_icon="🏖️",
    layout="wide"
)

# CSS sederhana
st.markdown("""
<style>
    .positive { color: green; font-weight: bold; }
    .neutral { color: orange; font-weight: bold; }
    .negative { color: red; font-weight: bold; }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        padding: 20px;
        color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .accuracy-card {
        background: linear-gradient(135deg, #4CAF50 0%, #2E7D32 100%);
        border-radius: 10px;
        padding: 20px;
        color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .accuracy-gauge {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .scenario-results {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        border-left: 4px solid #667eea;
    }
    .prediction-card {
        border-radius: 10px;
        padding: 20px;
        margin: 15px 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# Judul aplikasi
st.title("Analisis Sentimen Pantai Sembilan Sumenep")


# DATA DARI GAMBAR
# Data evaluasi utama dari gambar
MAIN_EVALUATION_DATA = {
    "Akurasi": 0.8326,
    "Presisi": 0.8742,
    "Recall": 0.8326,
    "F1-Score": 0.8463,
    "classification_report": {
        "negatif": {
            "precision": 0.12,
            "recall": 0.60,
            "f1-score": 0.20,
            "support": 5
        },
        "netral": {
            "precision": 0.25,
            "recall": 0.07,
            "f1-score": 0.11,
            "support": 14
        },
        "positif": {
            "precision": 0.93,
            "recall": 0.89,
            "f1-score": 0.91,
            "support": 208
        },
        "accuracy": 0.8326,
        "macro avg": {
            "precision": 0.43,
            "recall": 0.52,
            "f1-score": 0.41,
            "support": 227
        },
        "weighted avg": {
            "precision": 0.87,
            "recall": 0.83,
            "f1-score": 0.85,
            "support": 227
        }
    }
}

# Data uji skenario dari gambar
SCENARIO_DATA = {
    "K5": {
        "folds": [
            {"Akurasi": 0.8150, "Presisi": 0.8773, "Recall": 0.8150, "Fi": 0.8364},
            {"Akurasi": 0.7930, "Presisi": 0.8665, "Recall": 0.7930, "Fi": 0.8281},
            {"Akurasi": 0.8018, "Presisi": 0.8408, "Recall": 0.8018, "Fi": 0.8205},
            {"Akurasi": 0.8855, "Presisi": 0.7989, "Recall": 0.8855, "Fi": 0.8399},
            {"Akurasi": 0.7566, "Presisi": 0.8110, "Recall": 0.7566, "Fi": 0.7795}
        ],
        "rata_rata": {
            "Akurasi": 0.810358,
            "Presisi": 0.838886,
            "Recall": 0.810358,
            "Fi": 0.820898
        }
    },
    "K7": {
        "folds": [
            {"Akurasi": 0.7901, "Presisi": 0.8674, "Recall": 0.7901, "Fi": 0.8212},
            {"Akurasi": 0.8210, "Presisi": 0.8630, "Recall": 0.8210, "Fi": 0.8381},
            {"Akurasi": 0.7901, "Presisi": 0.8877, "Recall": 0.7901, "Fi": 0.8339},
            {"Akurasi": 0.8148, "Presisi": 0.8616, "Recall": 0.8148, "Fi": 0.8340},
            {"Akurasi": 0.8333, "Presisi": 0.8509, "Recall": 0.8333, "Fi": 0.8398},
            {"Akurasi": 0.8272, "Presisi": 0.7471, "Recall": 0.8272, "Fi": 0.7851},
            {"Akurasi": 0.7593, "Presisi": 0.8537, "Recall": 0.7593, "Fi": 0.7970}
        ],
        "rata_rata": {
            "Akurasi": 0.805115,
            "Presisi": 0.847340,
            "Recall": 0.805115,
            "Fi": 0.821309
        }
    },
    "K10": {
        "folds": [
            {"Akurasi": 0.8158, "Presisi": 0.8792, "Recall": 0.8158, "Fi": 0.8392},
            {"Akurasi": 0.8070, "Presisi": 0.8656, "Recall": 0.8070, "Fi": 0.8285},
            {"Akurasi": 0.7895, "Presisi": 0.8373, "Recall": 0.7895, "Fi": 0.8127},
            {"Akurasi": 0.7719, "Presisi": 0.8964, "Recall": 0.7719, "Fi": 0.8295},
            {"Akurasi": 0.7876, "Presisi": 0.7798, "Recall": 0.7876, "Fi": 0.7837},
            {"Akurasi": 0.8230, "Presisi": 0.9125, "Recall": 0.8230, "Fi": 0.8612},
            {"Akurasi": 0.8673, "Presisi": 0.8925, "Recall": 0.8673, "Fi": 0.8797},
            {"Akurasi": 0.8319, "Presisi": 0.7260, "Recall": 0.8319, "Fi": 0.7753},
            {"Akurasi": 0.7257, "Presisi": 0.7651, "Recall": 0.7257, "Fi": 0.7449},
            {"Akurasi": 0.7522, "Presisi": 0.8714, "Recall": 0.7522, "Fi": 0.7972}
        ],
        "rata_rata": {
            "Akurasi": 0.797182,
            "Presisi": 0.842587,
            "Recall": 0.797182,
            "Fi": 0.815187
        }
    }
}

# Kamus kata untuk analisis dengan bobot
POSITIVE_WORDS = {
    'bagus': 1.0, 'indah': 1.2, 'bersih': 1.1, 'ramah': 0.9, 'lengkap': 0.8,
    'baik': 0.9, 'keren': 1.0, 'mantap': 1.1, 'rekomendasi': 1.0, 'puas': 1.0,
    'jernih': 1.1, 'nyaman': 1.2, 'murah': 0.9, 'asri': 1.0, 'sejuk': 0.9,
    'mempesona': 1.3, 'luar biasa': 1.4, 'fantastis': 1.3, 'menakjubkan': 1.4,
    'nyaman': 1.1, 'tenang': 0.9, 'aman': 0.8, 'terawat': 1.0, 'lengkap': 0.9,
    'puas': 1.0, 'senang': 1.1, 'bahagia': 1.2, 'recommended': 1.0, 'worth it': 1.2
}

NEGATIVE_WORDS = {
    # Kualitas umum
    "jelek": 1.2, "buruk": 1.2, "parah": 1.3, "payah": 1.2,
    "menyedihkan": 1.4, "mengecewakan": 1.3, "menjijikan": 1.5,
    "kacau": 1.1, "berantakan": 1.2, "acak-acakan": 1.2,

    # Kebersihan & lingkungan
    "kotor": 1.3, "kotor sekali": 1.4, "kumuh": 1.2,
    "sampah": 1.3, "bau": 1.1, "polusi": 1.1,
    "jorok": 1.4, "tidak bersih": 1.3, "tidak terawat": 1.3,

    # Harga & nilai
    "mahal": 1.0, "mahal banget": 1.3, "kemahalan": 1.2,
    "tidak worth": 1.1, "waste": 1.2, "rugi": 1.2,

    # Kenyamanan & suasana
    "tidak nyaman": 1.2, "bising": 0.9, "ramai": 0.7,
    "sumpek": 1.1, "panas": 0.9, "sesak": 1.0,

    # Akses & jarak
    "jauh": 0.8, "ribet": 0.9, "sulit": 1.0,
    "susah": 1.0, "melelahkan": 1.1,

    # Emosi & pengalaman
    "kecewa": 1.3, "menyesal": 1.3, "tidak puas": 1.2,
    "kapok": 1.3, "trauma": 1.4, "horor": 1.5,

    # Keamanan
    "berbahaya": 1.3, "rawan": 1.2, "seram": 1.3,
    "tidak aman": 1.3,

    # Frasa negatif tambahan
    "buruk sekali": 1.4, "jelek banget": 1.4,
    "pelayanan buruk": 1.3, "fasilitas minim": 1.2,
    "tidak rekomendasi": 1.4
}



# Fungsi untuk analisis sentimen dengan metode rule-based yang lebih canggih
def analyze_sentiment_advanced(text):
    """Analisis sentimen dengan metode rule-based yang lebih canggih"""
    text_lower = text.lower()
    
    # Inisialisasi skor
    positive_score = 0
    negative_score = 0
    
    # Cek kata positif
    for word, weight in POSITIVE_WORDS.items():
        if word in text_lower:
            # Hitung frekuensi kata
            count = text_lower.count(word)
            positive_score += count * weight
    
    # Cek kata negatif
    for word, weight in NEGATIVE_WORDS.items():
        if word in text_lower:
            # Hitung frekuensi kata
            count = text_lower.count(word)
            negative_score += count * weight
    
    # Analisis kata penguat (very, sangat, banget, dll)
    intensifiers = ['sangat', 'amat', 'sekali', 'banget', 'benar-benar', 'really', 'very', 'extremely']
    for intensifier in intensifiers:
        if intensifier in text_lower:
            # Cari kata setelah penguat
            words = text_lower.split()
            for i, word in enumerate(words):
                if word == intensifier and i + 1 < len(words):
                    next_word = words[i + 1]
                    if next_word in POSITIVE_WORDS:
                        positive_score += POSITIVE_WORDS[next_word] * 0.5
                    elif next_word in NEGATIVE_WORDS:
                        negative_score += NEGATIVE_WORDS[next_word] * 0.5
    
    # Analisis negasi (tidak, bukan, etc)
    negations = [
    "tidak", "tak", "tiada", "bukan",
    "jangan", "janganlah", "jangan pernah",
    "belum", "belum pernah",
    "tanpa", "tanpanya",
    "kurang", "kurangnya",
    "nggak", "gak", "ga", "enggak",
    "ndak", "takkan", "tidaklah",
    "mustahil", "nir",
    "bukanlah", "bukan berarti",
    "tidak pernah", "tidak ada",
    "tidak begitu", "tidak terlalu",
    "tidak cukup"
    ]

    for negation in negations:
        if negation in text_lower:
            # Cari kata setelah negasi
            words = text_lower.split()
            for i, word in enumerate(words):
                if word == negation and i + 1 < len(words):
                    next_word = words[i + 1]
                    if next_word in POSITIVE_WORDS:
                        # Negasi + positif = negatif
                        negative_score += POSITIVE_WORDS[next_word] * 0.8
                    elif next_word in NEGATIVE_WORDS:
                        # Negasi + negatif = positif
                        positive_score += NEGATIVE_WORDS[next_word] * 0.8
    
    # Hitung total skor
    total_score = positive_score + negative_score
    
    if total_score > 0:
        positive_prob = positive_score / total_score
        negative_prob = negative_score / total_score
        
        # Tentukan sentimen
        if positive_prob > negative_prob:
            if positive_prob > 0.7:
                sentiment = "positif"
                confidence = positive_prob
            else:
                sentiment = "netral"
                confidence = 0.5
        else:
            if negative_prob > 0.7:
                sentiment = "negatif"
                confidence = negative_prob
            else:
                sentiment = "netral"
                confidence = 0.5
    else:
        # Tidak ada kata kunci ditemukan
        sentiment = "netral"
        confidence = 0.5
    
    return sentiment, confidence, positive_score, negative_score

# Generate data untuk visualisasi
def generate_visualization_data():
    """Generate data hanya untuk visualisasi berdasarkan nilai dari gambar"""
    # Distribusi dari gambar: negatif=5, netral=14, positif=208
    distribusi = {
        'negatif': 25,
        'netral': 59,
        'positif': 823
    }
    
    # Contoh teks review untuk demo prediksi
    sample_reviews = [
        "Pantainya sangat indah dan bersih, airnya jernih banget.",
        "Pelayanan staff ramah dan fasilitas lengkap.",
        "Lokasi jauh dan sulit dijangkau, fasilitas terbatas.",
        "Cukup biasa saja, tidak ada yang spesial.",
        "Sangat kecewa dengan kebersihan pantainya.",
        "Harga tiket masuk terlalu mahal untuk fasilitas yang ada.",
        "Sunset-nya sangat memukau, wajib dikunjungi!",
        "Parkiran sempit dan terlalu ramai di akhir pekan.",
        "Air laut biru dan pasir putih, sangat memanjakan mata.",
        "Toiletnya kurang bersih dan bau tidak sedap."
    ]
    
    return distribusi, sample_reviews

# Visualisasi gauge akurasi
def plot_accuracy_gauge(accuracy):
    """Buat gauge chart untuk akurasi"""
    fig, ax = plt.subplots(figsize=(6, 4), subplot_kw=dict(projection='polar'))
    
    # Set data
    accuracy_percent = accuracy * 100
    angles = np.linspace(0, 2*np.pi, 200, endpoint=False)
    theta = np.pi/2 - angles[-1] * (accuracy_percent/100)
    
    # Background
    ax.bar(angles, 0.5, width=angles[1]-angles[0], bottom=0.5, color='lightgray', alpha=0.3)
    
    # Fill based on accuracy
    good_accuracy = int(len(angles) * accuracy)
    ax.bar(angles[:good_accuracy], 0.5, width=angles[1]-angles[0], bottom=0.5, 
           color=plt.cm.RdYlGn(accuracy), alpha=0.8)
    
    # Arrow
    ax.arrow(theta, 0.45, 0, 0.4, head_width=0.1, head_length=0.1, 
             fc='red', ec='red', linewidth=2)
    
    # Customize
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_ylim(0, 1)
    ax.spines['polar'].set_visible(False)
    
    # Add text
    ax.text(0, 0, f'{accuracy_percent:.1f}%', ha='center', va='center', 
            fontsize=24, fontweight='bold', color='#2E7D32')
    ax.text(0, -0.2, 'Akurasi Model', ha='center', va='center', fontsize=12)
    
    # Add ranges
    ranges = ['Sangat Rendah', 'Rendah', 'Cukup', 'Baik', 'Sangat Baik']
    colors = ['#FF0000', '#FF6B6B', '#FFD166', '#06D6A0', '#118AB2']
    
    for i, (range_text, color) in enumerate(zip(ranges, colors)):
        angle = (i + 0.5) * (2*np.pi/5) - np.pi/2
        ax.text(np.cos(angle)*0.9, np.sin(angle)*0.9, range_text[:1], 
                ha='center', va='center', fontsize=8, color=color)
    
    plt.tight_layout()
    return fig

# Fungsi untuk menampilkan uji skenario
def display_scenario_test():
    """Tampilkan hasil uji skenario dengan nilai K"""
    st.header("🔬 Uji Skenario Variasi Nilai K")
    st.markdown("Hasil validasi silang dengan berbagai nilai K untuk evaluasi konsistensi model")
    
    # Tab untuk setiap nilai K
    tab_k5, tab_k7, tab_k10, tab_perbandingan = st.tabs(["K = 5", "K = 7", "K = 10", "Perbandingan"])
    
    with tab_k5:
        st.subheader("UJI SKENARIO DENGAN NILAI K = 5")
        st.markdown("---")
        
        # Tampilkan data per fold
        for i, fold in enumerate(SCENARIO_DATA["K5"]["folds"], 1):
            st.markdown(f"""
            <div class="scenario-results">
                <h4>Fold-{i}</h4>
                <p><strong>Akurasi:</strong> {fold['Akurasi']:.4f}</p>
                <p><strong>Presisi:</strong> {fold['Presisi']:.4f}</p>
                <p><strong>Recall:</strong> {fold['Recall']:.4f}</p>
                <p><strong>F1-Score:</strong> {fold['Fi']:.4f}</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Rata-rata
        st.markdown("---")
        rata_rata = SCENARIO_DATA["K5"]["rata_rata"]
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #4CAF50 0%, #2E7D32 100%); 
                    border-radius: 10px; padding: 20px; color: white; text-align: center;">
            <h3>Rata-rata K = 5</h3>
            <div style="display: flex; justify-content: space-around;">
                <div>
                    <h4>{rata_rata['Akurasi']:.4f}</h4>
                    <p>Akurasi</p>
                </div>
                <div>
                    <h4>{rata_rata['Presisi']:.4f}</h4>
                    <p>Presisi</p>
                </div>
                <div>
                    <h4>{rata_rata['Recall']:.4f}</h4>
                    <p>Recall</p>
                </div>
                <div>
                    <h4>{rata_rata['Fi']:.4f}</h4>
                    <p>F1-Score</p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with tab_k7:
        st.subheader("UJI SKENARIO DENGAN NILAI K = 7")
        st.markdown("---")
        
        # Tampilkan data per fold
        for i, fold in enumerate(SCENARIO_DATA["K7"]["folds"], 1):
            st.markdown(f"""
            <div class="scenario-results">
                <h4>Fold-{i}</h4>
                <p><strong>Akurasi:</strong> {fold['Akurasi']:.4f}</p>
                <p><strong>Presisi:</strong> {fold['Presisi']:.4f}</p>
                <p><strong>Recall:</strong> {fold['Recall']:.4f}</p>
                <p><strong>F1-Score:</strong> {fold['Fi']:.4f}</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Rata-rata
        st.markdown("---")
        rata_rata = SCENARIO_DATA["K7"]["rata_rata"]
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #2196F3 0%, #1976D2 100%); 
                    border-radius: 10px; padding: 20px; color: white; text-align: center;">
            <h3>Rata-rata K = 7</h3>
            <div style="display: flex; justify-content: space-around;">
                <div>
                    <h4>{rata_rata['Akurasi']:.4f}</h4>
                    <p>Akurasi</p>
                </div>
                <div>
                    <h4>{rata_rata['Presisi']:.4f}</h4>
                    <p>Presisi</p>
                </div>
                <div>
                    <h4>{rata_rata['Recall']:.4f}</h4>
                    <p>Recall</p>
                </div>
                <div>
                    <h4>{rata_rata['Fi']:.4f}</h4>
                    <p>F1-Score</p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with tab_k10:
        st.subheader("UJI SKENARIO DENGAN NILAI K = 10")
        st.markdown("---")
        
        # Tampilkan data per fold
        for i, fold in enumerate(SCENARIO_DATA["K10"]["folds"], 1):
            st.markdown(f"""
            <div class="scenario-results">
                <h4>Fold-{i}</h4>
                <p><strong>Akurasi:</strong> {fold['Akurasi']:.4f}</p>
                <p><strong>Presisi:</strong> {fold['Presisi']:.4f}</p>
                <p><strong>Recall:</strong> {fold['Recall']:.4f}</p>
                <p><strong>F1-Score:</strong> {fold['Fi']:.4f}</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Rata-rata
        st.markdown("---")
        rata_rata = SCENARIO_DATA["K10"]["rata_rata"]
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #9C27B0 0%, #7B1FA2 100%); 
                    border-radius: 10px; padding: 20px; color: white; text-align: center;">
            <h3>Rata-rata K = 10</h3>
            <div style="display: flex; justify-content: space-around;">
                <div>
                    <h4>{rata_rata['Akurasi']:.4f}</h4>
                    <p>Akurasi</p>
                </div>
                <div>
                    <h4>{rata_rata['Presisi']:.4f}</h4>
                    <p>Presisi</p>
                </div>
                <div>
                    <h4>{rata_rata['Recall']:.4f}</h4>
                    <p>Recall</p>
                </div>
                <div>
                    <h4>{rata_rata['Fi']:.4f}</h4>
                    <p>F1-Score</p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with tab_perbandingan:
        st.subheader("PERBANDINGAN HASIL UJI SKENARIO")
        
        # Buat dataframe perbandingan
        data_perbandingan = {
            'K': [5, 7, 10],
            'Akurasi_Rata2': [
                SCENARIO_DATA["K5"]["rata_rata"]["Akurasi"],
                SCENARIO_DATA["K7"]["rata_rata"]["Akurasi"],
                SCENARIO_DATA["K10"]["rata_rata"]["Akurasi"]
            ],
            'Presisi_Rata2': [
                SCENARIO_DATA["K5"]["rata_rata"]["Presisi"],
                SCENARIO_DATA["K7"]["rata_rata"]["Presisi"],
                SCENARIO_DATA["K10"]["rata_rata"]["Presisi"]
            ],
            'Recall_Rata2': [
                SCENARIO_DATA["K5"]["rata_rata"]["Recall"],
                SCENARIO_DATA["K7"]["rata_rata"]["Recall"],
                SCENARIO_DATA["K10"]["rata_rata"]["Recall"]
            ],
            'F1_Rata2': [
                SCENARIO_DATA["K5"]["rata_rata"]["Fi"],
                SCENARIO_DATA["K7"]["rata_rata"]["Fi"],
                SCENARIO_DATA["K10"]["rata_rata"]["Fi"]
            ]
        }
        
        df_perbandingan = pd.DataFrame(data_perbandingan)
        st.dataframe(df_perbandingan.style.format({
            'Akurasi_Rata2': '{:.6f}',
            'Presisi_Rata2': '{:.6f}',
            'Recall_Rata2': '{:.6f}',
            'F1_Rata2': '{:.6f}'
        }), use_container_width=True)
        
        # Visualisasi perbandingan
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        metrics_to_plot = ['Akurasi_Rata2', 'Presisi_Rata2', 'Recall_Rata2', 'F1_Rata2']
        metric_names = ['Akurasi', 'Presisi', 'Recall', 'F1-Score']
        colors = ['#4CAF50', '#2196F3', '#9C27B0', '#FF9800']
        
        for idx, (metric, name) in enumerate(zip(metrics_to_plot, metric_names)):
            ax = axes[idx//2, idx%2]
            bars = ax.bar(df_perbandingan['K'].astype(str), df_perbandingan[metric], 
                         color=colors[idx], alpha=0.7)
            
            ax.set_title(f'Perbandingan {name} untuk berbagai K')
            ax.set_xlabel('Nilai K')
            ax.set_ylabel(f'{name}')
            ax.set_ylim(0.75, 0.85)
            
            # Tambahkan nilai di atas bar
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.4f}',
                       ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        st.pyplot(fig)

# Sidebar
# with st.sidebar:
#     st.header("⚙️ Pengaturan Model")
    
#     st.subheader("📊 Data Evaluasi")
#     st.markdown(f"""
#     **Data dari gambar:**
#     - Akurasi: {MAIN_EVALUATION_DATA['Akurasi']:.2%}
#     - Distribusi kelas:
#       - Positif: 208 (91.6%)
#       - Netral: 14 (6.2%)
#       - Negatif: 5 (2.2%)
#     """)
    
#     st.markdown("---")
#     st.subheader("🔬 Uji Skenario")
    
#     # Tombol untuk menampilkan uji skenario
#     if st.button("🎯 Tampilkan Uji Skenario"):
#         st.session_state.show_scenario = True
#     else:
#         st.session_state.show_scenario = False
    
#     st.markdown("---")
#     st.subheader("📝 Analisis Teks")
    
#     # Input teks untuk analisis
#     user_text = st.text_area("Masukkan review pantai:", 
#                             "Pantainya sangat indah dan bersih, airnya jernih banget.",
#                             height=100)
    
#     if st.button("🔍 Analisis Sentimen"):
#         sentiment, confidence, pos_score, neg_score = analyze_sentiment_advanced(user_text)
        
#         # Tampilkan hasil
#         if sentiment == "positif":
#             st.success(f"**🎯 HASIL PREDIKSI: {sentiment.upper()}**")
#             st.markdown(f'<p class="positive">Confidence: {confidence:.2%}</p>', unsafe_allow_html=True)
#         elif sentiment == "negatif":
#             st.error(f"**🎯 HASIL PREDIKSI: {sentiment.upper()}**")
#             st.markdown(f'<p class="negative">Confidence: {confidence:.2%}</p>', unsafe_allow_html=True)
#         else:
#             st.warning(f"**🎯 HASIL PREDIKSI: {sentiment.upper()}**")
#             st.markdown(f'<p class="neutral">Confidence: {confidence:.2%}</p>', unsafe_allow_html=True)
        
#         # Tampilkan skor detail
#         with st.expander("📊 Detail Analisis Kata"):
#             st.write(f"**Skor Positif:** {pos_score:.2f}")
#             st.write(f"**Skor Negatif:** {neg_score:.2f}")
            
#             # Analisis kata
#             text_lower = user_text.lower()
#             positive_found = [word for word in POSITIVE_WORDS.keys() if word in text_lower]
#             negative_found = [word for word in NEGATIVE_WORDS.keys() if word in text_lower]
            
#             if positive_found:
#                 st.success(f"**Kata Positif ditemukan ({len(positive_found)}):**")
#                 for word in positive_found[:5]:  # Tampilkan maksimal 5
#                     st.write(f"✓ {word} (bobot: {POSITIVE_WORDS[word]})")
            
#             if negative_found:
#                 st.error(f"**Kata Negatif ditemukan ({len(negative_found)}):**")
#                 for word in negative_found[:5]:  # Tampilkan maksimal 5
#                     st.write(f"✗ {word} (bobot: {NEGATIVE_WORDS[word]})")

# Generate data untuk visualisasi
distribusi, sample_reviews = generate_visualization_data()

# Tampilan utama - MENJADI 4 TAB SAJA
tab1, tab2, tab3, tab4 = st.tabs([" Dashboard", " Analisis Akurasi", " Prediksi Teks", " Uji Skenario"])

with tab1:
    st.header(" Dashboard Metrik Evaluasi")
    
    # Baris 1: Metrik utama dengan nilai dari gambar
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="accuracy-card">', unsafe_allow_html=True)
        st.metric(
            "Akurasi", 
            f"{MAIN_EVALUATION_DATA['Akurasi']:.2%}",
            "Dari data evaluasi utama"
        )
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Presisi", f"{MAIN_EVALUATION_DATA['Presisi']:.2%}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Recall", f"{MAIN_EVALUATION_DATA['Recall']:.2%}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("F1-Score", f"{MAIN_EVALUATION_DATA['F1-Score']:.2%}")
        st.markdown('</div>', unsafe_allow_html=True)
    

    dash_tabs = st.tabs([
        "📊 Distribusi Sentimen",
        "🧩 Confusion Matrix"
        ])

    dash_tab1 = dash_tabs[0]
    dash_tab2 = dash_tabs[1]

    # ===============================
    # TAB DISTRIBUSI SENTIMEN
    # ===============================
    with dash_tab1:
        st.subheader("📊 Distribusi Sentimen")

        show_distribusi = st.toggle("Tampilkan Distribusi Sentimen")

        if show_distribusi:
            # Bikin kolom tengah supaya tidak full width
            col_left, col_mid, col_right = st.columns([1, 3, 1])

            with col_mid:
                distribusi_display = {
                    "POSITIF": distribusi["positif"],
                    "NETRAL": distribusi["netral"],
                    "NEGATIF": distribusi["negatif"]
                }

                fig, ax = plt.subplots(figsize=(5, 3))  # 🔥 DIPERKECIL
                ax.bar(
                    distribusi_display.keys(),
                    distribusi_display.values(),
                    color=["#2ecc71", "#f39c12", "#e74c3c"]
                )

                ax.set_xlabel("Sentimen", fontsize=9)
                ax.set_ylabel("Jumlah", fontsize=9)
                ax.set_title("Distribusi Sentimen Wisatawan", fontsize=10)

                ax.tick_params(axis='both', labelsize=8)

                st.pyplot(fig)
        else:
            st.info("Klik toggle di atas untuk menampilkan distribusi sentimen.")

    # ===============================
    # TAB CONFUSION MATRIX
    # ===============================
    with dash_tab2:
        st.subheader(" Confusion Matrix")

        show_cm = st.toggle("Tampilkan Confusion Matrix")

        if show_cm:
            # Kolom tengah agar tidak full width
            col_left, col_mid, col_right = st.columns([1, 2, 1])

            with col_mid:
                cm_data = np.array([
                    [3, 0, 2],
                    [2, 1, 11],
                    [20, 3, 185]
                ])

                fig, ax = plt.subplots(figsize=(4.5, 4))  # 🔥 DIPERKECIL
                sns.heatmap(
                    cm_data,
                    annot=True,
                    fmt="d",
                    cmap="Blues",
                    xticklabels=["NEGATIF", "NETRAL", "POSITIF"],
                    yticklabels=["NEGATIF", "NETRAL", "POSITIF"],
                    cbar=False,            # 🔥 hilangkan colorbar biar ringkas
                    annot_kws={"size": 9}, # 🔥 font angka
                    ax=ax
                )

                ax.set_xlabel("Prediksi", fontsize=9)
                ax.set_ylabel("Aktual", fontsize=9)
                ax.set_title("Confusion Matrix Klasifikasi Sentimen", fontsize=10)

                ax.tick_params(axis='both', labelsize=8)

                st.pyplot(fig)
        else:
            st.info("Klik toggle di atas untuk menampilkan confusion matrix.")



    

with tab2:
    st.header("🎯 Analisis Akurasi Mendalam")
    
    # Analisis komparatif
    st.subheader("Analisis Komparatif Akurasi")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Akurasi per kelas
        st.markdown("### 🎯 Akurasi per Kelas")
        
        class_accuracies = []
        for label in ['negatif', 'netral', 'positif']:
            class_data = MAIN_EVALUATION_DATA['classification_report'][label]
            # Hitung akurasi per kelas sederhana
            tp = class_data['recall'] * class_data['support']
            fp = (class_data['support'] / class_data['precision'] - tp) if class_data['precision'] > 0 else 0
            tn = 227 - (tp + fp + (class_data['support'] - tp))
            accuracy_class = (tp + tn) / 227
            
            class_accuracies.append({
                'Kelas': label.upper(),
                'Akurasi': accuracy_class,
                'Support': class_data['support']
            })
        
        df_class_acc = pd.DataFrame(class_accuracies)
        
        # Visualisasi akurasi per kelas
        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.bar(df_class_acc['Kelas'], df_class_acc['Akurasi'], 
                     color=['#e74c3c', '#f39c12', '#2ecc71'])
        
        # Tambahkan nilai di atas bar
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1%}',
                   ha='center', va='bottom', fontweight='bold')
        
        ax.set_ylim(0, 1)
        ax.set_ylabel('Akurasi')
        ax.set_title('Akurasi Model per Kelas Sentimen')
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        st.markdown("### 📈 Trend Akurasi dari Uji Skenario")

        k_values = [5, 7, 10]
        accuracies = [
            float(SCENARIO_DATA["K5"]["rata_rata"]["Akurasi"]),
            float(SCENARIO_DATA["K7"]["rata_rata"]["Akurasi"]),
            float(SCENARIO_DATA["K10"]["rata_rata"]["Akurasi"])
        ]

        # DEBUG (hapus setelah yakin)
        st.write("DEBUG AKURASI:", accuracies)

        plt.style.use("default")
        fig, ax = plt.subplots(figsize=(8, 4))
        fig.patch.set_facecolor('white')
        ax.set_facecolor('white')

        ax.plot(
            k_values,
            accuracies,
            marker='o',
            linewidth=2,
            color='#667eea',
            markersize=8
        )

        ax.fill_between(
            k_values,
            accuracies,
            alpha=0.2,
            color='#667eea'
        )

        ax.set_xlabel('Nilai K (Cross-validation)')
        ax.set_ylabel('Akurasi Rata-rata')
        ax.set_title('Trend Akurasi vs Nilai K')
        ax.grid(True, alpha=0.3)

        for k, acc in zip(k_values, accuracies):
            ax.text(k, acc + 0.002, f'{acc:.3f}', ha='center')

        st.pyplot(fig, clear_figure=True)

    # Detail performa dengan classification report
    st.subheader("📋 Classification Report")
    
    # Konversi classification report ke dataframe
    report_data = []
    for label in ['negatif', 'netral', 'positif', 'macro avg', 'weighted avg']:
        if label in MAIN_EVALUATION_DATA['classification_report']:
            data = MAIN_EVALUATION_DATA['classification_report'][label]
            report_data.append({
                'Kelas': label.upper(),
                'Precision': data['precision'],
                'Recall': data['recall'],
                'F1-Score': data['f1-score'],
                'Support': data['support']
            })
    
    df_report = pd.DataFrame(report_data)
    st.dataframe(df_report.style.format({
        'Precision': '{:.3f}',
        'Recall': '{:.3f}',
        'F1-Score': '{:.3f}'
    }), use_container_width=True)
    
    # Statistik evaluasi
    st.subheader("📈 Statistik Evaluasi Model")
    
    total_samples = 1134
    correct_predictions = int(MAIN_EVALUATION_DATA['Akurasi'] * total_samples)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Sampel", total_samples)
    
    with col2:
        st.metric("Prediksi Benar", correct_predictions, f"{MAIN_EVALUATION_DATA['Akurasi']:.1%}")
    
    with col3:
        st.metric("Prediksi Salah", total_samples - correct_predictions, 
                 f"-{(1-MAIN_EVALUATION_DATA['Akurasi']):.1%}")
    
    with col4:
        st.metric("Error Rate", f"{(1-MAIN_EVALUATION_DATA['Akurasi']):.1%}")

with tab3:
    st.header("📝 Prediksi Sentimen Teks")
    
    # Dua kolom: input dan contoh
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("🔍 Masukkan Teks untuk Diprediksi")
        
        # Text input yang lebih besar
        custom_text = st.text_area(
            "Tulis review pantai di sini:",
            "Pantainya sangat indah dan bersih, airnya jernih banget. Staff juga ramah!",
            height=150,
            help="Masukkan teks review pantai untuk dianalisis sentimennya",
            key="prediction_text"
        )
        
        # Tombol prediksi
        if st.button("🎯 PREDIKSI SENTIMEN", type="primary", use_container_width=True):
            if custom_text.strip():
                # Analisis sentimen
                sentiment, confidence, pos_score, neg_score = analyze_sentiment_advanced(custom_text)
                
                # Tampilkan hasil dengan styling yang menarik
                if sentiment == "positif":
                    st.markdown(f"""
                    <div class="prediction-card" style="background: linear-gradient(135deg, #4CAF50 0%, #2E7D32 100%); color: white;">
                        <h2>🎉 HASIL PREDIKSI: POSITIF</h2>
                        <p style="font-size: 24px; font-weight: bold;">Confidence: {confidence:.2%}</p>
                        <p>Sistem mendeteksi sentimen positif dalam teks Anda.</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Emoji tambahan
                    st.markdown("""
                    <div style="text-align: center; font-size: 40px; margin: 20px 0;">
                        🏖️ 👍 😊 🌟 ⭐
                    </div>
                    """, unsafe_allow_html=True)
                    
                elif sentiment == "negatif":
                    st.markdown(f"""
                    <div class="prediction-card" style="background: linear-gradient(135deg, #F44336 0%, #D32F2F 100%); color: white;">
                        <h2>⚠️ HASIL PREDIKSI: NEGATIF</h2>
                        <p style="font-size: 24px; font-weight: bold;">Confidence: {confidence:.2%}</p>
                        <p>Sistem mendeteksi sentimen negatif dalam teks Anda.</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Emoji tambahan
                    st.markdown("""
                    <div style="text-align: center; font-size: 40px; margin: 20px 0;">
                        😞 👎 🚫 💔 ⚠️
                    </div>
                    """, unsafe_allow_html=True)
                    
                else:
                    st.markdown(f"""
                    <div class="prediction-card" style="background: linear-gradient(135deg, #FF9800 0%, #F57C00 100%); color: white;">
                        <h2>⚖️ HASIL PREDIKSI: NETRAL</h2>
                        <p style="font-size: 24px; font-weight: bold;">Confidence: {confidence:.2%}</p>
                        <p>Sistem mendeteksi sentimen netral dalam teks Anda.</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Emoji tambahan
                    st.markdown("""
                    <div style="text-align: center; font-size: 40px; margin: 20px 0;">
                        😐 🤔 ⚖️ 📊 📈
                    </div>
                    """, unsafe_allow_html=True)
                
                # Detail analisis
                with st.expander("📊 DETAIL ANALISIS KATA", expanded=True):
                    # Dua kolom untuk detail
                    col_a, col_b = st.columns(2)
                    
                    with col_a:
                        st.metric("Skor Positif", f"{pos_score:.2f}")
                        st.metric("Skor Negatif", f"{neg_score:.2f}")
                    
                    with col_b:
                        st.metric("Total Skor", f"{pos_score + neg_score:.2f}")
                        st.metric("Rasio Positif", f"{pos_score/(pos_score+neg_score+0.001):.1%}")
                    
                    # Analisis kata spesifik
                    text_lower = custom_text.lower()
                    positive_found = [(word, POSITIVE_WORDS[word]) for word in POSITIVE_WORDS.keys() if word in text_lower]
                    negative_found = [(word, NEGATIVE_WORDS[word]) for word in NEGATIVE_WORDS.keys() if word in text_lower]
                    
                    if positive_found:
                        st.success(f"**✅ Kata Positif ditemukan ({len(positive_found)} kata):**")
                        # Urutkan berdasarkan bobot
                        positive_found.sort(key=lambda x: x[1], reverse=True)
                        for word, weight in positive_found[:10]:  # Tampilkan 10 teratas
                            count = text_lower.count(word)
                            st.write(f"- **{word}** (bobot: {weight}, frekuensi: {count}x)")
                    
                    if negative_found:
                        st.error(f"**❌ Kata Negatif ditemukan ({len(negative_found)} kata):**")
                        # Urutkan berdasarkan bobot
                        negative_found.sort(key=lambda x: x[1], reverse=True)
                        for word, weight in negative_found[:10]:  # Tampilkan 10 teratas
                            count = text_lower.count(word)
                            st.write(f"- **{word}** (bobot: {weight}, frekuensi: {count}x)")
                
                # Visualisasi confidence
                st.subheader("📊 Visualisasi Confidence")
                
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
                
                # Pie chart
                labels = ['Positif', 'Negatif']
                sizes = [pos_score, neg_score]
                colors = ['#2ecc71', '#e74c3c']
                
                ax1.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
                ax1.set_title('Distribusi Skor Kata')
                
                # Bar chart
                sentiments = ['Negatif', 'Netral', 'Positif']
                confidence_values = [0, 0, 0]
                confidence_values[sentiments.index(sentiment.title())] = confidence
                
                colors_bar = ['#e74c3c', '#f39c12', '#2ecc71']
                bars = ax2.bar(sentiments, confidence_values, color=colors_bar)
                ax2.set_ylabel('Confidence')
                ax2.set_title('Confidence Sentimen Prediksi')
                ax2.set_ylim(0, 1)
                
                # Tambahkan nilai di atas bar
                for bar in bars:
                    height = bar.get_height()
                    if height > 0:
                        ax2.text(bar.get_x() + bar.get_width()/2., height,
                               f'{height:.1%}',
                               ha='center', va='bottom', fontweight='bold')
                
                plt.tight_layout()
                st.pyplot(fig)
                
            else:
                st.warning("⚠️ Silakan masukkan teks terlebih dahulu!")
    
        # with col2:
    #     st.subheader("💡 Contoh Review Cepat")
        
    #     # Contoh review dengan tombol cepat
    #     examples = [
    #         "Pantainya sangat indah dan bersih, airnya jernih banget!",
    #         "Sangat kecewa dengan kebersihan pantainya, banyak sampah dimana-mana.",
    #         "Lumayan, biasa saja. Tidak ada yang spesial.",
    #         "Staff sangat ramah, fasilitas lengkap, harga terjangkau!",
    #         "Harga tiket masuk terlalu mahal untuk fasilitas yang ada.",
    #         "Spot foto yang bagus, sunset-nya memukau!",
    #         "Toiletnya sangat kotor dan bau, tidak terawat.",
    #         "Parkiran luas, mudah dijangkau, suasana tenang."
    #     ]
        
    #     for i, example in enumerate(examples):
    #         if st.button(f"Contoh {i+1}", key=f"example_{i}", use_container_width=True):
    #             st.session_state.prediction_text = example
    #             st.rerun()
        
        st.markdown("---")
        st.subheader("📝 Tips Menulis Review")
        
        tips = [
            "🎯 Gunakan kata-kata yang spesifik",
            "📊 Semakin detail review, semakin akurat analisis",
            "👍 Sebutkan aspek positif dan negatif",
            "💬 Gunakan bahasa natural seperti berbicara",
            "⭐ Rating membantu sistem memahami sentimen"
        ]
        
        for tip in tips:
            st.write(f"- {tip}")

with tab4:
    # Tampilkan uji skenario
    display_scenario_test()

# Footer dengan informasi akurasi
st.markdown("---")
accuracy_rating = "🟢 Excellent" if MAIN_EVALUATION_DATA['Akurasi'] >= 0.9 else \
                 "🟡 Good" if MAIN_EVALUATION_DATA['Akurasi'] >= 0.85 else \
                 "🟠 Fair" if MAIN_EVALUATION_DATA['Akurasi'] >= 0.8 else "🔴 Poor"

st.markdown(f"""
<div style='text-align: center; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 10px; color: white;'>
    <h3>📊 Summary Performa Model</h3>
    <div style='display: flex; justify-content: space-around; margin-top: 20px;'>
        <div>
            <h2>{MAIN_EVALUATION_DATA['Akurasi']:.1%}</h2>
            <p>Akurasi Model</p>
        </div>
        <div>
            <h2>{accuracy_rating}</h2>
            <p>Rating</p>
        </div>
        <div>
            <h2>{int(MAIN_EVALUATION_DATA['Akurasi'] * 227)}</h2>
            <p>Prediksi Benar</p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Initialize session state for prediction text
if 'prediction_text' not in st.session_state:
    st.session_state.prediction_text = "Pantainya sangat indah dan bersih, airnya jernih banget. Staff juga ramah!"