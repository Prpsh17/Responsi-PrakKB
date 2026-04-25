"""
expert_system.py
================
Modul Sistem Pakar (Rule-Based, Forward Chaining) untuk GriyaSmart.

Menentukan:
  1. Tipe Rumah yang Direkomendasikan
  2. Metode Pembayaran yang Disarankan
  3. Prediksi Harga Rumah dalam 5 tahun (Future Value)

Forward Chaining:
  Fakta awal → Rule dicocokkan secara berurutan → Fakta baru diturunkan
  sampai semua kesimpulan terpenuhi.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# 1. Data Classes – Fakta & Rekomendasi
# ---------------------------------------------------------------------------

@dataclass
class InputFacts:
    """Kumpulan fakta awal dari pengguna."""
    salary: float            # Gaji bulanan (IDR)
    children_count: int      # Jumlah anak
    purchase_purpose: str    # 'investment' atau 'residential'
    house_price: float       # Harga rumah saat ini (IDR)
    financial_score: float   # Output dari modul fuzzy (0–100)


@dataclass
class Recommendation:
    """Hasil rekomendasi dari sistem pakar."""
    house_type: Optional[str]       = None   # Tipe rumah
    payment_method: Optional[str]   = None   # Metode pembayaran
    growth_rate: float              = 0.0    # Tingkat pertumbuhan / tahun
    future_value: float             = 0.0    # Harga proyeksi 5 tahun
    rationale: list[str]            = field(default_factory=list)  # Alasan


# ---------------------------------------------------------------------------
# 2. Rule Definitions
# ---------------------------------------------------------------------------

# Rule Base – Tipe Rumah
# Format: (financial_score_label, children_count_max) → house_type
HOUSE_TYPE_RULES = [
    # Label skor  | Maks anak | Tipe Rumah
    ("Tinggi",    2,           "Rumah Mewah (Type 120+)"),
    ("Tinggi",    5,           "Rumah Besar (Type 90)"),
    ("Sedang",    2,           "Rumah Menengah (Type 70)"),
    ("Sedang",    5,           "Rumah Sedang (Type 54)"),
    ("Rendah",    2,           "Rumah Minimalis (Type 36)"),
    ("Rendah",    5,           "Rumah Subsidi (Type 21)"),
]

# Rule Base – Metode Pembayaran
# Format: (salary_min, purpose) → payment_method
PAYMENT_RULES = [
    # Gaji min (IDR)  | Tujuan        | Metode
    (20_000_000,       "investment",  "Cash / Tunai Keras"),
    (10_000_000,       "investment",  "KPR Konvensional (DP 30%)"),
    (0,                "investment",  "KPR Bersubsidi (FLPP)"),
    (15_000_000,       "residential", "Cash Bertahap"),
    (7_000_000,        "residential", "KPR Konvensional (DP 20%)"),
    (0,                "residential", "KPR Bersubsidi (FLPP)"),
]

# Tingkat pertumbuhan per tujuan (per tahun)
GROWTH_RATES = {
    "investment":  0.10,   # 10 % / tahun
    "residential": 0.05,   # 5 % / tahun
}


# ---------------------------------------------------------------------------
# 3. Helper – Score Label (sinkron dengan fuzzy_logic.get_score_label)
# ---------------------------------------------------------------------------

def _score_label(score: float) -> str:
    if score < 35:
        return "Rendah"
    elif score < 65:
        return "Sedang"
    else:
        return "Tinggi"


# ---------------------------------------------------------------------------
# 4. Forward Chaining Engine
# ---------------------------------------------------------------------------

def run_forward_chaining(facts: InputFacts) -> Recommendation:
    """
    Menjalankan mesin forward chaining untuk menghasilkan rekomendasi.

    Algoritma:
      1. Inisialisasi basis fakta dari InputFacts.
      2. Jalankan tiap aturan → jika kondisi terpenuhi, tambahkan fakta baru.
      3. Ulangi sampai tidak ada fakta baru yang bisa ditambahkan (closure).

    Parameters
    ----------
    facts : InputFacts – fakta awal dari pengguna

    Returns
    -------
    Recommendation – kesimpulan sistem pakar
    """
    rec = Recommendation()
    label = _score_label(facts.financial_score)

    # -----------------------------------------------------------------------
    # Phase 1: Inferensi Tipe Rumah
    # -----------------------------------------------------------------------
    for score_lbl, max_children, house_type in HOUSE_TYPE_RULES:
        if label == score_lbl and facts.children_count <= max_children:
            rec.house_type = house_type
            rec.rationale.append(
                f"Kemampuan finansial Anda dinilai \u201c{label}\u201d "
                f"dengan {facts.children_count} anak. "
                f"Maka sistem merekomendasikan: {house_type}."
            )
            break   # Ambil rule pertama yang cocok (specificity ordering)

    if rec.house_type is None:
        rec.house_type = "Tidak dapat ditentukan"
        rec.rationale.append("Tidak ada aturan yang cocok untuk menentukan tipe rumah.")

    # -----------------------------------------------------------------------
    # Phase 2: Inferensi Metode Pembayaran
    # -----------------------------------------------------------------------
    purpose = facts.purchase_purpose.lower()
    purpose_label = "Investasi" if purpose == "investment" else "Hunian"
    for salary_min, rule_purpose, method in PAYMENT_RULES:
        if facts.salary >= salary_min and purpose == rule_purpose:
            rec.payment_method = method
            salary_min_fmt = f"{salary_min:,.0f}".replace(",", ".")
            rec.rationale.append(
                f"Tujuan pembelian Anda adalah {purpose_label}. "
                f"Dengan gaji di atas Rp {salary_min_fmt}/bulan, "
                f"cara pembayaran yang paling sesuai: {method}."
            )
            break

    if rec.payment_method is None:
        rec.payment_method = "Konsultasikan ke Bank"
        rec.rationale.append("Tidak ada aturan pembayaran yang cocok. Silakan konsultasikan ke bank.")

    # -----------------------------------------------------------------------
    # Phase 3: Prediksi Harga 5 Tahun (Investment Projection)
    #          FV = PV x (1 + i)^n   |  n = 5 tahun
    # -----------------------------------------------------------------------
    growth_rate = GROWTH_RATES.get(purpose, 0.05)
    rec.growth_rate  = growth_rate
    rec.future_value = facts.house_price * ((1 + growth_rate) ** 5)
    profit = rec.future_value - facts.house_price

    pv_fmt = f"{facts.house_price:,.0f}".replace(",", ".")
    fv_fmt = f"{rec.future_value:,.0f}".replace(",", ".")
    pr_fmt = f"{profit:,.0f}".replace(",", ".")

    rec.rationale.append(
        f"Rumah seharga Rp {pv_fmt} untuk tujuan {purpose_label} "
        f"diperkirakan tumbuh {growth_rate * 100:.0f}% per tahun. "
        f"Dalam 5 tahun nilainya menjadi Rp {fv_fmt}, "
        f"dengan estimasi keuntungan Rp {pr_fmt}."
    )

    return rec
