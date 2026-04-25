"""
app.py
======
Aplikasi Flask utama untuk GriyaSmart – Sistem Rekomendasi Rumah Cerdas.

Routes:
  GET  /         → Tampilkan form input (index.html)
  POST /analyze  → Proses input, jalankan fuzzy + expert system,
                   redirect ke result.html
"""

from flask import Flask, render_template, request, session, redirect, url_for
from fuzzy_logic import calculate_financial_score, get_score_label
from expert_system import InputFacts, run_forward_chaining

app = Flask(__name__)
app.secret_key = "griyasmart-secret-key-2024"   # diperlukan untuk session


# ---------------------------------------------------------------------------
# Helper – Format angka ke gaya IDR Indonesia (titik sebagai pemisah ribuan)
# Contoh: 8000000 → "8.000.000"
# ---------------------------------------------------------------------------
def fmt_idr(value: float) -> str:
    """Mengembalikan string angka dengan titik sebagai pemisah ribuan."""
    return f"{value:,.0f}".replace(",", ".")


# ---------------------------------------------------------------------------
# Route: Halaman Utama – Form Input
# ---------------------------------------------------------------------------
@app.route("/", methods=["GET"])
def index():
    """Menampilkan halaman utama dengan form input pengguna."""
    return render_template("index.html")


# ---------------------------------------------------------------------------
# Route: Proses Analisis
# ---------------------------------------------------------------------------
@app.route("/analyze", methods=["POST"])
def analyze():
    """
    Menerima data form, menjalankan fuzzy logic dan expert system,
    lalu meneruskan hasil ke halaman result.
    """
    # ------------------------------------------------------------------
    # 1. Ambil & validasi input form
    # ------------------------------------------------------------------
    try:
        salary         = float(request.form.get("salary", 0))
        children_count = int(request.form.get("children_count", 0))
        purchase_purpose = request.form.get("purchase_purpose", "residential")
        house_price    = float(request.form.get("house_price", 0))
    except (ValueError, TypeError):
        return render_template(
            "index.html",
            error="Input tidak valid. Pastikan semua kolom diisi dengan benar."
        )

    # Validasi rentang
    if not (0 <= salary <= 50_000_000):
        return render_template(
            "index.html",
            error="Gaji harus berada di rentang 0 – 50.000.000 IDR."
        )
    if not (0 <= children_count <= 5):
        return render_template(
            "index.html",
            error="Jumlah anak harus berada di rentang 0 – 5."
        )
    if house_price <= 0:
        return render_template(
            "index.html",
            error="Harga rumah harus lebih dari 0."
        )

    # ------------------------------------------------------------------
    # 2. Modul Fuzzy Logic → Financial Capability Score
    # ------------------------------------------------------------------
    financial_score = calculate_financial_score(salary, children_count)
    score_label     = get_score_label(financial_score)

    # ------------------------------------------------------------------
    # 3. Modul Sistem Pakar → Rekomendasi
    # ------------------------------------------------------------------
    facts = InputFacts(
        salary           = salary,
        children_count   = children_count,
        purchase_purpose = purchase_purpose,
        house_price      = house_price,
        financial_score  = financial_score,
    )
    recommendation = run_forward_chaining(facts)

    # ------------------------------------------------------------------
    # 4. Simpan ke session & redirect
    # ------------------------------------------------------------------
    profit = recommendation.future_value - house_price

    session["result"] = {
        # Input yang diformat
        "salary"           : salary,
        "salary_fmt"       : fmt_idr(salary),
        "children_count"   : children_count,
        "purchase_purpose" : purchase_purpose,
        "house_price"      : house_price,
        "house_price_fmt"  : fmt_idr(house_price),

        # Output fuzzy
        "financial_score"  : financial_score,
        "score_label"      : score_label,

        # Output expert system
        "house_type"       : recommendation.house_type,
        "payment_method"   : recommendation.payment_method,
        "growth_rate_pct"  : f"{recommendation.growth_rate * 100:.0f}",
        "future_value"     : recommendation.future_value,
        "future_value_fmt" : fmt_idr(recommendation.future_value),
        "profit"           : profit,
        "profit_fmt"       : fmt_idr(profit),
        "rationale"        : recommendation.rationale,
    }

    return redirect(url_for("result"))


# ---------------------------------------------------------------------------
# Route: Halaman Hasil
# ---------------------------------------------------------------------------
@app.route("/result")
def result():
    """Menampilkan hasil analisis dari session."""
    data = session.get("result")
    if not data:
        return redirect(url_for("index"))
    return render_template("result.html", data=data)


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True, port=5001)
