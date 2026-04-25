"""
fuzzy_logic.py
==============
Module Fuzzy Logic untuk GriyaSmart.

Menghitung "Financial Capability Score" (0-100) menggunakan:
- Input  : salary (gaji bulanan, 0–50 juta IDR)
           children_count (jumlah anak, 0–5)
- Output : financial_score (0–100)
- Metode : Mamdani Inference via scikit-fuzzy
"""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


# ---------------------------------------------------------------------------
# 1. Universe of Discourse
# ---------------------------------------------------------------------------
SALARY_MAX = 50_000_000          # 50 juta IDR
CHILDREN_MAX = 5

salary_universe   = np.linspace(0, SALARY_MAX, 1000)
children_universe = np.linspace(0, CHILDREN_MAX, 100)
score_universe    = np.linspace(0, 100, 1000)


# ---------------------------------------------------------------------------
# 2. Fuzzy Antecedents & Consequent
# ---------------------------------------------------------------------------
salary   = ctrl.Antecedent(salary_universe,   'salary')
children = ctrl.Antecedent(children_universe, 'children')
score    = ctrl.Consequent(score_universe,     'score')


# ---------------------------------------------------------------------------
# 3. Membership Functions – Salary (IDR)
#    Low    : 0 – 10 juta
#    Medium : 5 – 25 juta
#    High   : 15 – 50 juta
# ---------------------------------------------------------------------------
salary['Low']    = fuzz.trapmf(salary_universe,
                               [0, 0, 5_000_000, 10_000_000])
salary['Medium'] = fuzz.trimf(salary_universe,
                              [5_000_000, 15_000_000, 25_000_000])
salary['High']   = fuzz.trapmf(salary_universe,
                               [15_000_000, 25_000_000,
                                SALARY_MAX, SALARY_MAX])


# ---------------------------------------------------------------------------
# 4. Membership Functions – Children Count
#    Few  : 0 – 2
#    Many : 2 – 5
# ---------------------------------------------------------------------------
children['Few']  = fuzz.trapmf(children_universe, [0, 0, 1, 2])
children['Many'] = fuzz.trapmf(children_universe, [2, 3, 5, 5])


# ---------------------------------------------------------------------------
# 5. Membership Functions – Financial Score (0–100)
#    Low    : 0  – 35
#    Medium : 25 – 65
#    High   : 55 – 100
# ---------------------------------------------------------------------------
score['Low']    = fuzz.trapmf(score_universe, [0,  0,  20, 35])
score['Medium'] = fuzz.trimf(score_universe,  [25, 45, 65])
score['High']   = fuzz.trapmf(score_universe, [55, 70, 100, 100])


# ---------------------------------------------------------------------------
# 6. Fuzzy Rules (Mamdani)
# ---------------------------------------------------------------------------
rules = [
    # Gaji tinggi → skor tinggi, lepas dari jumlah anak
    ctrl.Rule(salary['High'] & children['Few'],  score['High']),
    ctrl.Rule(salary['High'] & children['Many'], score['Medium']),

    # Gaji menengah
    ctrl.Rule(salary['Medium'] & children['Few'],  score['Medium']),
    ctrl.Rule(salary['Medium'] & children['Many'], score['Low']),

    # Gaji rendah → skor rendah
    ctrl.Rule(salary['Low'] & children['Few'],  score['Low']),
    ctrl.Rule(salary['Low'] & children['Many'], score['Low']),
]


# ---------------------------------------------------------------------------
# 7. Control System & Simulation
# ---------------------------------------------------------------------------
financial_ctrl = ctrl.ControlSystem(rules)
financial_sim  = ctrl.ControlSystemSimulation(financial_ctrl)


# ---------------------------------------------------------------------------
# 8. Public API
# ---------------------------------------------------------------------------
def calculate_financial_score(salary_value: float,
                               children_count: int) -> float:
    """
    Menghitung Financial Capability Score menggunakan fuzzy Mamdani.

    Parameters
    ----------
    salary_value   : float – gaji bulanan dalam IDR (0–50_000_000)
    children_count : int   – jumlah anak (0–5)

    Returns
    -------
    float – skor kemampuan finansial (0–100)
    """
    # Clamp agar tidak keluar dari universe of discourse
    salary_value   = max(0.0, min(float(salary_value),   SALARY_MAX))
    children_count = max(0,   min(int(children_count),   CHILDREN_MAX))

    financial_sim.input['salary']   = salary_value
    financial_sim.input['children'] = children_count

    financial_sim.compute()

    raw_score = financial_sim.output['score']
    return round(float(raw_score), 2)


def get_score_label(score_value: float) -> str:
    """
    Mengembalikan label linguistik berdasarkan nilai skor.

    Parameters
    ----------
    score_value : float – skor (0–100)

    Returns
    -------
    str – 'Rendah', 'Sedang', atau 'Tinggi'
    """
    if score_value < 35:
        return "Rendah"
    elif score_value < 65:
        return "Sedang"
    else:
        return "Tinggi"
