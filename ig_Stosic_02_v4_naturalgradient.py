from __future__ import annotations

# IG = Information Geometry (informaciona geometrija) 

"""
inspiration / upgrade  <--->  inspiracija / nadogradnja


Dragan Stošić / dva rada LUCES / ESP32 osvetljenje: 

1. Empirijska IG: Fisher metric, Multi-Chart (kad signal padne prelaz chartova), Christoffel / Levi-Civita, Histerezis.
https://zenodo.org/records/20094759
(DOI 10.5281/zenodo.20094759) — Fisher, chartovi, Christoffel, histerezis.

2. Ceo experimentalni sloj (paper + data + PVS) — ovo je „journal-ready“ paket. 
isti Manifold + mikro-ekscitacija + Fisher-preconditioned kontrola (A/B −25% jitter) + PVS dokazi + senzorski CSV.
https://zenodo.org/records/20389804
(novija PDF verzija: https://zenodo.org/records/20393695)
Naslov: Excitation-Dependent Observability Geometry…
Sadrži: paper 15 str, 6 CSV (boot…), serial logovi, PVS dokazi, A/B Boot 291 (GEO −25% jitter).
"""


"""
Fisher metrika na porodici raspodela nad istorijom (npr. frekvencije / uslovne raspodele)
multi-chart kad „observabilnost“ padne (npr. drugačiji režim / era)
natural gradient (Fisher precondition) ako nešto optimizujem 
histerezis putanja kroz vreme
mikro-ekscitacija (loto ne možeš da „probudiš“ kao lampu); PVS dokazi.
"""



"""
natural gradient — Fisher-precondition skor/korak (kao GEO u paperu 2), ne samo g u težini.

ñ = p · (p_cond − p_glob) → next.

Euklidski skor s_i = p_cond_i − p_glob_i  (par-uslovna vs global)
Natural:  ñ_i = g^{ii} s_i = p_i · s_i     (precondition sa g_ii=1/p_i)

Ban y∈last. Jedna next. CSV ceo, seed=39.
"""



import csv
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

SEED = 39
FRONT_N = 39
FRONT_SELECT = 7
MIN_PAIR = 20
CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "loto7_4650_k56.csv"

np.random.seed(SEED)


def load_draws(csv_path: Path = CSV_PATH) -> np.ndarray:
    draws = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if len(row) < FRONT_SELECT:
                continue
            try:
                draw = sorted(int(x.strip()) for x in row[:FRONT_SELECT])
            except ValueError:
                continue
            if len(draw) == FRONT_SELECT and all(1 <= x <= FRONT_N for x in draw):
                if len(set(draw)) == FRONT_SELECT:
                    draws.append(draw)
    if not draws:
        raise ValueError(f"Nema validnih kola u {csv_path}")
    return np.array(draws, dtype=int)


def global_p(draws: np.ndarray) -> np.ndarray:
    cnt = Counter(draws.reshape(-1).tolist())
    n_slots = len(draws) * FRONT_SELECT
    return np.array([cnt.get(i, 0) / n_slots for i in range(1, FRONT_N + 1)], dtype=float)


def pair_transition_tables(draws: np.ndarray) -> tuple[dict, dict]:
    present = np.zeros((len(draws), FRONT_N), dtype=np.uint8)
    for i, d in enumerate(draws):
        for x in d.tolist():
            present[i, int(x) - 1] = 1
    pair_count: dict[tuple[int, int], int] = {}
    pair_next: dict[tuple[int, int], np.ndarray] = {}
    for t in range(len(draws) - 1):
        xs = np.where(present[t] == 1)[0]
        ys = np.where(present[t + 1] == 1)[0]
        for a, b in combinations(xs.tolist(), 2):
            key = (a, b) if a < b else (b, a)
            pair_count[key] = pair_count.get(key, 0) + 1
            if key not in pair_next:
                pair_next[key] = np.zeros(FRONT_N, dtype=np.float64)
            for yi in ys:
                pair_next[key][yi] += 1.0
    return pair_count, pair_next


def conditional_from_last_pairs(
    last: np.ndarray,
    pair_count: dict,
    pair_next: dict,
    min_pair: int = MIN_PAIR,
) -> np.ndarray:
    carriers = sorted(int(x) - 1 for x in last.tolist())
    masses = []
    for a, b in combinations(carriers, 2):
        key = (a, b)
        c = pair_count.get(key, 0)
        if c < min_pair:
            continue
        masses.append(pair_next[key] / float(c))
    if not masses:
        for a, b in combinations(carriers, 2):
            key = (a, b)
            c = pair_count.get(key, 0)
            if c <= 0:
                continue
            masses.append(pair_next[key] / float(c))
    if not masses:
        mass = np.ones(FRONT_N, dtype=np.float64)
    else:
        mass = np.mean(np.stack(masses, axis=0), axis=0)
    mass = mass + 1e-6
    return mass / mass.sum()


def natural_gradient(p_cond: np.ndarray, p_glob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    s = p_cond - p_glob  (euklid)
    ñ = g^{-1} s = p_cond * s   (natural, g_ii=1/p)
    """
    s = p_cond - p_glob
    nat = p_cond * s
    return s, nat


def number_scores(nat: np.ndarray, ban: set[int]) -> dict[int, float]:
    out = {}
    for i in range(FRONT_N):
        n = i + 1
        out[n] = -1e18 if n in ban else float(nat[i])
    return out


def _combo_fit(
    combo: list[int],
    score: dict[int, float],
    target_sum: float,
    pos_means: list[float],
    target_odd: float,
    ban: set[int],
) -> float:
    nums = sorted(combo)
    if any(x in ban for x in nums):
        return -1e18
    s = sum(score[x] for x in nums)
    s -= 0.08 * abs(sum(nums) - target_sum)
    s -= 0.04 * sum(abs(nums[i] - pos_means[i]) for i in range(FRONT_SELECT))
    odd = sum(1 for x in nums if x % 2)
    s -= 0.3 * abs(odd - target_odd)
    return s


def predict_next(draws: np.ndarray, score: dict[int, float], ban: set[int]) -> list[int]:
    ranked = sorted((n for n in score if n not in ban), key=lambda n: (-score[n], n))
    target_sum = float(draws.sum(axis=1).mean())
    pos_means = [float(draws[:, i].mean()) for i in range(FRONT_SELECT)]
    target_odd = float(np.mean([sum(1 for x in d if x % 2) for d in draws]))

    candidates = [sorted(ranked[:FRONT_SELECT])]
    for start in range(0, min(20, len(ranked) - FRONT_SELECT + 1)):
        candidates.append(sorted(ranked[start : start + FRONT_SELECT]))

    best, best_fit = None, -1e18
    for base in candidates:
        fit = _combo_fit(base, score, target_sum, pos_means, target_odd, ban)
        if fit > best_fit:
            best_fit, best = fit, list(base)
        for i in range(FRONT_SELECT):
            for repl in ranked[:30]:
                cand = sorted(set(base[:i] + base[i + 1 :] + [repl]))
                if len(cand) != FRONT_SELECT:
                    continue
                fit = _combo_fit(cand, score, target_sum, pos_means, target_odd, ban)
                if fit > best_fit:
                    best_fit, best = fit, cand
    return best if best is not None else sorted(ranked[:FRONT_SELECT])


def run_ig_02_v4(csv_path: Path = CSV_PATH) -> None:
    draws = load_draws(csv_path)
    last = draws[-1]
    ban = set(int(x) for x in last.tolist())
    p_glob = global_p(draws)
    pair_count, pair_next = pair_transition_tables(draws)
    p_cond = conditional_from_last_pairs(last, pair_count, pair_next)
    s_euclid, nat = natural_gradient(p_cond, p_glob)
    score = number_scores(nat, ban)

    print(f"CSV: {csv_path.name}")
    print(f"Kola: {len(draws)} | seed={SEED} | ig_02_v4 natural gradient")
    print(f"last: {last.tolist()}")
    print()

    print("=== Euclid vs natural ===")
    print(
        {
            "s_l2": round(float(np.linalg.norm(s_euclid)), 6),
            "nat_l2": round(float(np.linalg.norm(nat)), 6),
            "corr_s_nat": round(
                float(np.corrcoef(s_euclid, nat)[0, 1]), 4
            ),
        }
    )
    print()

    ranked_s = sorted(
        ((n, float(s_euclid[n - 1])) for n in range(1, FRONT_N + 1) if n not in ban),
        key=lambda t: (-t[1], t[0]),
    )
    ranked_n = sorted(
        ((n, float(nat[n - 1])) for n in range(1, FRONT_N + 1) if n not in ban),
        key=lambda t: (-t[1], t[0]),
    )
    print("=== top10 Euclid s ===")
    print([(n, round(v, 6)) for n, v in ranked_s[:10]])
    print("=== top10 natural ñ = p·s ===")
    print([(n, round(v, 6)) for n, v in ranked_n[:10]])
    print()

    combo = predict_next(draws, score, ban)
    print("=== next (ig_02_v4 natural gradient) ===")
    print("next:", combo)
    print("overlap last:", sorted(set(combo) & ban))


if __name__ == "__main__":
    run_ig_02_v4()



"""
CSV: loto7_4650_k56.csv
Kola: 4650 | seed=39 | ig_02_v4 natural gradient
last: [4, 5, 6, 11, 12, 18, 28]

=== Euclid vs natural ===
{'s_l2': 0.00974, 'nat_l2': 0.000253, 'corr_s_nat': 0.9969}

=== top10 Euclid s ===
[(26, 0.003262), (30, 0.002233), (23, 0.002014), (35, 0.00188), (21, 0.001772), (38, 0.001737), (8, 0.001693), (32, 0.001401), (27, 0.000943), (1, 0.00092)]
=== top10 natural ñ = p·s ===
[(26, 9.8e-05), (23, 6e-05), (30, 5.9e-05), (35, 5.2e-05), (8, 5e-05), (21, 4.8e-05), (38, 4.8e-05), (32, 3.9e-05), (27, 2.4e-05), (1, 2.3e-05)]

=== next (ig_02_v4 natural gradient) ===
next: [9, 10, 15, 16, 25, 29, 36]
overlap last: []
"""
