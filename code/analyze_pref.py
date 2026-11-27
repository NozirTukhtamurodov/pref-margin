"""Маржа правдоподобия и переставленные метки предпочтений: разделы A–F плана plan/ANALYSIS_PLAN.md.

Вход (только чтение): сохранённые оценки (data/preference_scores/*.jsonl, preference_pair_ids.csv; архив
Zenodo 10.5281/zenodo.23726966), отчёты для сверки (reference/) и выборка UltraFeedback gap > 0 (extra/).
Ничего не переоценивается: перестановка
ответов меняет только знак маржи и разности длин, поэтому все перестановки моделируются по сохранённым числам.
Выход: results/*.csv, environment.txt. Только CPU. Запуск из корня репозитория:
    python code/analyze_pref.py
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import csv  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
from scipy.stats import kendalltau, rankdata  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.dirname(HERE)
SCO = os.environ.get("PREF_SCORES", os.path.join(ART, "data", "preference_scores"))
REP = os.path.join(ART, "reference")
EXTRA = os.path.join(ART, "extra")
OUT = os.path.join(ART, "results")
os.makedirs(OUT, exist_ok=True)

B, SEED, R_SWEEP = 3000, 1337, 200
RHOS = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50)
LEN_MAX_REL = 0.25
M = "margin = T-F  [1 dof]"
MAIN = {  # выборка: (файл оценок, имя в preference_pair_ids.csv, отчёт NS-DOF)
    "orca": ("ns_logprob_orca_big.jsonl", "orca_big", "rep_orca_big.json"),
    "uf_gap4": ("ns_logprob_ultrafeedback_gap4big.jsonl", "uf_gap4big", "rep_ultrafeedback_gap4big.json"),
    "uf_gap2": ("ns_logprob_ultrafeedback_gap2big.jsonl", "uf_gap2big", "rep_ultrafeedback_gap2big.json"),
    "hh": ("ns_logprob_hh_rlhf_big.jsonl", "hh_big", "rep_hh_rlhf_big.json"),
}
SCORERS = {  # выборка: {оценщик: (файл, отчёт)}
    "orca_487": {"qwen1.5b": ("ns_logprob.jsonl", "ns_logprob_report.json"),
                 "qwen0.5b": ("ns_logprob_orca__qwen05.jsonl", "rep_orca__qwen05.json"),
                 "smollm1.7b": ("ns_logprob_orca__smol17.jsonl", "rep_orca__smol17.json")},
    "uf_gap4_2000": {"qwen1.5b": ("ns_logprob_ultrafeedback_gap4.jsonl", "ns_logprob_report_uf_gap4.json"),
                     "qwen0.5b": ("ns_logprob_ultrafeedback_gap4__qwen05.jsonl",
                                  "rep_ultrafeedback_gap4__qwen05.json"),
                     "smollm1.7b": ("ns_logprob_ultrafeedback_gap4__smol17.jsonl",
                                    "rep_ultrafeedback_gap4__smol17.json")},
}
GAP_BINS = [(2.0, 2.5), (2.5, 3.5), (3.5, 4.5), (4.5, 5.5), (5.5, 6.5), (6.5, 99.0)]
SHP_BINS = [(1.0, 1.5), (1.5, 3.0), (3.0, 5.0), (5.0, 1e9)]


# ---------- данные ----------
class Pairs:
    """Массивы по парам: z (переставлена), T, F (средний логарифм правдоподобия на токен показанных chosen /
    rejected), энтропии, длины в символах, число токенов; m0, d0 — маржа и разность длин в исходной ориентации."""

    def __init__(self, rows, meta=None):
        self.ids = np.array([r["id"] for r in rows])
        self.z = np.array([bool(r["corrupt"]) for r in rows], int)
        self.T = np.array([r["chosen"]["mean_lp"] for r in rows])
        self.F = np.array([r["rejected"]["mean_lp"] for r in rows])
        self.ec = np.array([r["chosen"]["mean_ent"] for r in rows])
        self.er = np.array([r["rejected"]["mean_ent"] for r in rows])
        self.lc = np.array([r["len_chosen"] for r in rows], float)
        self.lr = np.array([r["len_rejected"] for r in rows], float)
        self.nc = np.array([r["chosen"]["n_tok"] for r in rows])
        self.nr = np.array([r["rejected"]["n_tok"] for r in rows])
        self.m = self.T - self.F
        self.d = self.lc - self.lr
        sgn = 1 - 2 * self.z
        self.m0, self.d0 = sgn * self.m, sgn * self.d
        self.filt = np.abs(self.d) / np.maximum(np.maximum(self.lc, self.lr), 1) <= LEN_MAX_REL
        self.meta = np.array([meta.get(i, np.nan) for i in self.ids]) if meta is not None else None

    def sub(self, mask):
        p = Pairs.__new__(Pairs)
        for k, v in self.__dict__.items():
            setattr(p, k, v[mask] if isinstance(v, np.ndarray) else v)
        return p


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def pair_meta(sample, col):
    out = {}
    with open(os.path.join(SCO, "preference_pair_ids.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["sample"] == sample and r[col] != "":
                out[r["pair_id"]] = float(r[col])
    return out


def load_rep(name):
    for d in (REP, EXTRA):
        p = os.path.join(d, name)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError(name)


# ---------- статистики ----------
def auc(y, s):
    """AUC Манна–Уитни со средними рангами для связок."""
    y = np.asarray(y, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def a_hat(a):
    """U-статистика P(M_i + M_j > 0) + ½ P(M_i + M_j = 0) по всем неупорядоченным парам i ≠ j."""
    a = np.sort(np.asarray(a, float))
    n = len(a)
    if n < 2:
        return np.nan
    hi = np.searchsorted(a, -a, "right")
    lo = np.searchsorted(a, -a, "left")
    gt = (n - hi).sum() - int((a > 0).sum())
    eq = (hi - lo).sum() - int((a == 0).sum())
    return float((gt / 2 + eq / 4) / (n * (n - 1) / 2))


def oof(X, y, seed=0):
    """Как в NS-DOF: стандартизация + L2-логистическая регрессия (C = 1), стратифицированные 5 фолдов."""
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]


def ci(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(lo), float(hi)


def p_two(d, null=0.0):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    return float(min(1.0, 2 * min(np.mean(d <= null), np.mean(d >= null))))


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = np.empty(n)
    run = 1.0
    for k in range(n - 1, -1, -1):
        run = min(run, p[o[k]] * n / (k + 1))
        q[o[k]] = run
    return q


def boot_idx(n, rng):
    return rng.integers(0, n, n)


# ---------- разделы ----------
def section_a(P, sample, scorer, rep, rows):
    """Пересчёт AUC детектора NS-DOF и сравнение с сохранённым отчётом."""
    for cond, key in (("none", "all"), ("filter", "length_balanced"), ("covariate", "length_covariate")):
        if key not in rep or not rep[key]:
            continue
        Q = P.sub(P.filt) if cond == "filter" else P
        X = Q.m.reshape(-1, 1)
        if cond == "covariate":
            X = np.c_[X, Q.d, np.abs(Q.d)]
        lr = auc(Q.z, oof(X, Q.z))
        rows.append(dict(sample=sample, scorer=scorer, cond=cond, n=len(Q.z), what="margin, logistic OOF",
                         recomputed=lr, stored=rep[key][M], diff=lr - rep[key][M]))
        rows.append(dict(sample=sample, scorer=scorer, cond=cond, n=len(Q.z), what="raw length difference",
                         recomputed=auc(Q.z, Q.d), stored=rep[key]["length_leak"],
                         diff=auc(Q.z, Q.d) - rep[key]["length_leak"]))
        if cond == "covariate":
            L = oof(np.c_[Q.d, np.abs(Q.d)], Q.z)
            st = rep[key]["только длина [справ.]"]
            rows.append(dict(sample=sample, scorer=scorer, cond=cond, n=len(Q.z), what="length only, logistic OOF",
                             recomputed=auc(Q.z, L), stored=st, diff=auc(Q.z, L) - st))
        if cond != "covariate":
            raw = auc(Q.z, -Q.m)
            rows.append(dict(sample=sample, scorer=scorer, cond=cond, n=len(Q.z), what="margin, raw rank (vs OOF)",
                             recomputed=raw, stored=lr, diff=raw - lr))


def theory_row(Q, sample, cond):
    q = float(np.mean(Q.m0 > 0) + 0.5 * np.mean(Q.m0 == 0))
    ql = float(np.mean(Q.d0 > 0) + 0.5 * np.mean(Q.d0 == 0))
    return dict(sample=sample, cond=cond, n=len(Q.z), n_swapped=int(Q.z.sum()), auc_obs=auc(Q.z, -Q.m),
                A_hat=a_hat(Q.m0), q=q, bound_lo=q * q, bound_hi=1 - (1 - q) ** 2,
                len_auc_obs=auc(Q.z, -Q.d), len_A_hat=a_hat(Q.d0), len_q=ql)


def sweep(Q, sample, cond, rows, rng):
    """Новые случайные перестановки при доле ρ: маржа и разность длин меняют знак, переоценка не нужна."""
    n = len(Q.z)
    for sig, base in (("margin", Q.m0), ("length", Q.d0)):
        for rho in RHOS:
            k = round(rho * n)
            v = []
            for _ in range(R_SWEEP):
                z = np.zeros(n, bool)
                z[rng.choice(n, k, replace=False)] = True
                v.append(auc(z, -np.where(z, -base, base)))
            lo, hi = np.percentile(v, [2.5, 97.5])
            rows.append(dict(sample=sample, cond=cond, signal=sig, rho=rho, n=n, mean=float(np.mean(v)),
                             q025=float(lo), q975=float(hi)))


def bin_rows(Q, sample, cond, bins, label, out, keep):
    """Разделы C: AUC, Â, q по корзинам силы метки; бутстреп внутри корзины."""
    for lo_, hi_ in bins:
        mk = (Q.meta >= lo_) & (Q.meta < hi_)
        S = Q.sub(mk)
        if len(S.z) < 50:
            continue
        rng_b = np.random.default_rng(SEED)
        ao, aa = [], []
        for _ in range(B):
            i = boot_idx(len(S.z), rng_b)
            ao.append(auc(S.z[i], -S.m[i]))
            aa.append(a_hat(S.m0[i]))
        keep[(sample, cond, lo_)] = np.array(aa)
        r = theory_row(S, sample, cond)
        r.update(bin_lo=lo_, bin_hi=hi_, label=label, auc_lo=ci(ao)[0], auc_hi=ci(ao)[1], A_lo=ci(aa)[0],
                 A_hi=ci(aa)[1])
        out.append(r)


def contrast(name, family, a, b, point, out):
    d = a - b
    lo, hi = ci(d)
    out.append(dict(family=family, contrast=name, delta=point, boot_mean=float(np.nanmean(d)), lo=lo, hi=hi,
                    p_two=p_two(d)))


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    A_rows, TH, SW, BINS, CON, SC, SYM, BL = [], [], [], [], [], [], [], []
    keep = {}
    data = {}
    for s, (f, pid, rep) in MAIN.items():
        gap = pair_meta(pid, "score_gap") if s.startswith("uf") else None
        data[s] = Pairs(read_jsonl(os.path.join(SCO, f)), gap)
        section_a(data[s], s, "qwen1.5b", load_rep(rep), A_rows)
        print(f"  {s}: пар {len(data[s].z)}, переставлено {int(data[s].z.sum())}", flush=True)
    data["shp"] = Pairs(read_jsonl(os.path.join(SCO, "ns_logprob_shp.jsonl")), pair_meta("shp", "score_ratio"))
    data["uf_gap0"] = Pairs(read_jsonl(os.path.join(EXTRA, "ns_logprob_ultrafeedback.jsonl")))
    section_a(data["uf_gap0"], "uf_gap0", "qwen1.5b", load_rep("ns_logprob_report_ultrafeedback.json"), A_rows)

    # SHP: сверка с корзинами NS-DOF (фильтр по длине, логистическая регрессия на марже)
    shp_rep = load_rep("rep_shp_natural.json")
    Qf = data["shp"].sub(data["shp"].filt)
    for lo_, hi_ in [(1.0, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, 5.0), (5.0, 1e9)]:
        S = Qf.sub((Qf.meta >= lo_) & (Qf.meta < hi_))
        v = auc(S.z, oof(S.m.reshape(-1, 1), S.z))
        st = shp_rep[f"a::{lo_}"]["margin = T-F   [1 dof]"]
        A_rows.append(dict(sample=f"shp ratio [{lo_}, {hi_})", scorer="qwen1.5b", cond="filter", n=len(S.z),
                           what="margin, logistic OOF", recomputed=v, stored=st, diff=v - st))

    # E и A для трёх оценщиков
    sc_data = {}
    for s, d in SCORERS.items():
        for sc, (f, rep) in d.items():
            sc_data[(s, sc)] = Pairs(read_jsonl(os.path.join(SCO, f)))
            section_a(sc_data[(s, sc)], s, sc, load_rep(rep), A_rows)
    print(f"раздел A: {len(A_rows)} сверок, {time.time() - t0:.0f} с", flush=True)

    # B: теория на основных выборках
    for s in ("orca", "uf_gap4", "uf_gap2", "hh", "shp", "uf_gap0"):
        for cond in ("none", "filter"):
            Q = data[s].sub(data[s].filt) if cond == "filter" else data[s]
            TH.append(theory_row(Q, s, cond))
            if s != "uf_gap0":
                sweep(Q, s, cond, SW, rng)
    print(f"раздел B: {time.time() - t0:.0f} с", flush=True)

    # C: сила метки внутри источника
    for s, bins in (("uf_gap2", GAP_BINS), ("uf_gap4", GAP_BINS[2:]), ("shp", SHP_BINS)):
        for cond in ("none", "filter"):
            Q = data[s].sub(data[s].filt) if cond == "filter" else data[s]
            bin_rows(Q, s, cond, bins, "vote ratio" if s == "shp" else "rating gap", BINS, keep)
    point = {(r["sample"], r["cond"], r["bin_lo"]): r["A_hat"] for r in BINS}
    for s, cond, hi_b, lo_b, fam in (("uf_gap2", "none", 5.5, 2.0, "H1"), ("uf_gap2", "filter", 5.5, 2.0, "C"),
                                     ("uf_gap4", "none", 6.5, 3.5, "C"), ("uf_gap4", "filter", 6.5, 3.5, "C"),
                                     ("shp", "none", 5.0, 1.0, "C"), ("shp", "filter", 5.0, 1.0, "C")):
        if s == "uf_gap2":  # корзина «gap ≥ 5.5» = объединение [5.5, 6.5) и [6.5, ∞) по плану
            Q = data[s].sub(data[s].filt) if cond == "filter" else data[s]
            S = Q.sub(Q.meta >= 5.5)
            rb = np.random.default_rng(SEED)
            hi_v = np.array([a_hat(S.m0[boot_idx(len(S.z), rb)]) for _ in range(B)])
            pt_hi = a_hat(S.m0)
        else:
            hi_v, pt_hi = keep[(s, cond, hi_b)], point[(s, cond, hi_b)]
        contrast(f"{s} {cond}: A_hat(top) - A_hat(bottom)", fam, hi_v, keep[(s, cond, lo_b)],
                 pt_hi - point[(s, cond, lo_b)], CON)
    tau = []
    for s in ("uf_gap2", "uf_gap4", "shp"):
        for cond in ("none", "filter"):
            v = [r["A_hat"] for r in BINS if r["sample"] == s and r["cond"] == cond]
            t, p = kendalltau(range(len(v)), v)
            tau.append(dict(sample=s, cond=cond, bins=len(v), kendall_tau=float(t), p=float(p)))
    print(f"раздел C: {time.time() - t0:.0f} с", flush=True)

    # D: вклад маржи сверх длины
    for s in ("orca", "uf_gap4", "uf_gap2", "hh", "shp"):
        Q = data[s]
        L = oof(np.c_[Q.d, np.abs(Q.d)], Q.z)
        ML = oof(np.c_[Q.m, Q.d, np.abs(Q.d)], Q.z)
        rb = np.random.default_rng(SEED)
        dd = []
        for _ in range(B):
            i = boot_idx(len(Q.z), rb)
            dd.append(auc(Q.z[i], ML[i]) - auc(Q.z[i], L[i]))
        g = auc(Q.z, ML) - auc(Q.z, L)
        BL.append(dict(sample=s, n=len(Q.z), auc_length=auc(Q.z, L), auc_length_margin=auc(Q.z, ML), gain=g,
                       lo=ci(dd)[0], hi=ci(dd)[1], p_two=p_two(dd)))
        CON.append(dict(family="D", contrast=f"{s}: (m, d, |d|) - (d, |d|)", delta=g, boot_mean=float(np.mean(dd)),
                        lo=ci(dd)[0], hi=ci(dd)[1], p_two=p_two(dd)))
    print(f"раздел D: {time.time() - t0:.0f} с", flush=True)

    # E: оценщики на общих парах
    for s, d in SCORERS.items():
        common = set.intersection(*[set(sc_data[(s, sc)].ids) for sc in d])
        P = {}
        for sc in d:
            X = sc_data[(s, sc)]
            o = np.argsort(X.ids)
            X = X.sub(o)
            P[sc] = X.sub(np.isin(X.ids, sorted(common)))
        ref = P["qwen1.5b"]
        assert all((P[sc].ids == ref.ids).all() and (P[sc].z == ref.z).all() for sc in d)
        for cond in ("none", "filter"):
            mk = ref.filt if cond == "filter" else np.ones(len(ref.z), bool)
            for sc in d:
                Q = P[sc].sub(mk)
                SC.append(dict(sample=s, scorer=sc, cond=cond, n=len(Q.z), auc_obs=auc(Q.z, -Q.m), A_hat=a_hat(Q.m0),
                               q=float(np.mean(Q.m0 > 0))))
            names = list(d)
            for a_i in range(3):
                for b_i in range(a_i + 1, 3):
                    a_, b_ = P[names[a_i]].sub(mk), P[names[b_i]].sub(mk)
                    rb = np.random.default_rng(SEED)
                    dd = []
                    for _ in range(B):
                        i = boot_idx(len(a_.z), rb)
                        dd.append(auc(a_.z[i], -a_.m[i]) - auc(a_.z[i], -b_.m[i]))
                    CON.append(dict(family="E", contrast=f"{s} {cond}: {names[a_i]} - {names[b_i]}",
                                    delta=auc(a_.z, -a_.m) - auc(b_.z, -b_.m), boot_mean=float(np.mean(dd)),
                                    lo=ci(dd)[0], hi=ci(dd)[1], p_two=p_two(dd)))
    print(f"раздел E: {time.time() - t0:.0f} с", flush=True)

    # F: симметричные оценки
    def sym_row(Q, sample, name, sc):
        rb = np.random.default_rng(SEED)
        v = [auc(Q.z[i], sc[i]) for i in (boot_idx(len(Q.z), rb) for _ in range(B))]
        SYM.append(dict(sample=sample, score=name, n=len(Q.z), auc=auc(Q.z, sc), lo=ci(v)[0], hi=ci(v)[1],
                        p_two=p_two(v, 0.5)))

    for s in ("orca", "uf_gap4", "uf_gap2", "hh"):
        Q = data[s]
        for name, sc in (("|m|", np.abs(Q.m)), ("T + F", Q.T + Q.F), ("mean entropy", (Q.ec + Q.er) / 2),
                         ("|d|", np.abs(Q.d))):
            sym_row(Q, s, name, sc)
    D = data["uf_gap4"].sub(np.arange(len(data["uf_gap4"].z)) < 2000)  # обучающие пары DPO (порядок файла)

    def rank_map(x):
        r = rankdata(x, method="ordinal") - 1
        return 1 - 0.9 * (1 - r / (len(x) - 1))

    zs = lambda x: (x - x.mean()) / x.std()  # noqa: E731
    ent = (D.ec + D.er) / 2
    sym_row(D, "uf_gap4 first 2000 (DPO)", "weight rank(|m|)", rank_map(np.abs(D.m)))
    sym_row(D, "uf_gap4 first 2000 (DPO)", "weight rank(z|m| - z(entropy))", rank_map(zs(np.abs(D.m)) - zs(ent)))
    SYM.append(dict(sample="uf_gap4 first 2000 (DPO)", score="signed margin -m (reference)", n=len(D.z),
                    auc=auc(D.z, -D.m), lo=np.nan, hi=np.nan, p_two=np.nan))
    print(f"раздел F: {time.time() - t0:.0f} с", flush=True)

    q = bh([r["p_two"] for r in CON if r["family"] != "H1"])
    it = iter(q)
    for r in CON:
        r["q_bh"] = r["p_two"] if r["family"] == "H1" else next(it)
    sym_idx = [i for i, r in enumerate(SYM) if np.isfinite(r["p_two"])]
    qs = bh([SYM[i]["p_two"] for i in sym_idx])
    for i, qq in zip(sym_idx, qs, strict=True):
        SYM[i]["q_bh"] = qq

    def dump(name, rows):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
            w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.3e}" if k == "diff" else f"{v:.6f}") if isinstance(v, float) else v
                            for k, v in r.items()})

    dump("check_A.csv", A_rows)
    dump("theory.csv", TH)
    dump("sweep.csv", SW)
    dump("bins.csv", BINS)
    dump("kendall.csv", tau)
    dump("contrasts.csv", CON)
    dump("beyond_length.csv", BL)
    dump("scorers.csv", SC)
    dump("symmetric.csv", SYM)
    with open(os.path.join(OUT, "environment.txt"), "w", encoding="utf-8") as f:
        f.write(f"python {sys.version.split()[0]}\nnumpy {np.__version__}\nscipy {scipy.__version__}\n"
                f"sklearn {sklearn.__version__}\nplatform {platform.platform()}\nOMP/MKL/OPENBLAS_NUM_THREADS=1\n"
                f"B={B} seed={SEED} R_sweep={R_SWEEP}\nwall_s {time.time() - t0:.0f}\n")
    bad = [r for r in A_rows if r["what"] != "margin, raw rank (vs OOF)" and abs(r["diff"]) > 1e-6]
    print(f"проверка A: {len(A_rows)} строк, расхождений > 1e-6: {len(bad)}")
    for r in bad:
        print("   ", r["sample"], r["scorer"], r["cond"], r["what"], f"{r['diff']:+.2e}")
    print(f"готово за {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()
