"""Forex pairs trading: Engle-Granger + HMM regimes + Random Forest filter.

python pairs_backtest.py --a EURUSD_M15.csv --b GBPUSD_M15.csv
python pairs_backtest.py --demo        (synthetic data, code check only)
Each CSV needs a header with a time column and a Close column.
"""
import argparse, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# All parameters are fixed in advance. Do not tune them on the test period.
TRAIN_FRAC, Z_WIN = 0.60, 96
ENTRY, EXIT, STOP, MAX_HOLD = 2.0, 0.5, 3.5, 96
ML_THRESHOLD, SEED = 0.50, 42


def load(path):
    df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [c.strip().lower() for c in df.columns]
    tcol = next(c for c in df.columns if "time" in c or "date" in c)
    raw = df[tcol].astype(str)
    dayfirst = bool(raw.str.match(r"\d{2}\.\d{2}\.\d{4}").iloc[0])
    s = pd.Series(pd.to_numeric(df["close"], errors="coerce").values,
                  index=pd.to_datetime(raw, dayfirst=dayfirst))
    s = s[~s.index.duplicated()].sort_index().dropna()
    s = s[s > 0]
    return s[~(np.log(s).diff().abs() > 0.05)]   # drop bad ticks, no forward fill


def demo_data(n=30000):
    rng = np.random.default_rng(SEED)
    idx = pd.date_range("2023-01-02", periods=int(n * 1.5), freq="15min")
    idx = idx[idx.dayofweek < 5][:n]
    common = np.cumsum(rng.normal(0, 4e-4, n))
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = 0.98 * e[i-1] + rng.normal(0, 2.5e-4)
    return (pd.Series(1.27 * np.exp(0.8 * common + e), idx),
            pd.Series(1.10 * np.exp(common), idx))


def adf_t(x, max_lag=12):
    """ADF t-statistic on regression residuals, lag chosen by AIC."""
    d = np.diff(x)
    best = None
    for p in range(max_lag + 1):
        y = d[max_lag:]
        X = np.column_stack([x[max_lag:-1]] + [d[max_lag-k:-k] for k in range(1, p+1)])
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        r = y - X @ b
        aic = len(y) * np.log(r @ r / len(y)) + 2 * X.shape[1]
        se = np.sqrt(r @ r / (len(y) - X.shape[1]) * np.linalg.pinv(X.T @ X)[0, 0])
        if best is None or aic < best[0]:
            best = (aic, b[0] / se)
    return best[1]


def engle_granger(a, b):
    X = np.column_stack([np.ones(len(b)), np.log(b)])
    coef = np.linalg.lstsq(X, np.log(a), rcond=None)[0]
    return coef[0], coef[1], adf_t(np.log(a).values - X @ coef)


class HMM:
    """Diagonal Gaussian HMM (Baum-Welch). predict() is filtered: no future data."""
    def __init__(self, k=3, iters=40):
        self.k, self.iters = k, iters

    def _emit(self, X):
        ll = np.stack([-0.5 * (((X-m)**2)/v + np.log(2*np.pi*v)).sum(1)
                       for m, v in zip(self.mu, self.var)], 1)
        return np.exp(np.maximum(ll - ll.max(1, keepdims=True), -300))

    def _forward(self, B):
        al, c = np.empty_like(B), np.empty(len(B))
        p = self.pi
        for t in range(len(B)):
            a = p * B[t]
            c[t] = a.sum()
            al[t] = a / c[t]
            p = al[t] @ self.A
        return al, c

    def fit(self, X):
        k = self.k
        order = np.argsort(np.abs(X).sum(1))
        self.mu = np.array([X[i].mean(0) for i in np.array_split(order, k)])
        self.var = np.array([X[i].var(0) + 1e-3 for i in np.array_split(order, k)])
        self.pi = np.ones(k) / k
        self.A = np.full((k, k), 0.02 / (k-1))
        np.fill_diagonal(self.A, 0.98)
        for _ in range(self.iters):
            B = self._emit(X)
            al, c = self._forward(B)
            be = np.ones_like(B)
            for t in range(len(B)-2, -1, -1):
                be[t] = self.A @ (B[t+1] * be[t+1]) / c[t+1]
            g = al * be
            g /= g.sum(1, keepdims=True)
            xi = self.A * (al[:-1].T @ (B[1:] * be[1:] / c[1:, None]))
            self.A = xi / xi.sum(1, keepdims=True)
            self.pi = g[0]
            w = g.sum(0)
            self.mu = (g.T @ X) / w[:, None]
            self.var = np.array([(g[:, j] @ (X-self.mu[j])**2) / w[j] for j in range(k)]) + 1e-3
        return self

    def predict(self, X):
        return self._forward(self._emit(X))[0]


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1/n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1/n, adjust=False).mean()
    return 100 * up / (up + dn)


def run(df, beta, pips, cost_pips, allow=None):
    """Signal on close of bar t, fill at close of bar t+1. 1x gross exposure."""
    z, pa, pb = df.z.values, df.a.values, df.b.values
    wa, wb = 1/(1+abs(beta)), beta/(1+abs(beta))
    pnl = np.zeros(len(df))
    trades, pos = [], None
    for t in range(1, len(df)-1):
        f = t + 1
        if pos:
            s, i = pos["side"], pos["fill"]
            units_a, units_b = s*wa/pa[i], -s*wb/pb[i]
            pnl[t] += units_a*(pa[t]-pa[t-1]) + units_b*(pb[t]-pb[t-1]) if t > i else 0
            sz = s * z[t]          # negative while the spread is stretched
            why = ("take_profit" if sz >= -EXIT else "stop_loss" if sz <= -STOP
                   else "time_stop" if t - i >= MAX_HOLD else None)
            if f == len(df)-1 and not why:
                why = "end_of_data"
            if why:
                pnl[f] += units_a*(pa[f]-pa[t]) + units_b*(pb[f]-pb[t]) - pos["cost"]/2
                gross = units_a*(pa[f]-pa[i]) + units_b*(pb[f]-pb[i])
                trades.append(dict(signal=pos["signal"], entry_time=df.index[i],
                                   exit_time=df.index[f], side=s, reason=why,
                                   gross=gross, cost=pos["cost"], net=gross-pos["cost"]))
                pos = None
        elif ENTRY <= abs(z[t]) < STOP and abs(z[t-1]) < ENTRY and f < len(df)-1:
            if allow is None or allow[t]:
                s = -1 if z[t] > 0 else 1
                # cost_pips = round trip per leg, weighted by leg notional
                cost = cost_pips * (wa*pips[0]/pa[f] + abs(wb)*pips[1]/pb[f])
                pos = dict(side=s, fill=f, signal=df.index[t], cost=cost)
                pnl[f] -= cost/2
    cols = ["signal", "entry_time", "exit_time", "side", "reason", "gross", "cost", "net"]
    return pd.Series(pnl, df.index), pd.DataFrame(trades, columns=cols)


def metrics(pnl, tr):
    daily = pnl.resample("D").sum()[lambda x: x.index.dayofweek < 5]
    eq = 1 + pnl.cumsum()
    peak = eq.cummax().clip(lower=1)
    sd = daily.std()
    return {"PnL (%)": 100*pnl.sum(), "Number of trades": len(tr),
            "Max drawdown (%)": 100*((peak-eq)/peak).max(),
            "Sharpe (annualised, rf=0)": np.sqrt(252)*daily.mean()/sd if sd > 0 else 0.0,
            "Win rate (%)": 100*(tr.net > 0).mean() if len(tr) else 0.0,
            "Profit factor": tr.net[tr.net > 0].sum() / -tr.net[tr.net < 0].sum()
                             if (tr.net < 0).any() else np.nan}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a"); ap.add_argument("--b"); ap.add_argument("--demo", action="store_true")
    ap.add_argument("--pip-a", type=float, default=0.0001)
    ap.add_argument("--pip-b", type=float, default=0.0001)
    ap.add_argument("--cost-pips", type=float, default=2.0,
                    help="round-trip spread + slippage per leg")
    ap.add_argument("--out", default="results")
    g = ap.parse_args()
    if not g.demo and not (g.a and g.b):
        ap.error("give --a and --b, or --demo")
    a, b = demo_data() if g.demo else (load(g.a), load(g.b))
    df = pd.concat([a, b], axis=1, join="inner").dropna()
    df.columns = ["a", "b"]
    os.makedirs(g.out, exist_ok=True)
    cut = int(len(df) * TRAIN_FRAC)
    train = df.iloc[:cut]

    alpha, beta, t15 = engle_granger(train.a, train.b)
    daily = train.resample("D").last().dropna()
    tday = engle_granger(daily.a, daily.b)[2] if len(daily) > 60 else np.nan
    corr = np.log(train).diff().corr().iloc[0, 1]

    spread = np.log(df.a) - alpha - beta*np.log(df.b)
    df["z"] = (spread - spread.rolling(Z_WIN).mean()) / spread.rolling(Z_WIN).std()
    ra, rb = np.log(df.a).diff(), np.log(df.b).diff()
    X = pd.DataFrame(index=df.index)
    X["absz"], X["dz4"] = df.z.abs(), df.z.diff(4) * np.sign(df.z)
    X["spread_vol"] = spread.diff().rolling(Z_WIN).std()
    X["vol_a"], X["vol_b"] = ra.rolling(96).std(), rb.rolling(96).std()
    X["mom_a"], X["rsi_a"] = np.log(df.a).diff(16), rsi(df.a)
    X["corr"] = ra.rolling(96).corr(rb)
    X["hour"], X["dow"] = df.index.hour, df.index.dayofweek

    H = pd.DataFrame({"ret": ra, "vol": X.vol_a, "mom": X.mom_a}).dropna()
    mean, std = H[H.index < df.index[cut]].mean(), H[H.index < df.index[cut]].std()
    Z = ((H - mean)/std).clip(-8, 8)
    hmm = HMM().fit(Z[Z.index < df.index[cut]].values)
    vol_state = int(np.argmax(hmm.mu[:, 1]))
    rest = [i for i in range(3) if i != vol_state]
    trend = max(rest, key=lambda i: abs(hmm.mu[i, 2]) + np.sqrt(hmm.var[i, 2]))
    ranging = [i for i in rest if i != trend][0]
    P = pd.DataFrame(hmm.predict(Z.values)[:, [ranging, trend, vol_state]], Z.index,
                     columns=["p_ranging", "p_trending", "p_volatile"])
    X = X.join(P)

    valid = df.z.notna() & X.notna().all(axis=1)
    df, X = df[valid], X[valid]
    split = train.index[-1]
    tr_df, te_df = df[df.index <= split], df[df.index > split]
    pips = (g.pip_a, g.pip_b)

    _, train_trades = run(tr_df, beta, pips, g.cost_pips)
    y = (train_trades.reason == "take_profit").astype(int)
    if len(train_trades) < 50 or y.nunique() < 2:
        raise SystemExit(f"Too few training trades for ML ({len(train_trades)}); use more data.")
    rf = RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=20,
                                random_state=SEED)
    rf.fit(X.loc[train_trades.signal], y)
    prob = rf.predict_proba(X.loc[te_df.index])[:, 1]

    res = {"Original": run(te_df, beta, pips, g.cost_pips),
           "ML-filtered": run(te_df, beta, pips, g.cost_pips, allow=prob >= ML_THRESHOLD)}
    table = pd.DataFrame({k: metrics(*v) for k, v in res.items()}).round(3)

    base = res["Original"][1]
    yt = (base.reason == "take_profit").astype(int)
    yp = (rf.predict_proba(X.loc[base.signal])[:, 1] >= ML_THRESHOLD).astype(int) if len(base) else []
    ml = {n: (f(yt, yp) if len(base) else np.nan) for n, f in [("Accuracy", accuracy_score)]}
    for n, f in [("Precision", precision_score), ("Recall", recall_score), ("F1", f1_score)]:
        ml[n] = f(yt, yp, zero_division=0) if len(base) else np.nan
    ml["Always-take-trade accuracy"] = yt.mean() if len(base) else np.nan

    tag = "SYNTHETIC DATA - NOT A RESULT: " if g.demo else ""
    for col, title, fname in [("pnl", "Cumulative net PnL (%)", "cumulative_pnl.png"),
                              ("dd", "Drawdown (%)", "drawdown.png")]:
        plt.figure(figsize=(11, 5))
        for name, (pnl, _) in res.items():
            eq = 1 + pnl.cumsum()
            v = 100*(eq-1) if col == "pnl" else -100*(1 - eq/eq.cummax().clip(lower=1))
            v = v.resample("D").last().dropna()
            plt.plot(v.index, v.values, label=name)
        plt.title(tag + title + " (test period)"); plt.ylabel("%")
        plt.legend(); plt.grid(alpha=0.3); plt.gcf().autofmt_xdate()
        plt.tight_layout(); plt.savefig(f"{g.out}/{fname}", dpi=150); plt.close()

    plt.figure(figsize=(11, 5))
    state = P.loc[df.index].values.argmax(1)
    for i, name in enumerate(["Ranging", "Trending", "Volatile"]):
        plt.scatter(df.index[state == i], df.a[state == i], s=1, label=name)
    plt.title(tag + "Pair A price by filtered HMM regime"); plt.legend(markerscale=5)
    plt.tight_layout(); plt.savefig(f"{g.out}/regimes.png", dpi=150); plt.close()

    for name, (_, tr) in res.items():
        tr.to_csv(f"{g.out}/trades_{name}.csv", index=False)
    table.to_csv(f"{g.out}/metrics.csv")
    report = f"""{tag}PAIRS TRADING REPORT
Train: {tr_df.index[0]} to {tr_df.index[-1]}
Test:  {te_df.index[0]} to {te_df.index[-1]}
Return correlation (train): {corr:.3f}
Hedge ratio (train): {beta:.4f}
Engle-Granger t-stat (train): 15-min {t15:.2f}, daily {tday:.2f}
Critical values: 1% -3.90, 5% -3.34, 10% -3.04 (cointegrated if t is below)
Round-trip cost per leg: {g.cost_pips} pips. Exposure 1x, non-compounded.

{table.to_string()}

ML on test signals (positive class = take-profit):
{pd.Series(ml).round(3).to_string()}

Exit reasons (original):
{base.reason.value_counts().to_string()}
"""
    open(f"{g.out}/report.txt", "w").write(report)
    print(report)


if __name__ == "__main__":
    main()
