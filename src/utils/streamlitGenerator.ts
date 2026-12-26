import JSZip from 'jszip';
import { CATALOG_PAGES, CATALOG_STATS } from '../data/catalog';
import { TRANSFORMS_99 } from '../data/transforms';
import { AnalysisOutput, Dataset, PinnedNotebookItem, TransformHistoryItem } from '../types';
import { datasetToCsvString } from './fileParsers';
import { notebookToMarkdown } from './exporters';

export interface StreamlitBundleFiles {
  [path: string]: string;
}

export function buildStreamlitBundleFiles(options: {
  scope: 'full' | 'active';
  dataset: Dataset;
  activeOutput: AnalysisOutput | null;
  includeDataset: boolean;
  includeNotebook: boolean;
  transformHistory: TransformHistoryItem[];
  pinnedItems: PinnedNotebookItem[];
}): StreamlitBundleFiles {
  const { scope, dataset, activeOutput, includeDataset, includeNotebook, transformHistory, pinnedItems } = options;

  const requirementsTxt = `streamlit>=1.38.0
pandas>=2.2.0
numpy>=1.26.0
scipy>=1.13.0
statsmodels>=0.14.2
scikit-learn>=1.5.0
arch>=7.0.0
plotly>=5.24.0
openpyxl>=3.1.5
pyarrow>=17.0.0
pyreadstat>=1.2.7
PyWavelets>=1.6.0
`;

  const dataLoadersPy = `"""Multi-format time series loader for Streamlit (CSV, Excel, Stata, SPSS, Parquet)."""
import pandas as pd
import streamlit as st

def load_dataframe(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    if name.endswith(".dta"):
        return pd.read_stata(uploaded_file)
    if name.endswith(".sav"):
        return pd.read_spss(uploaded_file)
    if name.endswith(".parquet"):
        return pd.read_parquet(uploaded_file)
    raise ValueError(f"Unsupported file type: {uploaded_file.name}")

def infer_numeric_columns(df: pd.DataFrame):
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
`;

  const arfimaArfimaxPy = `"""ARFIMA(p,d,q) & ARFIMAX(p,d,q) live Python engine for Streamlit."""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.arima.model import ARIMA
import statsmodels.api as sm

def frac_weights(d: float, max_k: int = 120) -> np.ndarray:
    w = [1.0]
    for k in range(1, max_k):
        nxt = w[-1] * (k - 1 - d) / k
        w.append(nxt)
        if abs(nxt) < 1e-6 and k > 20:
            break
    return np.array(w)

def fractional_diff(series: pd.Series, d: float, max_k: int = 120) -> pd.Series:
    y = series.astype(float).interpolate().to_numpy()
    w = frac_weights(d, min(max_k, len(y)))
    out = np.zeros_like(y)
    for t in range(len(y)):
        lim = min(t + 1, len(w))
        out[t] = np.dot(w[:lim], y[t - np.arange(lim)])
    return pd.Series(out, index=series.index)

def estimate_gph(series: pd.Series, power: float = 0.55):
    y = series.dropna().astype(float).to_numpy()
    y = y - np.mean(y)
    n = len(y)
    fft_vals = np.fft.rfft(y)[1:]
    freqs = 2 * np.pi * np.arange(1, len(fft_vals) + 1) / n
    periodogram = (np.abs(fft_vals) ** 2) / (2 * np.pi * n)
    m = max(8, min(len(freqs) - 1, int(n ** power)))
    log_p = np.log(np.maximum(1e-12, periodogram[:m]))
    x = -np.log(4 * (np.sin(freqs[:m] / 2) ** 2))
    X = sm.add_constant(x)
    res = sm.OLS(log_p, X).fit()
    d = float(np.clip(res.params[1], -0.49, 0.49))
    sxx = np.sum((x - x.mean()) ** 2)
    se = float(np.sqrt((np.pi ** 2 / 6.0) / max(sxx, 1e-12)))
    t_stat = d / se
    p_val = float(2 * (1 - stats.t.cdf(abs(t_stat), df=max(1, m - 2))))
    return {"d": d, "se": se, "t_stat": t_stat, "p_value": p_val, "m": m}

def estimate_whittle(series: pd.Series):
    y = series.dropna().astype(float).to_numpy()
    y = y - np.mean(y)
    n = len(y)
    fft_vals = np.fft.rfft(y)[1:]
    freqs = 2 * np.pi * np.arange(1, len(fft_vals) + 1) / n
    pg = (np.abs(fft_vals) ** 2) / (2 * np.pi * n)
    m = max(12, int(len(freqs) * 0.65))
    best_d, best_loss = 0.0, np.inf
    for d in np.arange(-0.45, 0.49, 0.01):
        f = np.maximum(1e-10, (4 * (np.sin(freqs[:m] / 2) ** 2)) ** (-d))
        loss = np.mean(np.log(f)) + np.log(max(1e-12, np.mean(pg[:m] / f)))
        if loss < best_loss:
            best_loss = loss
            best_d = float(d)
    return best_d

def fit_arfima(series: pd.Series, p: int = 1, q: int = 1, d_method: str = "gph", fixed_d: float = 0.35, horizon: int = 12):
    y = series.dropna().astype(float)
    mu = float(y.mean())
    yc = y - mu
    gph = estimate_gph(yc)
    d = fixed_d if d_method == "fixed" else (estimate_whittle(yc) if d_method == "whittle" else gph["d"])
    w = fractional_diff(yc, d)
    arma = ARIMA(w, order=(p, 0, q)).fit()
    w_fc = arma.forecast(steps=horizon).to_numpy()
    hist = list(yc.to_numpy())
    weights = frac_weights(d, min(120, len(hist) + horizon))
    fc = []
    for h in range(horizon):
        lim = min(len(hist), len(weights) - 1)
        val = w_fc[h] - sum(weights[k] * hist[-k] for k in range(1, lim + 1))
        hist.append(val)
        fc.append(val + mu)
    return {"d": d, "gph": gph, "summary": arma.summary(), "forecast": np.array(fc), "aic": arma.aic, "bic": arma.bic}

def fit_arfimax(y: pd.Series, X: pd.DataFrame, p: int = 1, q: int = 1, d_method: str = "gph", fixed_d: float = 0.35, horizon: int = 12, scenario: str = "last"):
    data = pd.concat([y, X], axis=1).dropna()
    yv = data.iloc[:, 0]
    Xv = data.iloc[:, 1:]
    ols0 = sm.OLS(yv, sm.add_constant(Xv)).fit()
    gph = estimate_gph(ols0.resid)
    d = fixed_d if d_method == "fixed" else (estimate_whittle(ols0.resid) if d_method == "whittle" else gph["d"])
    y_filt = fractional_diff(yv, d)
    X_filt = pd.DataFrame({c: fractional_diff(Xv[c], d) for c in Xv.columns}, index=Xv.index)
    ones_filt = fractional_diff(pd.Series(np.ones(len(yv)), index=yv.index), d)
    X_filt.insert(0, "const", ones_filt)
    burn = min(8, len(yv) // 20)
    fgls = sm.OLS(y_filt.iloc[burn:], X_filt.iloc[burn:]).fit()
    u_hat = yv - (fgls.params["const"] + Xv.dot(fgls.params.drop("const")))
    arma = ARIMA(fractional_diff(u_hat, d), order=(p, 0, q)).fit()
    if scenario == "mean":
        X_future = np.tile(Xv.mean().to_numpy(), (horizon, 1))
    else:
        X_future = np.tile(Xv.iloc[-1].to_numpy(), (horizon, 1))
    reg_fc = fgls.params["const"] + X_future.dot(fgls.params.drop("const").to_numpy())
    comp = pd.DataFrame([
        {"Model": f"ARFIMAX({p}, {d:.3f}, {q})", "d": d, "AIC": arma.aic, "BIC": arma.bic},
        {"Model": f"ARIMAX({p}, 0, {q})", "d": 0.0, "AIC": ARIMA(ols0.resid, order=(p,0,q)).fit().aic, "BIC": ARIMA(ols0.resid, order=(p,0,q)).fit().bic},
    ])
    return {"d": d, "gph": gph, "coef_table": fgls.summary(), "comparison": comp, "forecast": reg_fc}
`;

  const coreEnginesPy = `"""Core econometric engines (Unit Roots, ARDL, VAR, Granger, GARCH, QR, Diagnostics)."""
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss, grangercausalitytests, coint
from statsmodels.tsa.api import VAR
from statsmodels.tsa.ardl import ardl_select_order
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch, acorr_breusch_godfrey
from scipy import stats

def run_unit_root_battery(series: pd.Series, regression: str = "c"):
    s = series.dropna()
    adf_lvl = adfuller(s, regression=regression)
    adf_d1 = adfuller(s.diff().dropna(), regression="c")
    kpss_lvl = kpss(s, regression="ct" if regression == "ct" else "c", nlags="auto")
    return pd.DataFrame([
        {"Test": f"ADF Level ({regression})", "Statistic": adf_lvl[0], "p_value": adf_lvl[1]},
        {"Test": "ADF 1st Diff (c)", "Statistic": adf_d1[0], "p_value": adf_d1[1]},
        {"Test": "KPSS Level", "Statistic": kpss_lvl[0], "p_value": kpss_lvl[1]},
    ])

def run_diagnostics(y: pd.Series, X: pd.DataFrame):
    data = pd.concat([y, X], axis=1).dropna()
    res = sm.OLS(data.iloc[:, 0], sm.add_constant(data.iloc[:, 1:])).fit()
    bg = acorr_breusch_godfrey(res, nlags=2)
    arch_t = het_arch(res.resid, nlags=4)
    jb = stats.jarque_bera(res.resid)
    lb = acorr_ljungbox(res.resid, lags=[8], return_df=True)
    return pd.DataFrame([
        {"Test": "Ljung-Box Q(8)", "Statistic": float(lb["lb_stat"].iloc[0]), "p_value": float(lb["lb_pvalue"].iloc[0])},
        {"Test": "Breusch-Godfrey LM(2)", "Statistic": float(bg[0]), "p_value": float(bg[1])},
        {"Test": "ARCH-LM(4)", "Statistic": float(arch_t[0]), "p_value": float(arch_t[1])},
        {"Test": "Jarque-Bera", "Statistic": float(jb.statistic), "p_value": float(jb.pvalue)},
    ])
`;

  const transformsPyLines = [
    '"""All 99 Mathematical & Statistical Transformations — Econometrica Studio."""',
    'import numpy as np',
    'import pandas as pd',
    'from scipy import stats',
    'import statsmodels.api as sm',
    'from sklearn.preprocessing import PowerTransformer',
    'from models.arfima_arfimax import fractional_diff',
    '',
    'TRANSFORMS_REGISTRY = {',
    ...TRANSFORMS_99.map(
      (t) =>
        `    "${t.id}": {"name": ${JSON.stringify(t.name)}, "category": ${JSON.stringify(t.category)}, "formula": ${JSON.stringify(t.formula)}, "expr": ${JSON.stringify(t.pythonTemplate('COL', Object.fromEntries(t.params.map((p) => [p.key, p.default]))))}},`
    ),
    '}',
  ];

  const registryJson = JSON.stringify(
    CATALOG_PAGES.map((p) => ({
      id: p.id,
      code: p.code,
      title: p.title,
      family: p.familyLabel,
      mode: p.mode,
      equation: p.equation,
      citation: p.citation,
      packages: p.pythonPackages,
      options: p.subOptions.map((o) => o.label),
    })),
    null,
    2
  );

  const pagesRegistryPy = `"""Complete 132-Page Econometrica Studio Catalog Registry."""\nimport json\n\nCATALOG_PAGES = json.loads(r'''${registryJson}''')\n`;

  const streamlitAppPy = `"""
Econometrica Studio — Deployable Multi-Page Streamlit Application
Catalog: ${CATALOG_STATS.totalPages} pages (${CATALOG_STATS.explorePages} exploration + ${CATALOG_STATS.modelTestPages} model & test pages)
Sub-options: ${CATALOG_STATS.totalOptions} · Unique methods: ${CATALOG_STATS.uniqueMethods} · Transforms: ${TRANSFORMS_99.length}
Run locally: streamlit run streamlit_app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import grangercausalitytests, adfuller
from arch import arch_model

from data_loaders import load_dataframe, infer_numeric_columns
from models.arfima_arfimax import fit_arfima, fit_arfimax, estimate_gph
from models.core_engines import run_unit_root_battery, run_diagnostics
from pages_registry import CATALOG_PAGES
from transforms import TRANSFORMS_REGISTRY

st.set_page_config(page_title="Econometrica Studio", layout="wide")

st.sidebar.title("Econometrica Studio")
st.sidebar.caption("${CATALOG_STATS.totalPages} pages · ${TRANSFORMS_99.length} transforms")

uploaded = st.sidebar.file_uploader("Upload CSV / Excel / Stata / SPSS / Parquet", type=["csv", "xlsx", "xls", "dta", "sav", "parquet"])

@st.cache_data
def load_default():
    try:
        return pd.read_csv("dataset.csv")
    except Exception:
        t = pd.date_range("2010-01-01", periods=120, freq="ME")
        rng = np.random.default_rng(42)
        x = rng.normal(0, 1, len(t)).cumsum() * 0.2
        y = 2.0 + 0.4 * x + rng.normal(0, 0.5, len(t))
        return pd.DataFrame({"Date": t, "CPI_Inflation": y, "Supply_Pressure": x})

df = load_dataframe(uploaded) if uploaded else load_default()
num_cols = infer_numeric_columns(df)

section = st.sidebar.radio("Navigation", [
    "Home",
    "Explore & 99 Transforms",
    "Unit Roots",
    "ARIMA / ARFIMA / ARFIMAX",
    "VAR / Granger / GARCH",
    "Diagnostics",
    "Full 132-Page Catalog",
])

if section == "Home":
    st.title("Econometrica Studio")
    st.write("End-to-end time series econometrics from identification to validation, ready for Streamlit Cloud.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pages", "${CATALOG_STATS.totalPages}")
    c2.metric("Model & Test Pages", "${CATALOG_STATS.modelTestPages}")
    c3.metric("Sub-Options", "${CATALOG_STATS.totalOptions}")
    c4.metric("Transforms", "${TRANSFORMS_99.length}")
    st.dataframe(df.head(12), use_container_width=True)

elif section == "Explore & 99 Transforms":
    st.header("Explore & 99 Mathematical Transforms")
    col = st.selectbox("Select series", num_cols)
    st.plotly_chart(px.line(df, y=col, title=f"{col} Time Path"), use_container_width=True)
    st.write(df[col].describe())
    t_id = st.selectbox("Transform formula", list(TRANSFORMS_REGISTRY.keys()), format_func=lambda k: f"{TRANSFORMS_REGISTRY[k]['name']} — {TRANSFORMS_REGISTRY[k]['formula']}")
    st.code(TRANSFORMS_REGISTRY[t_id]["expr"].replace("COL", col), language="python")

elif section == "Unit Roots":
    st.header("Unit Root & Stationarity Battery")
    col = st.selectbox("Series", num_cols)
    det = st.selectbox("Deterministic term", ["c", "ct", "n"])
    st.dataframe(run_unit_root_battery(df[col], det), use_container_width=True)

elif section == "ARIMA / ARFIMA / ARFIMAX":
    st.header("ARIMA, ARFIMA & ARFIMAX Modeling")
    model_kind = st.radio("Estimator", ["ARFIMA(p,d,q)", "ARFIMAX(p,d,q)", "ARIMA/SARIMA"], horizontal=True)
    y_col = st.selectbox("Target y", num_cols)
    c1, c2, c3, c4 = st.columns(4)
    p = c1.number_input("AR order p", 0, 5, 1)
    q = c2.number_input("MA order q", 0, 5, 1)
    d_method = c3.selectbox("Fractional d method", ["gph", "whittle", "fixed"])
    horizon = c4.number_input("Forecast horizon", 1, 36, 12)
    fixed_d = st.slider("Fixed d (when selected)", -0.45, 0.48, 0.35, 0.01)

    if model_kind == "ARFIMA(p,d,q)":
        if st.button("Run ARFIMA", type="primary"):
            res = fit_arfima(df[y_col], int(p), int(q), d_method, float(fixed_d), int(horizon))
            st.metric("Estimated d", f"{res['d']:.4f}", f"GPH p={res['gph']['p_value']:.4f}")
            st.text(str(res["summary"]))
            st.plotly_chart(px.line(y=res["forecast"], title=f"ARFIMA {horizon}-Step Forecast"), use_container_width=True)

    elif model_kind == "ARFIMAX(p,d,q)":
        exog_cols = st.multiselect("Exogenous regressors X", [c for c in num_cols if c != y_col], default=[c for c in num_cols if c != y_col][:2])
        if st.button("Run ARFIMAX", type="primary") and exog_cols:
            res = fit_arfimax(df[y_col], df[exog_cols], int(p), int(q), d_method, float(fixed_d), int(horizon))
            st.metric("Residual fractional d", f"{res['d']:.4f}", f"GPH p={res['gph']['p_value']:.4f}")
            st.text(str(res["coef_table"]))
            st.dataframe(res["comparison"], use_container_width=True)

    else:
        d_int = st.number_input("Integer d", 0, 2, 0)
        if st.button("Run ARIMA", type="primary"):
            fit = SARIMAX(df[y_col].dropna(), order=(int(p), int(d_int), int(q))).fit(disp=False)
            st.text(str(fit.summary()))
            fc = fit.get_forecast(steps=int(horizon)).summary_frame()
            st.dataframe(fc, use_container_width=True)

elif section == "VAR / Granger / GARCH":
    st.header("System, Causality & Volatility")
    cols = st.multiselect("System variables (2-4)", num_cols, default=num_cols[:2])
    if len(cols) >= 2 and st.button("Run VAR(2) & Granger"):
        res = VAR(df[cols].dropna()).fit(2)
        st.text(str(res.summary()))
        st.write(grangercausalitytests(df[cols[:2]].dropna(), maxlag=2))
    vol_col = st.selectbox("Volatility series", num_cols, key="vol")
    if st.button("Run GARCH(1,1)"):
        am = arch_model(df[vol_col].dropna(), vol="Garch", p=1, q=1).fit(disp="off")
        st.text(str(am.summary()))

elif section == "Diagnostics":
    st.header("Residual Diagnostics Suite")
    y_col = st.selectbox("Dependent y", num_cols)
    x_cols = st.multiselect("Regressors X", [c for c in num_cols if c != y_col], default=[c for c in num_cols if c != y_col][:2])
    if x_cols and st.button("Run Diagnostics"):
        st.dataframe(run_diagnostics(df[y_col], df[x_cols]), use_container_width=True)

else:
    st.header("Complete ${CATALOG_STATS.totalPages}-Page Catalog")
    q = st.text_input("Search models, tests, or methods")
    filtered = [p for p in CATALOG_PAGES if q.lower() in (p["title"] + " " + p["family"] + " " + " ".join(p["options"])).lower()]
    for p in filtered:
        with st.expander(f"{p['code']} · {p['title']} ({p['family']})"):
            st.code(p["equation"])
            st.write("Sub-options:", ", ".join(p["options"]))
            st.caption(f"Packages: {', '.join(p['packages'])} · Citation: {p['citation']}")
`;

  const readmeMd = `# Econometrica Studio — Streamlit Deployment Guide

## Run Locally
\`\`\`bash
pip install -r requirements.txt
streamlit run streamlit_app.py
\`\`\`

## Deploy on Streamlit Community Cloud
1. Create a new GitHub repository and upload all files from this ZIP archive.
2. Visit https://share.streamlit.io and sign in with GitHub.
3. Click **New app**, pick your repository, branch (\`main\`), and main file path \`streamlit_app.py\`.
4. Click **Deploy**.

## Included Modules
- \`streamlit_app.py\` — Interactive multi-page Streamlit platform (including live ARFIMA & ARFIMAX!)
- \`models/arfima_arfimax.py\` — Fractional differencing, GPH/Whittle estimators, ARFIMA & ARFIMAX FGLS
- \`models/core_engines.py\` — Unit root battery & residual diagnostic suite
- \`transforms.py\` — Registry of all 99 mathematical & statistical transformation formulas
- \`data_loaders.py\` — Multi-format loader (CSV, Excel, Stata .dta, SPSS .sav, Parquet)
- \`pages_registry.py\` — Complete ${CATALOG_STATS.totalPages}-page catalog metadata
${includeDataset ? '- `dataset.csv` — Your active dataset exported from the browser workbench\n' : ''}`;

  const files: StreamlitBundleFiles = {};

  if (scope === 'active' && activeOutput) {
    files['model_script.py'] = activeOutput.pythonCode;
    files['models/arfima_arfimax.py'] = arfimaArfimaxPy;
    files['requirements.txt'] = requirementsTxt;
    files['README.md'] = readmeMd;
    if (includeDataset) files['dataset.csv'] = datasetToCsvString(dataset);
    return files;
  }

  files['streamlit_app.py'] = streamlitAppPy;
  files['data_loaders.py'] = dataLoadersPy;
  files['transforms.py'] = transformsPyLines.join('\n');
  files['pages_registry.py'] = pagesRegistryPy;
  files['models/__init__.py'] = '';
  files['models/arfima_arfimax.py'] = arfimaArfimaxPy;
  files['models/core_engines.py'] = coreEnginesPy;
  files['requirements.txt'] = requirementsTxt;
  files['README.md'] = readmeMd;

  if (includeDataset) {
    files['dataset.csv'] = datasetToCsvString(dataset);
  }
  if (transformHistory.length > 0) {
    files['applied_transforms.py'] = [
      '"""Replayable transformation pipeline applied inside Econometrica Studio."""',
      'import numpy as np, pandas as pd',
      'from scipy import stats',
      'import statsmodels.api as sm',
      '',
      'def apply_saved_transforms(df: pd.DataFrame) -> pd.DataFrame:',
      '    out = df.copy()',
      ...transformHistory.map((h) => `    out['${h.newColumn}'] = ${h.pythonCode.replace(/df\['/g, "out['")}`),
      '    return out',
    ].join('\n');
  }
  if (includeNotebook && pinnedItems.length > 0) {
    files['empirical_report.md'] = notebookToMarkdown(pinnedItems);
  }
  return files;
}

export async function downloadStreamlitZip(files: StreamlitBundleFiles, zipName = 'econometrica_studio_streamlit.zip'): Promise<void> {
  const zip = new JSZip();
  for (const [path, content] of Object.entries(files)) {
    zip.file(path, content);
  }
  const blob = await zip.generateAsync({ type: 'blob' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = zipName;
  a.click();
  URL.revokeObjectURL(url);
}
