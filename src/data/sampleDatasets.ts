import { Dataset, DataRow } from '../types';

function createRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function normalSample(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function generateFractionalSeries(
  n: number,
  d: number,
  phi: number,
  theta: number,
  sigma: number,
  seed: number,
  mean = 0
): number[] {
  const rng = createRng(seed);
  const burn = 80;
  const total = n + burn;
  const eps: number[] = Array.from({ length: total }, () => normalSample(rng) * sigma);

  // Fractional MA filter weights for (1 - L)^(-d)
  const psi: number[] = [1];
  for (let k = 1; k < Math.min(total, 120); k++) {
    psi.push((psi[k - 1] * (k - 1 + d)) / k);
  }

  const w: number[] = new Array(total).fill(0);
  for (let t = 0; t < total; t++) {
    let val = eps[t];
    if (t > 0) val += theta * eps[t - 1];
    w[t] = val;
  }

  const frac: number[] = new Array(total).fill(0);
  for (let t = 0; t < total; t++) {
    let sum = 0;
    const lim = Math.min(t + 1, psi.length);
    for (let k = 0; k < lim; k++) {
      sum += psi[k] * w[t - k];
    }
    frac[t] = sum;
  }

  const y: number[] = new Array(total).fill(0);
  for (let t = 1; t < total; t++) {
    y[t] = phi * y[t - 1] + frac[t];
  }

  return y.slice(burn).map((v) => Number((v + mean).toFixed(4)));
}

function buildMacroQuarterly(): Dataset {
  const rng = createRng(4021995);
  const rows: DataRow[] = [];
  let gdp = 100;
  let cpi = 100;
  let rate = 5.25;
  let fx = 102;
  let oil = 21;
  let co2 = 540;
  let unemp = 5.8;
  let m2 = 100;

  for (let i = 0; i < 120; i++) {
    const year = 1995 + Math.floor(i / 4);
    const q = (i % 4) + 1;
    const date = `${year}-Q${q}`;

    const shockG = normalSample(rng);
    const shockI = normalSample(rng);
    const shockO = normalSample(rng);

    const gfc = i >= 54 && i <= 58 ? -1.4 : 0;
    const covid = i === 100 ? -4.2 : i === 101 ? 3.8 : 0;

    const oilRet = 0.01 + 0.25 * shockG + 0.09 * shockO + (i === 108 ? 0.28 : 0);
    oil = Math.max(14, oil * Math.exp(oilRet));

    const gdpGrowth = 0.62 + 0.35 * (rate < 4 ? 0.35 : -0.15) - 0.04 * oilRet * 10 + 0.45 * shockG + gfc + covid;
    gdp = gdp * (1 + gdpGrowth / 100);

    const inflation =
      0.55 * (i > 0 ? Number(rows[i - 1].Inflation) : 2.3) +
      0.9 +
      0.06 * (oilRet * 100) +
      0.18 * (gdpGrowth - 0.6) +
      0.32 * shockI +
      (i >= 106 && i <= 112 ? 0.95 : 0);

    rate = Math.max(0.15, 0.82 * rate + 0.18 * (1.8 + 1.15 * (inflation - 2) + 0.35 * gdpGrowth) + 0.12 * normalSample(rng));
    fx = fx * Math.exp(0.002 + 0.004 * (rate - 3.5) - 0.003 * (inflation - 2.2) + 0.021 * normalSample(rng));
    unemp = Math.max(3.2, Math.min(11.5, 0.85 * unemp + 0.15 * (5.2 - 0.6 * gdpGrowth) + 0.18 * normalSample(rng)));
    m2 = m2 * Math.exp(0.013 + 0.006 * (i >= 100 && i <= 105 ? 1.8 : 0) + 0.004 * normalSample(rng));
    co2 = co2 * Math.exp(0.001 + 0.42 * (gdpGrowth / 100) - 0.0025 + 0.008 * normalSample(rng));

    rows.push({
      Date: date,
      GDP_Growth: Number(gdpGrowth.toFixed(3)),
      Inflation: Number(inflation.toFixed(3)),
      Policy_Rate: Number(rate.toFixed(3)),
      Oil_Price: Number(oil.toFixed(2)),
      FX_Index: Number(fx.toFixed(2)),
      Unemployment: Number(unemp.toFixed(2)),
      CO2_Index: Number(co2.toFixed(2)),
      Money_Supply: Number(m2.toFixed(2)),
    });
  }

  return {
    id: 'macro_quarterly',
    name: 'Macroeconomic Policy (Quarterly)',
    description: '120 quarterly observations (1995Q1–2024Q4) covering GDP growth, inflation, policy rate, oil price, FX index, unemployment, money supply, and CO₂ index.',
    sourceLabel: 'Built-in Synthetic Macro Panel',
    frequency: 'Quarterly',
    dateColumn: 'Date',
    columns: ['Date', 'GDP_Growth', 'Inflation', 'Policy_Rate', 'Oil_Price', 'FX_Index', 'Unemployment', 'CO2_Index', 'Money_Supply'],
    numericColumns: ['GDP_Growth', 'Inflation', 'Policy_Rate', 'Oil_Price', 'FX_Index', 'Unemployment', 'CO2_Index', 'Money_Supply'],
    rows,
  };
}

function buildEnergyAnnual(): Dataset {
  const rng = createRng(19702024);
  const rows: DataRow[] = [];
  let lnGdp = 7.45;
  let energy = 1420;
  let renew = 6.2;
  let fdi = 1.4;
  let trade = 38;
  let urban = 44.5;

  for (let i = 0; i < 55; i++) {
    const year = 1970 + i;
    lnGdp += 0.032 + 0.018 * normalSample(rng) - (i === 39 ? 0.055 : 0) - (i === 50 ? 0.048 : 0);
    energy = energy * Math.exp(0.017 + 0.55 * 0.02 + 0.018 * normalSample(rng));
    renew = Math.max(4, Math.min(48, renew + (i > 30 ? 0.92 : 0.14) + 0.48 * normalSample(rng)));
    fdi = Math.max(0.3, 0.72 * fdi + 0.28 * (2.6 + 0.05 * i) + 0.55 * normalSample(rng));
    trade = Math.max(25, Math.min(98, 0.88 * trade + 0.12 * (42 + 0.72 * i) + 2.4 * normalSample(rng)));
    urban = Math.min(82, urban + 0.56 + 0.12 * normalSample(rng));
    // Long-run cointegrated CO2 equation (EKC style + renewables mitigation)
    const lnCo2 = 1.15 + 0.62 * lnGdp - 0.018 * renew + 0.00028 * Math.log(energy) * 10 + 0.014 * fdi + 0.026 * normalSample(rng);

    rows.push({
      Year: String(year),
      ln_CO2: Number(lnCo2.toFixed(4)),
      ln_GDP: Number(lnGdp.toFixed(4)),
      Energy_Use: Number(energy.toFixed(1)),
      Renewables_Pct: Number(renew.toFixed(2)),
      FDI_Share: Number(fdi.toFixed(2)),
      Trade_Openness: Number(trade.toFixed(2)),
      Urbanization: Number(urban.toFixed(2)),
    });
  }

  return {
    id: 'energy_annual',
    name: 'Energy, Growth & CO₂ (Annual)',
    description: '55 annual observations (1970–2024) suited for unit roots, cointegration, ARDL/NARDL bounds testing, Fourier ARDL, and Toda-Yamamoto causality.',
    sourceLabel: 'Built-in Synthetic Sustainability Series',
    frequency: 'Annual',
    dateColumn: 'Year',
    columns: ['Year', 'ln_CO2', 'ln_GDP', 'Energy_Use', 'Renewables_Pct', 'FDI_Share', 'Trade_Openness', 'Urbanization'],
    numericColumns: ['ln_CO2', 'ln_GDP', 'Energy_Use', 'Renewables_Pct', 'FDI_Share', 'Trade_Openness', 'Urbanization'],
    rows,
  };
}

function buildFinancialDaily(): Dataset {
  const rng = createRng(9912025);
  const rows: DataRow[] = [];
  let h = 1.15;
  let vix = 16.5;
  let bond = 4.05;
  const start = new Date(Date.UTC(2024, 0, 2));
  let dayOffset = 0;

  for (let i = 0; i < 250; i++) {
    let dt = new Date(start.getTime() + dayOffset * 86400000);
    while (dt.getUTCDay() === 0 || dt.getUTCDay() === 6) {
      dayOffset++;
      dt = new Date(start.getTime() + dayOffset * 86400000);
    }
    const dateStr = dt.toISOString().slice(0, 10);
    dayOffset++;

    const z = normalSample(rng);
    const prevEps = i > 0 ? Number(rows[i - 1].SP500_Return) : 0.1;
    // Asymmetric GJR-GARCH volatility clustering
    h = 0.08 + 0.09 * prevEps * prevEps + (prevEps < 0 ? 0.12 * prevEps * prevEps : 0) + 0.78 * h;
    const spRet = 0.045 + Math.sqrt(h) * z;
    vix = Math.max(11, Math.min(55, 0.88 * vix + 0.12 * (12 + 7.5 * Math.sqrt(h)) - 0.65 * spRet + 0.55 * normalSample(rng)));
    const fxRet = -0.01 + 0.18 * spRet + 0.46 * normalSample(rng);
    const oilRet = 0.02 + 0.25 * spRet + 1.45 * normalSample(rng);
    const goldRet = 0.03 - 0.14 * spRet + 0.78 * normalSample(rng);
    bond = Math.max(2.2, Math.min(5.6, 0.96 * bond + 0.04 * 4.15 + 0.03 * spRet + 0.045 * normalSample(rng)));
    const realizedVol = Number((Math.sqrt(h * 252) + 0.45 * Math.abs(normalSample(rng))).toFixed(2));

    rows.push({
      Date: dateStr,
      SP500_Return: Number(spRet.toFixed(4)),
      VIX_Level: Number(vix.toFixed(2)),
      FX_EURUSD_Ret: Number(fxRet.toFixed(4)),
      Oil_Return: Number(oilRet.toFixed(4)),
      Gold_Return: Number(goldRet.toFixed(4)),
      Bond_10Y_Yield: Number(bond.toFixed(3)),
      Realized_Vol: realizedVol,
    });
  }

  return {
    id: 'financial_daily',
    name: 'Financial Returns & Volatility (Daily)',
    description: '250 trading-day returns (2024–2025) exhibiting GJR-GARCH volatility clustering, leverage effects, and co-movement for GARCH, QR/QQR, and Wavelet Coherence.',
    sourceLabel: 'Built-in Synthetic Market Series',
    frequency: 'Daily',
    dateColumn: 'Date',
    columns: ['Date', 'SP500_Return', 'VIX_Level', 'FX_EURUSD_Ret', 'Oil_Return', 'Gold_Return', 'Bond_10Y_Yield', 'Realized_Vol'],
    numericColumns: ['SP500_Return', 'VIX_Level', 'FX_EURUSD_Ret', 'Oil_Return', 'Gold_Return', 'Bond_10Y_Yield', 'Realized_Vol'],
    rows,
  };
}

function buildInflationLongMemoryMonthly(): Dataset {
  const n = 240;
  const rng = createRng(20062025);
  const supply = generateFractionalSeries(n, 0.25, 0.3, 0.1, 0.65, 111, 0);
  const energy = generateFractionalSeries(n, 0.18, 0.42, 0.0, 2.1, 222, 1.5);
  const food = generateFractionalSeries(n, 0.28, 0.35, 0.0, 0.85, 333, 2.4);
  const coreErr = generateFractionalSeries(n, 0.34, 0.28, -0.15, 0.22, 444, 0);
  const infErr = generateFractionalSeries(n, 0.36, 0.22, 0.18, 0.28, 555, 0);

  const rows: DataRow[] = [];
  let rate = 4.2;
  let exp = 2.4;

  for (let i = 0; i < n; i++) {
    const year = 2006 + Math.floor(i / 12);
    const month = String((i % 12) + 1).padStart(2, '0');
    const date = `${year}-${month}`;

    const energyCpi = Number((energy[i] + (i >= 190 && i <= 202 ? 4.2 : 0)).toFixed(3));
    const foodCpi = Number((food[i] + (i >= 192 && i <= 206 ? 2.1 : 0)).toFixed(3));
    const supplyPressure = Number((supply[i] + (i >= 180 && i <= 198 ? 1.85 : 0)).toFixed(3));
    const cpiInflation = Number(
      (2.15 + 0.16 * energyCpi + 0.24 * foodCpi + 0.38 * supplyPressure + infErr[i]).toFixed(3)
    );
    const coreCpi = Number((2.05 + 0.22 * supplyPressure + 0.08 * foodCpi + coreErr[i]).toFixed(3));
    exp = Number((0.86 * exp + 0.14 * cpiInflation + 0.06 * normalSample(rng)).toFixed(3));
    rate = Number(Math.max(0.1, 0.9 * rate + 0.1 * (1.5 + 1.1 * (cpiInflation - 2)) + 0.08 * normalSample(rng)).toFixed(3));

    rows.push({
      Date: date,
      CPI_Inflation: cpiInflation,
      Core_CPI: coreCpi,
      Energy_CPI: energyCpi,
      Food_CPI: foodCpi,
      Supply_Pressure: supplyPressure,
      Inflation_Exp: exp,
      Policy_Rate: rate,
    });
  }

  return {
    id: 'inflation_monthly',
    name: 'Long-Memory Inflation & Shocks (Monthly)',
    description: '240 monthly observations (2006M01–2025M12) built with true fractional integration (d ≈ 0.36) and exogenous cost-push drivers — tailored for ARFIMA and ARFIMAX.',
    sourceLabel: 'Built-in Synthetic Long-Memory Series',
    frequency: 'Monthly',
    dateColumn: 'Date',
    columns: ['Date', 'CPI_Inflation', 'Core_CPI', 'Energy_CPI', 'Food_CPI', 'Supply_Pressure', 'Inflation_Exp', 'Policy_Rate'],
    numericColumns: ['CPI_Inflation', 'Core_CPI', 'Energy_CPI', 'Food_CPI', 'Supply_Pressure', 'Inflation_Exp', 'Policy_Rate'],
    rows,
  };
}

export const SAMPLE_DATASETS: Dataset[] = [
  buildInflationLongMemoryMonthly(),
  buildMacroQuarterly(),
  buildEnergyAnnual(),
  buildFinancialDaily(),
];
