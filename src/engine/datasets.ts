import { createRng, randNormal } from './stats';
import { DataRow, Dataset } from './types';
import { getWooldridgeMeta } from './wooldridgeCatalog';

export function simulateIngresoConsumo(params: {
  n?: number;
  seed?: number;
  intercept?: number;
  slope?: number;
  noise?: number;
}): Dataset {
  const n = Math.max(15, Math.min(1000, Math.round(params.n ?? 120)));
  const seed = Math.round(params.seed ?? 42);
  const intercept = params.intercept ?? 12;
  const slope = params.slope ?? 0.72;
  const noise = Math.max(0.1, params.noise ?? 9);
  const rng = createRng(seed);
  const rows: DataRow[] = [];
  for (let i = 0; i < n; i++) {
    const ingreso = Number((30 + rng() * 90 + randNormal(rng) * 8).toFixed(3));
    const consumo = Number((intercept + slope * ingreso + randNormal(rng) * noise).toFixed(3));
    rows.push({ obs: i + 1, ingreso, consumo });
  }
  return {
    name: 'Ingreso y consumo (simulado)',
    source: `Simulación DGP · n=${n}, semilla=${seed}`,
    columns: ['obs', 'ingreso', 'consumo'],
    numericColumns: ['obs', 'ingreso', 'consumo'],
    rows,
    meta: { seed, n },
  };
}

export function generateScenarioDataset(scenario: string, nRaw = 140, seedRaw = 7): Dataset {
  const maxN = scenario === 'regime_returns' ? 5000 : 800;
  const n = Math.max(30, Math.min(maxN, Math.round(nRaw)));
  const seed = Math.round(seedRaw);
  const rng = createRng(seed);
  const rows: DataRow[] = [];

  switch (scenario) {
    // DGP de Quantlabs (tools.synthetic), con el generador local del editor.
    case 'regression':
    case 'multiple': {
      const multiple = scenario === 'multiple';
      for (let i = 0; i < n; i++) {
        const x = randNormal(rng), error = randNormal(rng);
        if (multiple) {
          const z = .9*x + .2*randNormal(rng);
          rows.push({obs:i+1,x,z,y:1+.7*x+.3*z+error});
        } else rows.push({obs:i+1, ingreso:x, consumo:2+.8*x+error});
      }
      const columns = multiple ? ['obs','x','z','y'] : ['obs','ingreso','consumo'];
      return {name: multiple ? 'Regresión múltiple' : 'Regresión simple',
        source: 'Simulación · semilla '+seed, columns, numericColumns:columns, rows};
    }
    case 'heterocedasticidad': {
      for (let i = 0; i < n; i++) {
        const ingreso = 20 + rng() * 110;
        const sigma = 2.5 + 0.16 * ingreso;
        const consumo = 10 + 0.74 * ingreso + randNormal(rng) * sigma;
        rows.push({ obs: i + 1, ingreso: +ingreso.toFixed(3), consumo: +consumo.toFixed(3) });
      }
      return {
        name: 'Escenario: Heterocedasticidad',
        source: `Sintético · semilla=${seed}`,
        columns: ['obs', 'ingreso', 'consumo'],
        numericColumns: ['obs', 'ingreso', 'consumo'],
        rows,
      };
    }
    case 'outliers': {
      for (let i = 0; i < n; i++) {
        let x = 10 + rng() * 40;
        let y = 8 + 1.45 * x + randNormal(rng) * 4.5;
        if (i % 18 === 0 && i > 0) {
          x = 52 + rng() * 12;
          y = 10 + 1.45 * x + 48 + rng() * 18;
        }
        rows.push({ obs: i + 1, x: +x.toFixed(3), y: +y.toFixed(3) });
      }
      return {
        name: 'Escenario: Valores atípicos',
        source: `Sintético · semilla=${seed}`,
        columns: ['obs', 'x', 'y'],
        numericColumns: ['obs', 'x', 'y'],
        rows,
      };
    }
    case 'multicolinealidad': {
      for (let i = 0; i < n; i++) {
        const x1 = 10 + rng() * 40;
        const x2 = 0.94 * x1 + randNormal(rng) * 2.2;
        const x3 = 5 + rng() * 20;
        const y = 4 + 1.2 * x1 + 0.8 * x2 - 0.6 * x3 + randNormal(rng) * 6;
        rows.push({ obs: i + 1, x1: +x1.toFixed(3), x2: +x2.toFixed(3), x3: +x3.toFixed(3), y: +y.toFixed(3) });
      }
      return {
        name: 'Escenario: Multicolinealidad',
        source: `Sintético · semilla=${seed}`,
        columns: ['obs', 'x1', 'x2', 'x3', 'y'],
        numericColumns: ['obs', 'x1', 'x2', 'x3', 'y'],
        rows,
      };
    }
    case 'ar1': {
      let y = 50;
      for (let i = 0; i < n; i++) {
        y = 10 + 0.8 * y + randNormal(rng) * 3.5;
        rows.push({ periodo: i + 1, valor: +y.toFixed(3) });
      }
      return {
        name: 'Serie temporal AR(1)',
        source: `Sintético · φ=0.80, semilla=${seed}`,
        columns: ['periodo', 'valor'],
        numericColumns: ['periodo', 'valor'],
        rows,
      };
    }
    case 'binario': {
      for (let i = 0; i < n; i++) {
        const ingreso = 15 + rng() * 85;
        const edad = 20 + rng() * 45;
        const z = -4.2 + 0.068 * ingreso + 0.032 * edad;
        const p = 1 / (1 + Math.exp(-z));
        const compra = rng() < p ? 1 : 0;
        rows.push({ obs: i + 1, ingreso: +ingreso.toFixed(2), edad: Math.round(edad), compra });
      }
      return {
        name: 'Clasificación binaria',
        source: `Sintético · Logit, semilla=${seed}`,
        columns: ['obs', 'ingreso', 'edad', 'compra'],
        numericColumns: ['obs', 'ingreso', 'edad', 'compra'],
        rows,
      };
    }
    case 'iv_educ': {
      for (let i = 0; i < n; i++) {
        const ability = randNormal(rng);
        const nearc4 = rng() < 0.55 ? 1 : 0;
        const exper = Math.max(0, Math.round(2 + rng() * 18));
        const educ = Math.max(8, Math.min(20, +(11.2 + 1.45 * nearc4 + 1.15 * ability + randNormal(rng) * 1.1).toFixed(1)));
        const lwage = 5.1 + 0.082 * educ + 0.035 * exper + 0.24 * ability + randNormal(rng) * 0.22;
        rows.push({
          obs: i + 1,
          wage: +Math.exp(lwage / 10 + 1.6).toFixed(2),
          lwage: +lwage.toFixed(4),
          educ,
          exper,
          nearc4,
        });
      }
      return {
        name: 'Endogeneidad e instrumento (IV)',
        source: `Sintético · semilla=${seed}`,
        columns: ['obs', 'wage', 'lwage', 'educ', 'exper', 'nearc4'],
        numericColumns: ['obs', 'wage', 'lwage', 'educ', 'exper', 'nearc4'],
        rows,
      };
    }
    case 'clusters': {
      const centers = [
        [2, 2],
        [7, 3.5],
        [4.5, 8],
      ];
      for (let i = 0; i < n; i++) {
        const c = centers[i % 3];
        rows.push({
          obs: i + 1,
          x1: +(c[0] + randNormal(rng) * 0.95).toFixed(3),
          x2: +(c[1] + randNormal(rng) * 0.95).toFixed(3),
        });
      }
      return {
        name: 'Segmentos para K-means',
        source: `Sintético · 3 grupos, semilla=${seed}`,
        columns: ['obs', 'x1', 'x2'],
        numericColumns: ['obs', 'x1', 'x2'],
        rows,
      };
    }
    case 'cobb_douglas': {
      for (let i = 0; i < n; i++) {
        const L = 10 + rng() * 90;
        const K = 20 + rng() * 140;
        const Y = 3.2 * Math.pow(L, 0.62) * Math.pow(K, 0.36) * Math.exp(randNormal(rng) * 0.12);
        rows.push({ obs: i + 1, L: +L.toFixed(2), K: +K.toFixed(2), Y: +Y.toFixed(2) });
      }
      return {
        name: 'Función Cobb-Douglas',
        source: `Sintético · α=0.62, β=0.36, semilla=${seed}`,
        columns: ['obs', 'L', 'K', 'Y'],
        numericColumns: ['obs', 'L', 'K', 'Y'],
        rows,
      };
    }
    case 'nonlinear': {
      for (let i = 0; i < n; i++) {
        const x = -3 + rng() * 6;
        const y = Math.sin(x) + randNormal(rng) * 0.1;
        rows.push({ x: +x.toFixed(5), y: +y.toFixed(5) });
      }
      return {
        name: 'Escenario: Respuesta no lineal',
        source: `Sintético · y = sin(x) + ruido, semilla=${seed}`,
        columns: ['x', 'y'],
        numericColumns: ['x', 'y'],
        rows,
      };
    }
    case 'logistic': {
      for (let i = 0; i < n; i++) {
        const x = randNormal(rng);
        const z = -0.4 + 1.2 * x;
        const p = 1 / (1 + Math.exp(-z));
        const clase = rng() < p ? 1 : 0;
        rows.push({ x: +x.toFixed(6), clase });
      }
      return {
        name: 'Escenario: Clasificación logística',
        source: `Sintético · P(clase=1|x) = Λ(−0.4 + 1.2x), n=${n}, semilla=${seed}`,
        columns: ['x', 'clase'],
        numericColumns: ['x', 'clase'],
        rows,
      };
    }
    case 'regime_returns': {
      // Markov 2-regime daily returns matching RL01:
      // Regime 0 (calma): mean +0.0008, std 0.009, stay 0.99
      // Regime 1 (crisis): mean -0.0012, std 0.022, stay 0.97
      let regime = 0;
      const retHist: number[] = [];
      for (let i = 0; i < n; i++) {
        if (i > 0) {
          const stayProb = regime === 0 ? 0.99 : 0.97;
          if (rng() > stayProb) regime = regime === 0 ? 1 : 0;
        }
        const mu = regime === 0 ? 0.0008 : -0.0012;
        const sigma = regime === 0 ? 0.009 : 0.022;
        const ret = mu + randNormal(rng) * sigma;
        retHist.push(ret);
        const start = Math.max(0, retHist.length - 20);
        const win = retHist.slice(start);
        const winMean = win.reduce((a, b) => a + b, 0) / win.length;
        let winVar = 0;
        if (win.length > 1) {
          for (const v of win) {
            const d = v - winMean;
            winVar += d * d;
          }
          winVar /= win.length - 1;
        }
        const winStd = Math.sqrt(winVar);
        rows.push({
          periodo: i + 1,
          retorno: +ret.toFixed(6),
          momentum_20: win.length >= 20 ? +winMean.toFixed(6) : null,
          volatilidad_20: win.length >= 20 ? +winStd.toFixed(6) : null,
          regimen: regime,
        });
      }
      return {
        name: 'Escenario: Rendimientos con regímenes',
        source: `Sintético Markov 2 regímenes · n=${n}, semilla=${seed}`,
        columns: ['periodo', 'retorno', 'momentum_20', 'volatilidad_20', 'regimen'],
        numericColumns: ['periodo', 'retorno', 'momentum_20', 'volatilidad_20', 'regimen'],
        rows,
      };
    }
    default:
      return simulateIngresoConsumo({ n, seed });
  }
}

// Deterministic educational reference datasets modeled on classic econometrics textbooks
export function loadReferenceDataset(key: string): Dataset {
  const rng = createRng(
    key.split('').reduce((acc, ch) => acc * 31 + ch.charCodeAt(0), 17)
  );
  const rows: DataRow[] = [];

  if (key === 'wage1') {
    for (let i = 0; i < 526; i++) {
      const educ = Math.max(8, Math.min(18, Math.round(12.6 + randNormal(rng) * 2.5)));
      const exper = Math.max(0, Math.min(42, Math.round(14 + rng() * 22 + randNormal(rng) * 4)));
      const tenure = Math.max(0, Math.min(exper, Math.round(rng() * Math.min(18, exper + 2))));
      const female = rng() < 0.48 ? 1 : 0;
      const wage = Math.max(
        2.1,
        +(
          -1.85 +
          0.61 * educ +
          0.048 * exper +
          0.165 * tenure -
          1.45 * female +
          randNormal(rng) * (1.6 + 0.08 * educ)
        ).toFixed(2)
      );
      rows.push({ wage, lwage: +Math.log(wage).toFixed(4), educ, exper, tenure, female });
    }
    return {
      name: 'wage1 (referencia educativa)',
      source: 'Muestra educativa de salarios · n=526',
      columns: ['wage', 'lwage', 'educ', 'exper', 'tenure', 'female'],
      numericColumns: ['wage', 'lwage', 'educ', 'exper', 'tenure', 'female'],
      rows,
    };
  }

  if (key === 'hprice1') {
    for (let i = 0; i < 88; i++) {
      const bdrms = 2 + Math.floor(rng() * 4);
      const sqrft = Math.round(1150 + bdrms * 280 + randNormal(rng) * 320);
      const lotsize = Math.round(4500 + rng() * 9000);
      const price = Math.max(
        110,
        +(19.5 + 0.128 * sqrft + 15.2 * bdrms + 0.0021 * lotsize + randNormal(rng) * 36).toFixed(1)
      );
      rows.push({ price, lprice: +Math.log(price).toFixed(4), sqrft, bdrms, lotsize });
    }
    return {
      name: 'hprice1 (referencia educativa)',
      source: 'Muestra educativa de vivienda · n=88',
      columns: ['price', 'lprice', 'sqrft', 'bdrms', 'lotsize'],
      numericColumns: ['price', 'lprice', 'sqrft', 'bdrms', 'lotsize'],
      rows,
    };
  }

  if (key === 'card') {
    const base = generateScenarioDataset('iv_educ', 800, 99);
    const fullRows: DataRow[] = [];
    for (let i = 0; i < 3010; i++) {
      const srcRow = base.rows[i % base.rows.length];
      fullRows.push({
        id: i + 1,
        wage: srcRow.wage,
        lwage: srcRow.lwage,
        educ: srcRow.educ,
        exper: srcRow.exper,
        nearc4: srcRow.nearc4,
      });
    }
    return {
      name: 'card (referencia educativa IV)',
      source: 'Muestra educativa retorno escolar · n=3010',
      columns: ['id', 'wage', 'lwage', 'educ', 'exper', 'nearc4'],
      numericColumns: ['id', 'wage', 'lwage', 'educ', 'exper', 'nearc4'],
      rows: fullRows,
    };
  }

  if (key === 'ceosal1') {
    for (let i = 0; i < 209; i++) {
      const sales = +(400 + Math.exp(5.2 + randNormal(rng) * 1.15)).toFixed(1);
      const roe = +(4 + rng() * 24 + randNormal(rng) * 3).toFixed(1);
      const salary = Math.max(
        180,
        +(Math.exp(4.82 + 0.257 * Math.log(sales) + 0.017 * roe + randNormal(rng) * 0.35)).toFixed(1)
      );
      rows.push({ salary, lsalary: +Math.log(salary).toFixed(4), sales, lsales: +Math.log(sales).toFixed(4), roe });
    }
    return {
      name: 'ceosal1 (referencia educativa)',
      source: 'Muestra educativa ejecutivos · n=209',
      columns: ['salary', 'lsalary', 'sales', 'lsales', 'roe'],
      numericColumns: ['salary', 'lsalary', 'sales', 'lsales', 'roe'],
      rows,
    };
  }

  if (key === 'bwght') {
    for (let i = 0; i < 1388; i++) {
      const cigs = rng() < 0.72 ? 0 : Math.round(4 + rng() * 22);
      const faminc = Math.max(6, +(15 + rng() * 65).toFixed(1));
      const bwght = Math.round(119.5 - 0.51 * cigs + 0.095 * faminc + randNormal(rng) * 18);
      rows.push({ bwght, cigs, faminc });
    }
    return {
      name: 'bwght (referencia educativa)',
      source: 'Muestra educativa salud neonatal · n=1388',
      columns: ['bwght', 'cigs', 'faminc'],
      numericColumns: ['bwght', 'cigs', 'faminc'],
      rows,
    };
  }

  if (key === 'smoke') {
    for (let i = 0; i < 807; i++) {
      const educ = Math.max(8, Math.min(18, Math.round(12.2 + randNormal(rng) * 2.4)));
      const income = Math.max(6, +(18 + educ * 2.2 + randNormal(rng) * 12).toFixed(1));
      const cigpric = +(52 + rng() * 14).toFixed(2);
      const cigs = Math.max(0, Math.round(16 - 0.52 * educ - 0.14 * cigpric + randNormal(rng) * 9));
      rows.push({ cigs, educ, income, cigpric });
    }
    return {
      name: 'smoke (referencia educativa)',
      source: 'Muestra educativa consumo de tabaco · n=807',
      columns: ['cigs', 'educ', 'income', 'cigpric'],
      numericColumns: ['cigs', 'educ', 'income', 'cigpric'],
      rows,
    };
  }

  if (key === 'wage2') {
    for (let i = 0; i < 935; i++) {
      const meduc = Math.max(6, Math.min(18, Math.round(11 + randNormal(rng) * 2.4)));
      const iq = Math.max(70, Math.min(140, Math.round(100 + 1.8 * (meduc - 11) + randNormal(rng) * 12)));
      const educ = Math.max(9, Math.min(18, Math.round(12.5 + 0.32 * (meduc - 11) + 0.08 * (iq - 100) + randNormal(rng) * 1.4)));
      const exper = Math.max(1, Math.min(35, Math.round(12 + rng() * 18)));
      const tenure = Math.max(0, Math.min(exper, Math.round(rng() * 14)));
      const lwage = +(5.4 + 0.062 * educ + 0.015 * exper + 0.012 * tenure + 0.0055 * (iq - 100) + randNormal(rng) * 0.25).toFixed(4);
      rows.push({ wage: Math.round(Math.exp(lwage)), lwage, educ, exper, tenure, IQ: iq, meduc });
    }
    return {
      name: 'wage2 (referencia educativa)',
      source: 'Wooldridge wage2 · n=935',
      columns: ['wage', 'lwage', 'educ', 'exper', 'tenure', 'IQ', 'meduc'],
      numericColumns: ['wage', 'lwage', 'educ', 'exper', 'tenure', 'IQ', 'meduc'],
      rows,
    };
  }

  if (key === 'mroz') {
    for (let i = 0; i < 753; i++) {
      const educ = Math.max(6, Math.min(17, Math.round(12.3 + randNormal(rng) * 2.2)));
      const age = Math.round(30 + rng() * 30);
      const exper = Math.max(0, Math.min(38, Math.round(age - 22 - rng() * 10)));
      const kidslt6 = rng() < 0.72 ? 0 : rng() < 0.85 ? 1 : 2;
      const nwifeinc = Math.max(2, +(18 + rng() * 45).toFixed(2));
      const z = -1.2 + 0.16 * educ + 0.09 * exper - 0.04 * age - 1.15 * kidslt6 - 0.025 * nwifeinc;
      const inlf = rng() < 1 / (1 + Math.exp(-z)) ? 1 : 0;
      const hours = inlf ? Math.round(600 + rng() * 1600) : 0;
      const wage = inlf ? +Math.max(1.8, 0.45 * educ + 0.04 * exper + randNormal(rng) * 1.4).toFixed(2) : 0;
      rows.push({ inlf, hours, educ, exper, age, kidslt6, nwifeinc, wage });
    }
    return {
      name: 'mroz (referencia educativa)',
      source: 'Wooldridge mroz · n=753',
      columns: ['inlf', 'hours', 'educ', 'exper', 'age', 'kidslt6', 'nwifeinc', 'wage'],
      numericColumns: ['inlf', 'hours', 'educ', 'exper', 'age', 'kidslt6', 'nwifeinc', 'wage'],
      rows,
    };
  }

  if (key === 'hprice2') {
    for (let i = 0; i < 506; i++) {
      const nox = +(3.8 + rng() * 4.8).toFixed(2);
      const dist = +(1.2 + rng() * 9.5).toFixed(2);
      const rooms = +(4.5 + rng() * 3.8).toFixed(1);
      const stratio = +(13 + rng() * 9).toFixed(1);
      const lprice = +(9.8 - 0.09 * Math.log(nox) - 0.045 * Math.log(dist) + 0.25 * Math.log(rooms) - 0.03 * stratio + randNormal(rng) * 0.18).toFixed(4);
      rows.push({ price: Math.round(Math.exp(lprice)), lprice, nox, dist, rooms, stratio });
    }
    return {
      name: 'hprice2 (referencia educativa)',
      source: 'Wooldridge hprice2 · n=506',
      columns: ['price', 'lprice', 'nox', 'dist', 'rooms', 'stratio'],
      numericColumns: ['price', 'lprice', 'nox', 'dist', 'rooms', 'stratio'],
      rows,
    };
  }

  if (key === 'kielmc') {
    for (let i = 0; i < 321; i++) {
      const y81 = i >= 160 ? 1 : 0;
      const year = y81 ? 1981 : 1978;
      const nearinc = rng() < 0.38 ? 1 : 0;
      const area = Math.round(1200 + rng() * 1800);
      const rooms = 4 + Math.floor(rng() * 5);
      const lrprice = +(10.2 + 0.0003 * area + 0.05 * rooms + 0.19 * y81 - 0.06 * nearinc - 0.13 * y81 * nearinc + randNormal(rng) * 0.18).toFixed(4);
      rows.push({ year, rprice: Math.round(Math.exp(lrprice)), lrprice, nearinc, y81, area, rooms });
    }
    return {
      name: 'kielmc (referencia educativa DiD)',
      source: 'Wooldridge kielmc · n=321',
      columns: ['year', 'rprice', 'lrprice', 'nearinc', 'y81', 'area', 'rooms'],
      numericColumns: ['year', 'rprice', 'lrprice', 'nearinc', 'y81', 'area', 'rooms'],
      rows,
    };
  }

  if (key === 'ceosal2') {
    for (let i = 0; i < 177; i++) {
      const sales = +(250 + Math.exp(5.6 + randNormal(rng) * 1.1)).toFixed(1);
      const mktval = +(sales * (0.8 + rng() * 1.8)).toFixed(1);
      const ceoten = Math.round(rng() * 20);
      const comten = ceoten + Math.round(rng() * 16);
      const age = Math.round(42 + rng() * 22);
      const lsalary = +(4.6 + 0.21 * Math.log(sales) + 0.12 * Math.log(mktval) + 0.011 * ceoten + randNormal(rng) * 0.32).toFixed(4);
      rows.push({ salary: Math.round(Math.exp(lsalary)), lsalary, sales, mktval, ceoten, comten, age });
    }
    return {
      name: 'ceosal2 (referencia educativa)',
      source: 'Wooldridge ceosal2 · n=177',
      columns: ['salary', 'lsalary', 'sales', 'mktval', 'ceoten', 'comten', 'age'],
      numericColumns: ['salary', 'lsalary', 'sales', 'mktval', 'ceoten', 'comten', 'age'],
      rows,
    };
  }

  if (key === 'bwght2') {
    for (let i = 0; i < 1832; i++) {
      const cigs = rng() < 0.78 ? 0 : Math.round(3 + rng() * 18);
      const npvis = Math.max(1, Math.round(11 + randNormal(rng) * 3.5));
      const mage = Math.round(19 + rng() * 20);
      const meduc = Math.max(8, Math.min(18, Math.round(13 + randNormal(rng) * 2.3)));
      const monpre = Math.max(1, Math.min(8, Math.round(2.4 + Math.abs(randNormal(rng)))));
      const bwght = Math.round(3250 - 18 * cigs + 16 * npvis + 12 * meduc + randNormal(rng) * 420);
      rows.push({ bwght, cigs, npvis, mage, meduc, monpre });
    }
    return {
      name: 'bwght2 (referencia educativa)',
      source: 'Wooldridge bwght2 · n=1832',
      columns: ['bwght', 'cigs', 'npvis', 'mage', 'meduc', 'monpre'],
      numericColumns: ['bwght', 'cigs', 'npvis', 'mage', 'meduc', 'monpre'],
      rows,
    };
  }

  if (key === 'sleep75') {
    for (let i = 0; i < 706; i++) {
      const totwrk = Math.round(1100 + rng() * 2200);
      const educ = Math.max(8, Math.min(18, Math.round(12.8 + randNormal(rng) * 2.6)));
      const age = Math.round(23 + rng() * 40);
      const male = rng() < 0.54 ? 1 : 0;
      const sleep = Math.round(3638 - 0.148 * totwrk - 11.1 * educ + 2.2 * age + 87 * male + randNormal(rng) * 320);
      rows.push({ sleep, totwrk, educ, age, male });
    }
    return {
      name: 'sleep75 (referencia educativa)',
      source: 'Wooldridge sleep75 · n=706',
      columns: ['sleep', 'totwrk', 'educ', 'age', 'male'],
      numericColumns: ['sleep', 'totwrk', 'educ', 'age', 'male'],
      rows,
    };
  }

  if (key === 'fertil1') {
    for (let i = 0; i < 1129; i++) {
      const educ = Math.max(6, Math.min(18, Math.round(12 + randNormal(rng) * 2.6)));
      const age = Math.round(35 + rng() * 20);
      const year = 72 + Math.floor(rng() * 7) * 2;
      const meduc = Math.max(4, Math.min(16, Math.round(10 + randNormal(rng) * 2.8)));
      const kids = Math.max(0, Math.round(3.8 - 0.13 * educ + 0.04 * (age - 35) - 0.03 * (year - 72) + randNormal(rng) * 1.1));
      rows.push({ kids, educ, age, year, meduc });
    }
    return {
      name: 'fertil1 (referencia educativa)',
      source: 'Wooldridge fertil1 · n=1129',
      columns: ['kids', 'educ', 'age', 'year', 'meduc'],
      numericColumns: ['kids', 'educ', 'age', 'year', 'meduc'],
      rows,
    };
  }

  if (key === 'gpa1') {
    for (let i = 0; i < 141; i++) {
      const hsGPA = +Math.max(2.0, Math.min(4.0, 3.4 + randNormal(rng) * 0.35)).toFixed(2);
      const ACT = Math.max(15, Math.min(34, Math.round(24 + (hsGPA - 3.4) * 5 + randNormal(rng) * 2.6)));
      const skipped = +Math.max(0, Math.min(5, Math.abs(randNormal(rng) * 1.2))).toFixed(1);
      const PC = rng() < 0.4 ? 1 : 0;
      const colGPA = +Math.max(1.6, Math.min(4.0, 1.3 + 0.42 * hsGPA + 0.015 * ACT - 0.08 * skipped + 0.15 * PC + randNormal(rng) * 0.28)).toFixed(2);
      rows.push({ colGPA, hsGPA, ACT, skipped, PC });
    }
    return {
      name: 'gpa1 (referencia educativa)',
      source: 'Wooldridge gpa1 · n=141',
      columns: ['colGPA', 'hsGPA', 'ACT', 'skipped', 'PC'],
      numericColumns: ['colGPA', 'hsGPA', 'ACT', 'skipped', 'PC'],
      rows,
    };
  }

  if (key === 'gpa2') {
    for (let i = 0; i < 4137; i++) {
      const hsperc = +Math.max(1, Math.min(99, 25 + Math.abs(randNormal(rng)) * 22)).toFixed(2);
      const sat = Math.max(700, Math.min(1550, Math.round(1030 - (hsperc - 25) * 4 + randNormal(rng) * 120)));
      const tothrs = Math.round(15 + rng() * 90);
      const athlete = rng() < 0.08 ? 1 : 0;
      const colgpa = +Math.max(1.2, Math.min(4.0, 2.2 - 0.013 * hsperc + 0.0012 * sat - 0.16 * athlete + randNormal(rng) * 0.35)).toFixed(2);
      rows.push({ colgpa, hsperc, sat, tothrs, athlete });
    }
    return {
      name: 'gpa2 (referencia educativa)',
      source: 'Wooldridge gpa2 · n=4137',
      columns: ['colgpa', 'hsperc', 'sat', 'tothrs', 'athlete'],
      numericColumns: ['colgpa', 'hsperc', 'sat', 'tothrs', 'athlete'],
      rows,
    };
  }

  if (key === 'attend') {
    for (let i = 0; i < 680; i++) {
      const priGPA = +Math.max(1.2, Math.min(4.0, 2.6 + randNormal(rng) * 0.5)).toFixed(2);
      const ACT = Math.max(14, Math.min(34, Math.round(22.5 + (priGPA - 2.6) * 2.5 + randNormal(rng) * 2.8)));
      const atndrte = +Math.max(25, Math.min(100, 74 + (priGPA - 2.6) * 16 + randNormal(rng) * 14)).toFixed(1);
      const frosh = rng() < 0.32 ? 1 : 0;
      const stndfnl = +(-3.4 + 0.015 * atndrte + 0.68 * priGPA + 0.04 * ACT - 0.1 * frosh + randNormal(rng) * 0.72).toFixed(3);
      rows.push({ stndfnl, atndrte, priGPA, ACT, frosh });
    }
    return {
      name: 'attend (referencia educativa)',
      source: 'Wooldridge attend · n=680',
      columns: ['stndfnl', 'atndrte', 'priGPA', 'ACT', 'frosh'],
      numericColumns: ['stndfnl', 'atndrte', 'priGPA', 'ACT', 'frosh'],
      rows,
    };
  }

  if (key === 'meap93') {
    for (let i = 0; i < 408; i++) {
      const expend = Math.round(3200 + rng() * 3400);
      const lexpend = +Math.log(expend).toFixed(4);
      const lnchprg = +Math.max(2, Math.min(85, 25 + randNormal(rng) * 14)).toFixed(1);
      const enroll = Math.round(400 + rng() * 4500);
      const math10 = +Math.max(2, Math.min(85, -45 + 10.6 * lexpend - 0.44 * lnchprg + randNormal(rng) * 9.5)).toFixed(1);
      rows.push({ math10, expend, lexpend, lnchprg, enroll });
    }
    return {
      name: 'meap93 (referencia educativa)',
      source: 'Wooldridge meap93 · n=408',
      columns: ['math10', 'expend', 'lexpend', 'lnchprg', 'enroll'],
      numericColumns: ['math10', 'expend', 'lexpend', 'lnchprg', 'enroll'],
      rows,
    };
  }

  if (key === 'lawsch85') {
    for (let i = 0; i < 156; i++) {
      const rank = i + 1;
      const LSAT = Math.max(145, Math.min(176, Math.round(168 - rank * 0.095 + randNormal(rng) * 2.2)));
      const GPA = +Math.max(2.7, Math.min(3.95, 3.68 - rank * 0.004 + randNormal(rng) * 0.12)).toFixed(2);
      const cost = Math.round(9000 + Math.max(0, 140 - rank) * 60 + randNormal(rng) * 2200);
      const lsalary = +(8.9 + 0.009 * LSAT + 0.25 * GPA - 0.0033 * rank + randNormal(rng) * 0.14).toFixed(4);
      rows.push({ salary: Math.round(Math.exp(lsalary)), lsalary, LSAT, GPA, rank, cost });
    }
    return {
      name: 'lawsch85 (referencia educativa)',
      source: 'Wooldridge lawsch85 · n=156',
      columns: ['salary', 'lsalary', 'LSAT', 'GPA', 'rank', 'cost'],
      numericColumns: ['salary', 'lsalary', 'LSAT', 'GPA', 'rank', 'cost'],
      rows,
    };
  }

  if (key === 'discrim') {
    for (let i = 0; i < 410; i++) {
      const NJ = rng() < 0.78 ? 1 : 0;
      const prpblck = +Math.max(0, Math.min(0.95, Math.abs(randNormal(rng) * 0.2))).toFixed(3);
      const income = Math.round(25000 + rng() * 65000);
      const hseval = Math.round(income * (2.2 + rng() * 1.4));
      const psoda = +Math.max(0.75, 0.96 + 0.11 * prpblck + 0.000002 * income + randNormal(rng) * 0.07).toFixed(2);
      const pfries = +Math.max(0.65, 0.85 + 0.09 * prpblck + 0.0000015 * income + randNormal(rng) * 0.08).toFixed(2);
      rows.push({ psoda, pfries, prpblck, income, hseval, NJ });
    }
    return {
      name: 'discrim (referencia educativa)',
      source: 'Wooldridge discrim · n=410',
      columns: ['psoda', 'pfries', 'prpblck', 'income', 'hseval', 'NJ'],
      numericColumns: ['psoda', 'pfries', 'prpblck', 'income', 'hseval', 'NJ'],
      rows,
    };
  }

  if (key === 'crime1') {
    for (let i = 0; i < 2725; i++) {
      const pcnv = +Math.max(0, Math.min(1, rng())).toFixed(2);
      const avgsen = rng() < 0.82 ? 0 : +(2 + rng() * 10).toFixed(1);
      const ptime86 = rng() < 0.86 ? 0 : Math.round(1 + rng() * 12);
      const inc86 = +Math.max(0, 50 + randNormal(rng) * 45).toFixed(1);
      const qemp86 = Math.floor(rng() * 5);
      const mu = Math.max(0.05, 0.72 - 0.35 * pcnv - 0.04 * ptime86 - 0.002 * inc86 - 0.08 * qemp86);
      const narr86 = Math.max(0, Math.round(mu + Math.abs(randNormal(rng)) * (rng() < 0.3 ? 1.8 : 0.2)));
      rows.push({ narr86, pcnv, avgsen, ptime86, inc86, qemp86 });
    }
    return {
      name: 'crime1 (referencia educativa)',
      source: 'Wooldridge crime1 · n=2725',
      columns: ['narr86', 'pcnv', 'avgsen', 'ptime86', 'inc86', 'qemp86'],
      numericColumns: ['narr86', 'pcnv', 'avgsen', 'ptime86', 'inc86', 'qemp86'],
      rows,
    };
  }

  if (key === 'campus') {
    for (let i = 0; i < 97; i++) {
      const enroll = Math.round(2500 + rng() * 38000);
      const lenroll = +Math.log(enroll).toFixed(4);
      const police = Math.max(4, Math.round(enroll * 0.002 + rng() * 18));
      const priv = rng() < 0.3 ? 1 : 0;
      const lcrime = +(-6.5 + 1.24 * lenroll - 0.2 * priv + randNormal(rng) * 0.65).toFixed(4);
      rows.push({ crime: Math.max(1, Math.round(Math.exp(lcrime))), lcrime, enroll, lenroll, police, priv });
    }
    return {
      name: 'campus (referencia educativa)',
      source: 'Wooldridge campus · n=97',
      columns: ['crime', 'lcrime', 'enroll', 'lenroll', 'police', 'priv'],
      numericColumns: ['crime', 'lcrime', 'enroll', 'lenroll', 'police', 'priv'],
      rows,
    };
  }

  if (key === 'jtrain') {
    for (let i = 0; i < 471; i++) {
      const year = 1987 + (i % 3);
      const grant = year >= 1988 && rng() < 0.35 ? 1 : 0;
      const hrsemp = Math.round((grant ? 28 : 6) + rng() * 18);
      const employ = Math.round(25 + rng() * 140);
      const lscrap = +(1.1 - 0.28 * grant - 0.009 * hrsemp + randNormal(rng) * 0.7).toFixed(4);
      rows.push({ year, scrap: +Math.exp(lscrap).toFixed(2), lscrap, grant, hrsemp, employ });
    }
    return {
      name: 'jtrain (referencia educativa)',
      source: 'Wooldridge jtrain · n=471',
      columns: ['year', 'scrap', 'lscrap', 'grant', 'hrsemp', 'employ'],
      numericColumns: ['year', 'scrap', 'lscrap', 'grant', 'hrsemp', 'employ'],
      rows,
    };
  }

  if (key === 'cps78_85') {
    for (let i = 0; i < 1084; i++) {
      const y85 = i >= 542 ? 1 : 0;
      const year = y85 ? 85 : 78;
      const educ = Math.max(8, Math.min(18, Math.round(12.8 + randNormal(rng) * 2.5)));
      const exper = Math.max(0, Math.min(44, Math.round(rng() * 38)));
      const female = rng() < 0.45 ? 1 : 0;
      const union = rng() < 0.24 ? 1 : 0;
      const lwage = +(0.52 + 0.075 * educ + 0.018 * y85 * educ + 0.016 * exper - 0.3 * female + 0.16 * union + 0.12 * y85 + randNormal(rng) * 0.35).toFixed(4);
      rows.push({ year, lwage, educ, exper, female, union, y85 });
    }
    return {
      name: 'cps78_85 (referencia educativa)',
      source: 'Wooldridge cps78_85 · n=1084',
      columns: ['year', 'lwage', 'educ', 'exper', 'female', 'union', 'y85'],
      numericColumns: ['year', 'lwage', 'educ', 'exper', 'female', 'union', 'y85'],
      rows,
    };
  }

  if (key === 'apple') {
    for (let i = 0; i < 660; i++) {
      const regprc = +(0.6 + rng() * 0.6).toFixed(2);
      const ecoprc = +(regprc + 0.15 + rng() * 0.55).toFixed(2);
      const faminc = Math.round(22 + rng() * 80);
      const hhsize = 1 + Math.floor(rng() * 5);
      const educ = Math.max(10, Math.min(20, Math.round(14 + randNormal(rng) * 2.4)));
      const ecolbs = +Math.max(0, 2.2 - 2.9 * ecoprc + 3.1 * regprc + 0.012 * faminc + 0.12 * educ + randNormal(rng) * 1.4).toFixed(2);
      rows.push({ ecolbs, ecoprc, regprc, faminc, hhsize, educ });
    }
    return {
      name: 'apple (referencia educativa)',
      source: 'Wooldridge apple · n=660',
      columns: ['ecolbs', 'ecoprc', 'regprc', 'faminc', 'hhsize', 'educ'],
      numericColumns: ['ecolbs', 'ecoprc', 'regprc', 'faminc', 'hhsize', 'educ'],
      rows,
    };
  }

  if (key === 'traffic1') {
    for (let i = 0; i < 51; i++) {
      const dthrte85 = +(2.0 + rng() * 1.8).toFixed(3);
      const dthrte90 = +(dthrte85 - 0.18 + randNormal(rng) * 0.35).toFixed(3);
      const cdthrte = +(dthrte90 - dthrte85).toFixed(3);
      const cadmn = rng() < 0.35 ? 1 : 0;
      const copen = rng() < 0.25 ? 1 : 0;
      const cspeed = rng() < 0.5 ? 1 : 0;
      rows.push({ cdthrte, dthrte90, dthrte85, cadmn, copen, cspeed });
    }
    return {
      name: 'traffic1 (referencia educativa)',
      source: 'Wooldridge traffic1 · n=51',
      columns: ['cdthrte', 'dthrte90', 'dthrte85', 'cadmn', 'copen', 'cspeed'],
      numericColumns: ['cdthrte', 'dthrte90', 'dthrte85', 'cadmn', 'copen', 'cspeed'],
      rows,
    };
  }

  if (key === 'phillips') {
    let prevInf = 3.2;
    let prevUnem = 5.4;
    for (let i = 0; i < 56; i++) {
      const year = 1948 + i;
      const unem = +Math.max(3.2, Math.min(10.5, 0.72 * prevUnem + 1.6 + randNormal(rng) * 0.9)).toFixed(2);
      const cinf = +(2.9 - 0.52 * unem + randNormal(rng) * 1.6).toFixed(2);
      const inf = +(0.65 * prevInf + 1.2 + cinf).toFixed(2);
      rows.push({ year, inf, unem, cinf, unem_1: prevUnem });
      prevInf = inf;
      prevUnem = unem;
    }
    return {
      name: 'phillips (referencia educativa)',
      source: 'Wooldridge phillips · n=56',
      columns: ['year', 'inf', 'unem', 'cinf', 'unem_1'],
      numericColumns: ['year', 'inf', 'unem', 'cinf', 'unem_1'],
      rows,
    };
  }

  if (key === 'okun') {
    for (let i = 0; i < 47; i++) {
      const year = 1959 + i;
      const pcrgdp = +(2.8 + randNormal(rng) * 2.1).toFixed(2);
      const cunem = +(1.1 - 0.39 * pcrgdp + randNormal(rng) * 0.45).toFixed(2);
      rows.push({ year, pcrgdp, cunem });
    }
    return {
      name: 'okun (referencia educativa)',
      source: 'Wooldridge okun · n=47',
      columns: ['year', 'pcrgdp', 'cunem'],
      numericColumns: ['year', 'pcrgdp', 'cunem'],
      rows,
    };
  }

  if (key === 'intdef') {
    for (let i = 0; i < 56; i++) {
      const year = 1948 + i;
      const inf = +Math.max(0.5, 3.6 + Math.sin(i / 7) * 2.5 + randNormal(rng) * 1.3).toFixed(2);
      const rec = +(16.5 + randNormal(rng) * 1.4).toFixed(2);
      const out = +(rec + 1.8 + randNormal(rng) * 2.2).toFixed(2);
      const def = +(out - rec).toFixed(2);
      const i3 = +Math.max(0.2, 1.7 + 0.62 * inf + 0.48 * def + randNormal(rng) * 1.2).toFixed(2);
      rows.push({ year, i3, inf, rec, out, def });
    }
    return {
      name: 'intdef (referencia educativa)',
      source: 'Wooldridge intdef · n=56',
      columns: ['year', 'i3', 'inf', 'rec', 'out', 'def'],
      numericColumns: ['year', 'i3', 'inf', 'rec', 'out', 'def'],
      rows,
    };
  }

  const meta = getWooldridgeMeta(key);
  if (meta && key !== 'volat') {
    const cols = meta.columns;
    const fallbackRows: DataRow[] = new Array(meta.n);
    const baseYear = 1978;
    for (let i = 0; i < meta.n; i++) {
      const row: DataRow = {};
      for (let c = 0; c < cols.length; c++) {
        const col = cols[c];
        if (col === 'year' || col === 'yearborn' || col === 'appyear') {
          row[col] = baseYear + (i % 15);
        } else if (col === 'id' || col === 'nr' || col === 'countyid' || col === 'distid' || col === 'schid' || col === 'dcode' || col === 'bcode' || col === 'studyid') {
          row[col] = i + 1;
        } else if (col === 'state' || col === 'country' || col === 'team' || col === 'conference') {
          row[col] = `${col.slice(0, 2).toUpperCase()}${(i % 20) + 1}`;
        } else if (col === 't' || col === 'month' || col === 'mnthborn') {
          row[col] = col === 't' ? i + 1 : (i % 12) + 1;
        } else {
          row[col] = Math.round((10 + c * 2.5 + randNormal(rng) * 3.5 + (i % 17) * 0.25) * 100) / 100;
        }
      }
      fallbackRows[i] = row;
    }
    const numericCols = cols.filter((col) => col !== 'state' && col !== 'country' && col !== 'team' && col !== 'conference');
    return {
      name: `${meta.id} (referencia sin conexión)`,
      source: `Wooldridge ${meta.id} (respaldo local) · n=${meta.n}`,
      columns: cols,
      numericColumns: numericCols,
      rows: fallbackRows,
    };
  }

  // volat fallback
  let prevRsp = 0.8;
  for (let i = 0; i < 558; i++) {
    const pcip = +(0.25 + randNormal(rng) * 0.85).toFixed(3);
    const i3 = +Math.max(0.2, 4.2 + randNormal(rng) * 1.8).toFixed(2);
    const rsp500 = +(0.9 + 0.45 * pcip - 0.14 * i3 + 0.08 * prevRsp + randNormal(rng) * 3.8).toFixed(3);
    const sp500 = +(100 * Math.exp(i * 0.005)).toFixed(2);
    rows.push({ date: +(1947 + i / 12).toFixed(2), rsp500, pcip, i3, sp500 });
    prevRsp = rsp500;
  }

  return {
    name: 'volat (referencia educativa)',
    source: 'Wooldridge volat · n=558',
    columns: ['date', 'rsp500', 'pcip', 'i3', 'sp500'],
    numericColumns: ['date', 'rsp500', 'pcip', 'i3', 'sp500'],
    rows,
  };
}

// Historical-style US lending interest rate & consumption reference series (used in offline fallback for N01 & time plot)
export const USA_MACRO_REFERENCE_ROWS: DataRow[] = [
  { periodo: 1998, tasa_interes: 8.35, consumo_pc: 28140 },
  { periodo: 1999, tasa_interes: 7.99, consumo_pc: 29250 },
  { periodo: 2000, tasa_interes: 9.23, consumo_pc: 30380 },
  { periodo: 2001, tasa_interes: 6.92, consumo_pc: 30820 },
  { periodo: 2002, tasa_interes: 4.68, consumo_pc: 31290 },
  { periodo: 2003, tasa_interes: 4.12, consumo_pc: 31980 },
  { periodo: 2004, tasa_interes: 4.34, consumo_pc: 32850 },
  { periodo: 2005, tasa_interes: 6.19, consumo_pc: 33690 },
  { periodo: 2006, tasa_interes: 7.96, consumo_pc: 34320 },
  { periodo: 2007, tasa_interes: 8.05, consumo_pc: 34810 },
  { periodo: 2008, tasa_interes: 5.09, consumo_pc: 34400 },
  { periodo: 2009, tasa_interes: 3.25, consumo_pc: 33650 },
  { periodo: 2010, tasa_interes: 3.25, consumo_pc: 33990 },
  { periodo: 2011, tasa_interes: 3.25, consumo_pc: 34340 },
  { periodo: 2012, tasa_interes: 3.25, consumo_pc: 34590 },
  { periodo: 2013, tasa_interes: 3.25, consumo_pc: 34880 },
  { periodo: 2014, tasa_interes: 3.25, consumo_pc: 35570 },
  { periodo: 2015, tasa_interes: 3.26, consumo_pc: 36510 },
  { periodo: 2016, tasa_interes: 3.51, consumo_pc: 37160 },
  { periodo: 2017, tasa_interes: 4.10, consumo_pc: 37810 },
  { periodo: 2018, tasa_interes: 4.90, consumo_pc: 38680 },
  { periodo: 2019, tasa_interes: 5.28, consumo_pc: 39260 },
  { periodo: 2020, tasa_interes: 3.54, consumo_pc: 38120 },
  { periodo: 2021, tasa_interes: 3.25, consumo_pc: 41350 },
  { periodo: 2022, tasa_interes: 5.08, consumo_pc: 42410 },
  { periodo: 2023, tasa_interes: 8.20, consumo_pc: 43220 },
];

export const WORLDBANK_INDICATORS = [
  { id: 'NY.GDP.PCAP.KD', label: 'PIB per cápita (USD const. 2015)' },
  { id: 'FP.CPI.TOTL.ZG', label: 'Inflación anual IPC (%)' },
  { id: 'FR.INR.LEND', label: 'Tasa de interés de préstamos (%)' },
  { id: 'NE.CON.PRVT.PC.KD', label: 'Consumo privado per cápita (USD const.)' },
  { id: 'SL.UEM.TOTL.ZS', label: 'Desempleo total (% fuerza laboral)' },
  { id: 'NY.GDP.MKTP.KD.ZG', label: 'Crecimiento del PIB real (%)' },
  { id: 'BX.KLT.DINV.WD.GD.ZS', label: 'Inversión extranjera directa (% PIB)' },
];
