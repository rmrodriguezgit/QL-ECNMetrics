use std::io::{self, BufRead};

#[derive(Debug)]
struct Fit {
    slope: f64,
    intercept: f64,
    r2: f64,
    rmse: f64,
    hc3: Option<f64>,
}

fn fit(data: &[(f64, f64)]) -> Result<Fit, &'static str> {
    if data.len() < 3 {
        return Err("Se necesitan al menos tres pares válidos.");
    }
    let n = data.len() as f64;
    let mx = data.iter().map(|p| p.0).sum::<f64>() / n;
    let my = data.iter().map(|p| p.1).sum::<f64>() / n;
    let mut xx = 0.;
    let mut xy = 0.;
    let mut yy = 0.;
    for &(x, y) in data {
        xx += (x - mx).powi(2);
        xy += (x - mx) * (y - my);
        yy += (y - my).powi(2);
    }
    if xx == 0. || yy == 0. {
        return Err("Ambas variables deben tener variación.");
    }
    let slope = xy / xx;
    let intercept = my - slope * mx;
    let mut sse = 0.;
    let mut variance = Some(0.);
    for &(x, y) in data {
        let e = (y - my) - slope * (x - mx);
        sse += e * e;
        let h = 1. / n + (x - mx).powi(2) / xx;
        variance = if h >= 1. - 1e-12 {
            None
        } else {
            variance.map(|v| v + ((x - mx) / xx * e / (1. - h)).powi(2))
        };
    }
    let r2 = 1. - sse / yy;
    let rmse = (sse / n).sqrt();
    if ![xx, yy, slope, intercept, r2, rmse]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err("Escala numérica fuera de rango.");
    }
    Ok(Fit {
        slope,
        intercept,
        r2,
        rmse,
        hc3: variance.map(f64::sqrt).filter(|v| v.is_finite()),
    })
}

fn main() -> Result<(), &'static str> {
    let mut data = Vec::new();
    for line in io::stdin().lock().lines() {
        let line = line.map_err(|_| "Lectura inválida")?;
        let (x, y) = line.split_once(' ').ok_or("Par inválido")?;
        data.push((
            x.parse().map_err(|_| "X inválida")?,
            y.parse().map_err(|_| "Y inválida")?,
        ));
    }
    let Fit {
        slope,
        intercept,
        r2,
        rmse,
        hc3,
    } = fit(&data)?;
    let se = hc3.map(|v| v.to_string()).unwrap_or_else(|| "null".into());
    println!(r#"{{"slope":{slope},"intercept":{intercept},"r2":{r2},"rmse":{rmse},"hc3":{se}}}"#);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_line() {
        let m = fit(&[(0., 1.), (1., 3.), (2., 5.)]).unwrap();
        assert_eq!(
            (m.intercept, m.slope, m.r2, m.rmse, m.hc3),
            (1., 2., 1., 0., Some(0.))
        );
    }
    #[test]
    fn robust_error() {
        let m = fit(&[(-1., 1.), (0., 0.), (1., 3.)]).unwrap();
        assert!((m.hc3.unwrap() - 8f64.sqrt()).abs() < 1e-12);
        assert!((m.r2 - 3. / 7.).abs() < 1e-12);
    }
    #[test]
    fn singular_cases() {
        assert!(fit(&[(1., 2.), (1., 3.), (1., 4.)]).is_err());
        assert!(fit(&[(1., 2.), (2., 3.)]).is_err());
        assert_eq!(fit(&[(1., 2.), (1., 3.), (2., 4.)]).unwrap().hc3, None);
    }
}
