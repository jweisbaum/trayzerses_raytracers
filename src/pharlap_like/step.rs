//! Adaptive Bogacki–Shampine 5(4) from the dashboard's pharlap/maths.rs.
//! Autonomous ODEs here need only a derivative at each stage. Reject after
//! k6 when possible and reuse k1 on every retry. A const-sized state keeps
//! all stages on the stack, with a separate specialization per geometry.
use crate::Stop;

/// Lower bound for adaptive retries in group distance (0.1 m).
pub(super) const MIN_STEP_KM: f64 = 0.0001;

#[inline]
pub(super) fn step<const N: usize>(
    y: &mut [f64; N],
    h: &mut f64,
    max_h: f64,
    tol: f64,
    weights: &[f64; N],
    mut rhs: impl FnMut(&[f64; N]) -> Result<[f64; N], Stop>,
) -> Result<f64, Stop> {
    let k1 = rhs(y)?;
    let mut dt = (*h).min(max_h);
    if !dt.is_finite() || dt <= 0. {
        return Err(Stop::Numerical);
    }
    let floor = dt.min(MIN_STEP_KM);
    let mut temp = [0.; N];
    loop {
        // The first embedded estimator uses just stages 1,3,4,5,6.
        macro_rules! stage {
            ($($coef:expr => $k:ident),*) => {{
                for i in 0..N {
                    temp[i]= y[i] + dt*(0.0 $(+ $coef * $k[i])*);
                }
                rhs(&temp)?
            }}
        }
        let k2 = stage!(1./6. => k1);
        let k3 = stage!(2./27. => k1, 4./27. => k2);
        let k4 =
            stage!(0.13338192419825073 => k1, -0.47230320699708456 => k2, 0.7674927113702624 => k3);
        let k5 = stage!(0.22895622895622897 => k1,-0.36363636363636365 => k2,0.2937062937062937 => k3,0.5076405076405076 => k4);
        let k6 = stage!(0.026500355113636364 => k1, 0.23011363636363635 => k2,0.10772747760052448 => k3,0.1602190777972028 => k4,0.225439453125 => k5);
        let mut err2 = 0.;
        for i in 0..N {
            let err = weights[i]
                * (-0.00234375 * k1[i] + 0.0103760754048583 * k3[i] - 0.016490384615384615 * k4[i]
                    + 0.018984375 * k5[i]
                    - 0.010526315789473684 * k6[i]);
            err2 += err * err;
        }
        if !err2.is_finite() {
            return Err(Stop::Numerical);
        }
        // The original PHaRLAP error metric is a weighted derivative norm.
        // At full step in a smooth region avoid a fractional power.
        let tol2 = tol * tol;
        *h = if dt >= max_h && err2 < 0.17 * tol2 {
            max_h
        } else {
            let scale = (0.84 * (tol2 / err2.max(1e-100)).powf(0.1)).clamp(0.1, 10.);
            (scale * dt).clamp(floor, max_h)
        };
        if err2 > tol2 && dt > floor {
            dt = *h;
            continue;
        }
        let k7 = stage!(0.18159821692916506 => k1,-0.38707982536247293 => k2,0.41288268560074054 => k3,0.6409913191253497 => k4,-1.0121439383514517 => k5,1.1637515420586695 => k6);
        let k8 = stage!(0.07279265873015874 => k1,0.28662437773692473 => k3,0.19513621794871794 => k4,0.008638392857142857 => k5,0.3595655806182122 => k6,0.07724277210884353 => k7);
        for i in 0..N {
            y[i] += dt
                * (0.07084476451760402 * k1[i]
                    + 0.2956730769230769 * k3[i]
                    + 0.17965747482208388 * k4[i]
                    + 0.029861111111111113 * k5[i]
                    + 0.3462886755067825 * k6[i]
                    + 0.07176240133870539 * k7[i]
                    + 0.005912495780636172 * k8[i]);
        }
        return if y.iter().all(|v| v.is_finite()) {
            Ok(dt)
        } else {
            Err(Stop::Numerical)
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn controls_error_and_retries_without_advancing_state() {
        let mut state = [0., 1.];
        let mut h = 2.;
        let mut t = 0.;
        let mut probes = 0;
        while t < 2. {
            let dt = step(&mut state, &mut h, 2. - t, 1e-9, &[1., 1.], |&[a, b]| {
                probes += 1;
                Ok([b, -a])
            })
            .unwrap();
            if t == 0. {
                assert!(dt < 2. && probes > 8)
            }
            t += dt;
        }
        assert!((state[0] - 2f64.sin()).abs() < 1e-8);
        assert!((state[1] - 2f64.cos()).abs() < 1e-8);
    }
}
