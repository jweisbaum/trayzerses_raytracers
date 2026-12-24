//! Dormand-Prince 5(4) pair, FSAL, with the quartic continuous extension
//! for event location. Independent variable is group range in kilometres.
use super::*;

#[derive(Clone, Copy)]
pub(super) struct State<const N: usize> {
    pub r: Vec3,
    pub p: Vec3,
    pub length: f64,
    pub phase: f64,
    pub range: f64,
    pub loss: f64,
    pub columns: [Column; N],
}

impl<const N: usize> State<N> {
    pub fn zero() -> Self {
        Self {
            r: Vec3::default(),
            p: Vec3::default(),
            length: 0.,
            phase: 0.,
            range: 0.,
            loss: 0.,
            columns: [Column::default(); N],
        }
    }
    #[inline]
    fn plus(mut self, d: Self, h: f64) -> Self {
        self.r = self.r + d.r * h;
        self.p = self.p + d.p * h;
        self.phase += h * d.phase;
        self.length += h * d.length;
        self.range += h * d.range;
        self.loss += h * d.loss;
        for i in 0..N {
            self.columns[i].dr = self.columns[i].dr + d.columns[i].dr * h;
            self.columns[i].dp = self.columns[i].dp + d.columns[i].dp * h;
        }
        self
    }
    #[inline]
    fn advance(self, h: f64, k: &[Self; 7], coefficients: &[(usize, f64)]) -> Self {
        coefficients
            .iter()
            .fold(self, |s, &(i, a)| s.plus(k[i], h * a))
    }
    fn norm(self, reference: Self) -> f64 {
        // Do not let the 6371 km offset or a growing group delay dilute
        // either the local position or wave-normal tolerance.
        let mut err = self
            .p
            .norm()
            .max(self.r.norm() / 100.)
            .max(self.phase.abs() / 200.)
            .max(self.length.abs() / 200.)
            .max(self.range.abs() / 200.);
        if self.loss.is_finite() {
            err = err.max(self.loss.abs() / 10.)
        }
        for i in 0..N {
            let j = reference.columns[i];
            err = err.max(self.columns[i].dr.norm() / (100. + j.dr.norm()));
            err = err.max(self.columns[i].dp.norm() / (1. + j.dp.norm()));
        }
        err
    }
}

pub(super) struct Step<const N: usize> {
    pub end: State<N>,
    pub next: State<N>,
    pub error: f64,
    pub residual: f64,
    start: State<N>,
    h: f64,
    k: [State<N>; 7],
}

impl<const N: usize> Step<N> {
    // r1 + t (r2 + (1-t) (r3 + t (r4 + (1-t) r5)))
    pub fn at(&self, t: f64) -> State<N> {
        let u = 1. - t;
        let mut y = self
            .start
            .plus(self.end.plus(self.start, -1.), t * t * (3. - 2. * t));
        y = y
            .plus(self.k[0], self.h * t * u * u)
            .plus(self.next, -self.h * t * t * u);
        y.advance(
            self.h * t * t * u * u,
            &self.k,
            &[
                (0, -12715105075. / 11282082432.),
                (2, 87487479700. / 32700410799.),
                (3, -10690763975. / 1880347072.),
                (4, 701980252875. / 199316789632.),
                (5, -1453857185. / 822651844.),
                (6, 69997945. / 29380423.),
            ],
        )
    }
    pub fn event(&self, upper: f64, reached: impl Fn(State<N>) -> bool) -> f64 {
        let (mut lo, mut hi) = (0., upper);
        for _ in 0..36 {
            let t = (lo + hi) * 0.5;
            if reached(self.at(t)) {
                hi = t
            } else {
                lo = t
            }
        }
        (lo + hi) * 0.5
    }
}

impl Solver<'_> {
    pub(super) fn step<const N: usize>(
        &self,
        y: State<N>,
        initial: State<N>,
        h: f64,
    ) -> Result<Step<N>, Stop> {
        let mut k = [initial; 7];
        k[1] = self.rhs(y.advance(h, &k, &[(0, 1. / 5.)]))?.0;
        k[2] = self
            .rhs(y.advance(h, &k, &[(0, 3. / 40.), (1, 9. / 40.)]))?
            .0;
        k[3] = self
            .rhs(y.advance(h, &k, &[(0, 44. / 45.), (1, -56. / 15.), (2, 32. / 9.)]))?
            .0;
        k[4] = self
            .rhs(y.advance(
                h,
                &k,
                &[
                    (0, 19372. / 6561.),
                    (1, -25360. / 2187.),
                    (2, 64448. / 6561.),
                    (3, -212. / 729.),
                ],
            ))?
            .0;
        k[5] = self
            .rhs(y.advance(
                h,
                &k,
                &[
                    (0, 9017. / 3168.),
                    (1, -355. / 33.),
                    (2, 46732. / 5247.),
                    (3, 49. / 176.),
                    (4, -5103. / 18656.),
                ],
            ))?
            .0;
        let end = y.advance(
            h,
            &k,
            &[
                (0, 35. / 384.),
                (2, 500. / 1113.),
                (3, 125. / 192.),
                (4, -2187. / 6784.),
                (5, 11. / 84.),
            ],
        );
        let (next, residual) = self.rhs(end)?;
        k[6] = next;
        let difference = State::zero().advance(
            h,
            &k,
            &[
                (0, 71. / 57600.),
                (2, -71. / 16695.),
                (3, 71. / 1920.),
                (4, -17253. / 339200.),
                (5, 22. / 525.),
                (6, -1. / 40.),
            ],
        );
        let error = difference.norm(end);
        if !error.is_finite()
            || !end.phase.is_finite()
            || !end.length.is_finite()
            || !end.range.is_finite()
            || end.columns.iter().any(|j| !j.dr.finite() || !j.dp.finite())
        {
            return Err(Stop::Numerical);
        }
        Ok(Step {
            end,
            next,
            residual,
            error,
            start: y,
            h,
            k,
        })
    }
}
