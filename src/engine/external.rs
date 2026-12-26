//! Batched forward integration supplied by a caller. Flight owns all physical
//! transitions between legs, including the exact same reflection and scoring
//! logic as a native solver. No foreign code constructs a Trace.
use super::*;

#[derive(Clone, Copy, Debug)]
pub struct ExternalLaunch {
    pub start: Vec3,
    pub direction: Vec3,
    pub mode: Mode,
    pub hop: usize,
}

pub trait ExternalSolver: Send + Sync {
    fn propagate(
        &self,
        env: &dyn Medium,
        settings: &Settings,
        launches: &[ExternalLaunch],
        ctl: &Control,
    ) -> Result<Vec<Leg>, Error>;
}

impl Leg {
    /// The application validates all physical fields before submission.
    pub fn external(stop: Stop, end: Vec3, direction: Vec3, path: Vec<Vec3>) -> Self {
        Self {
            stop,
            end,
            direction,
            apex: end,
            path,
            length_km: 0.,
            group_km: 0.,
            phase_km: 0.,
            range_km: 0.,
            steps: 0,
            absorption_db: None,
            spreading_km: None,
            approximate: false,
            substituted: false,
            arrival_mode: None,
            tube: None,
        }
    }
}

impl Engine<'_> {
    pub(super) fn failed_external(
        &self,
        station: &Station,
        launch: Launch,
        ctl: &Control,
        s: &Settings,
    ) -> Trace {
        let direction = station.at.direction(launch.az_deg, launch.el_deg);
        let mut trace = Flight::new(self, station, launch, s, None, direction).result;
        trace.stops.push(if ctl.cancelled() {
            Stop::Cancelled
        } else {
            Stop::Numerical
        });
        trace
    }

    pub(super) fn external_batch(
        &self,
        station: &Station,
        launches: &[Launch],
        ctl: &Control,
        s: &Settings,
        branch: Option<&[Mode]>,
    ) -> Result<Vec<Trace>, Error> {
        let solver = self.env.external().ok_or(Error::Unsupported)?;
        let ctx = Context {
            env: self.env,
            settings: s,
            control: ctl,
            tables: &self.tables,
        };
        let mut flights: Vec<_> = launches
            .iter()
            .map(|&l| {
                Flight::new(
                    self,
                    station,
                    l,
                    s,
                    branch,
                    station.at.direction(l.az_deg, l.el_deg),
                )
            })
            .collect();
        let mut active: Vec<_> = (0..flights.len()).collect();
        while !active.is_empty() {
            if ctl.cancelled() {
                return Err(Error::Cancelled);
            }
            let mut nodes = Vec::new();
            let mut inputs = Vec::new();
            for i in active.drain(..) {
                let f = &mut flights[i];
                // Schedule both O/X roots together before their descendants.
                while let Some(n) = f.pop(ctl, s) {
                    inputs.push(ExternalLaunch {
                        start: n.p,
                        direction: n.d,
                        mode: n.mode,
                        hop: n.prior.map_or(1, |p| f.result.hits[p].hops + 1),
                    });
                    nodes.push((i, n));
                }
            }
            if inputs.is_empty() {
                break;
            }
            let legs = solver.propagate(self.env, s, &inputs, ctl)?;
            if legs.len() != nodes.len() {
                return Err(Error::Invalid("external leg count"));
            }
            for ((i, n), leg) in nodes.into_iter().zip(legs) {
                let f = &mut flights[i];
                f.accept(n, leg, &ctx, branch);
                if !f.pending.is_empty() && active.last() != Some(&i) {
                    active.push(i);
                }
            }
            ctl.report(Stage::Trace, launches.len() - active.len(), launches.len());
        }
        Ok(flights.into_iter().map(|f| f.result).collect())
    }
}
