use crate::radio::lin;
use crate::*;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Network {
    Wspr,
    Rbn,
    Psk,
}
#[derive(Debug, Clone)]
pub struct Report {
    pub network: Network,
    pub utc: i64,
    pub tx: Station,
    pub rx: Station,
    pub khz: f64,
    pub power_dbm: Option<f64>,
    pub snr_db: Option<f64>,
    pub count: u32,
    /// Combined locator and receiver uncertainty, km.
    pub uncertainty_km: f64,
}
#[derive(Debug)]
pub struct Candidate {
    pub connection: Connection,
    pub required_w: f64,
    pub snr_residual_db: Option<f64>,
    /// Lower is better. Relative ranking, not a probability.
    pub cost: f64,
}
#[derive(Debug)]
pub struct Fit {
    pub alternatives: Vec<Candidate>,
    pub ambiguous: bool,
    pub limited: bool,
    pub aggregate: bool,
    pub provenance: String,
    pub utc: i64,
}

// Evidence is specific to a report, even when the propagation calculation
// can be reused. Do all station and carrier checks before launching a batch.
struct Evidence<'a> {
    report: &'a Report,
    service: Service,
    observed_snr: Option<f64>,
}

impl<'a> Evidence<'a> {
    fn new(r: &'a Report, service: &Service, f: f64) -> Result<Self, Error> {
        if !r.khz.is_finite()
            || (r.khz - 1000. * f).abs() > 1e-6
            || r.count == 0
            || !r.uncertainty_km.is_finite()
            || r.uncertainty_km <= 0.
            || r.snr_db.is_some_and(|p| !p.is_finite())
            || r.power_dbm.is_some_and(|p| !p.is_finite())
        {
            return Err(Error::Invalid("report metadata or carrier mismatch"));
        }
        r.rx.validate(f)?;
        r.tx.validate(f)?;
        if r.tx.at.distance(r.rx.at) < 1e-4 {
            return Err(Error::Invalid("coincident endpoints"));
        }
        // The report supplies the receiver and direction. Borrow its
        // station and pattern directly when applying the link budget.
        let mut s = Service {
            direction: Direction::Outbound,
            remote: None,
            ..*service
        };
        if r.network == Network::Wspr {
            s.bandwidth_hz = 2500.
        }
        s.watts = 1.;
        let observed_snr = match (r.network, r.count, r.power_dbm, r.snr_db) {
            (Network::Wspr, 1, Some(power), Some(snr)) => {
                // A round trip through dBm can lift 1500 W a few ulps
                // above the supported maximum. Check the limit in dBm.
                let watts = lin(power - 30.);
                if power > 30. + 10. * 1500_f64.log10() || watts == 0. {
                    return Err(Error::Invalid("reported power"));
                }
                s.watts = watts.min(1500.);
                Some(snr)
            }
            _ => None,
        };
        s.validate(f)?;
        Ok(Self {
            report: r,
            service: s,
            observed_snr,
        })
    }

    fn score(self, set: Connections, f: f64, mut advance: impl FnMut(usize) -> bool) -> Fit {
        let r = self.report;
        let s = self.service;
        let mut choices: Vec<Candidate> = Vec::with_capacity(4);
        let mut limited = set.limited;
        for (k, connection) in set.paths.into_iter().enumerate() {
            if !advance(k + 1) {
                limited = true;
                break;
            }
            // The engine, stations and service were validated once above.
            let Some(dbm) = connection.hit.dbm1(&r.tx, Some(&r.rx), f) else {
                continue;
            };
            let read = s.reading(dbm, f, r.rx.noise_figure_db);
            let residual = self.observed_snr.map(|v| read.snr_db - v);
            let position = (connection.miss_km / r.uncertainty_km).powi(2);
            let cost = position
                + if let Some(e) = residual {
                    let x = e.abs() / s.sigma_db.max(1.);
                    if x <= 1. {
                        0.5 * x * x
                    } else {
                        x - 0.5
                    }
                } else {
                    read.required_w.max(1e-30).log10()
                };
            // Keep the best three. Inserting after equal costs preserves
            // the stable ordering of the original connection search.
            let pos = choices.partition_point(|v| !v.cost.total_cmp(&cost).is_gt());
            if pos >= 3 {
                continue;
            }
            choices.insert(
                pos,
                Candidate {
                    connection,
                    required_w: read.required_w,
                    snr_residual_db: residual,
                    cost,
                },
            );
            choices.truncate(3);
        }
        let ambiguous = choices.len() > 1 && choices[1].cost - choices[0].cost < 0.5;
        Fit {
            alternatives: choices,
            aggregate: r.count > 1,
            ambiguous,
            limited,
            provenance: set.provenance,
            utc: r.utc,
        }
    }
}

impl Engine<'_> {
    /// Score exact-frequency report paths. For an aggregate, the timestamp
    /// and frequency are representative, so no absolute SNR evidence is used.
    pub fn fit(
        &self,
        r: &Report,
        service: &Service,
        options: Search,
        ctl: &Control,
    ) -> Result<Fit, Error> {
        if self.settings.method == Method::J {
            return Err(Error::Unsupported);
        }
        let f = self.settings.mhz;
        let evidence = Evidence::new(r, service, f)?;
        let bounded = ctl.child().with_timeout(std::time::Duration::from_secs(29));
        let set = self.connect_station(&r.tx, &r.rx, options, &bounded)?;
        let total = set.paths.len();
        let mut fit = evidence.score(set, f, |done| {
            ctl.report(Stage::Fit, done, total);
            !ctl.cancelled()
        });
        let cancelled = ctl.cancelled();
        fit.limited |= cancelled || bounded.cancelled();
        ctl.report(
            if cancelled {
                Stage::Cancelled
            } else {
                Stage::Complete
            },
            total,
            total,
        );
        Ok(fit)
    }

    /// Fit reports in input order against this engine's one carrier and
    /// immutable medium snapshot. UTC separates searches but does not select
    /// a different snapshot. Use separate engines for different conditions.
    ///
    /// Reports at one epoch with identical transmitter coordinates and height
    /// share a connection search. Antennas, horizons, noise and evidence are
    /// evaluated separately for each link. Stage::Fit counts scored reports.
    /// The caller's deadline applies to the entire batch. Cancellation returns
    /// Error::Cancelled without a partial vector. Use fit for a single report
    /// with a built-in 29 second search budget.
    pub fn fit_batch(
        &self,
        reports: &[Report],
        service: &Service,
        options: Search,
        ctl: &Control,
    ) -> Result<Vec<Fit>, Error> {
        if self.settings.method == Method::J {
            return Err(Error::Unsupported);
        }
        let total = reports.len();
        let f = self.settings.mhz;
        ctl.report(Stage::Prepare, 0, total);
        let cancelled = |done| {
            ctl.report(Stage::Cancelled, done, total);
            Error::Cancelled
        };
        if ctl.cancelled() {
            return Err(cancelled(0));
        }

        // Group in first-observation order. Normalize signed zero only.
        // Nearby sites and different transmitter heights remain distinct.
        let bits = |x: f64| if x == 0. { 0 } else { x.to_bits() };
        let mut groups: Vec<Vec<(usize, Evidence<'_>)>> = Vec::new();
        let mut by_site = std::collections::HashMap::new();
        for (index, report) in reports.iter().enumerate() {
            if ctl.cancelled() {
                return Err(cancelled(0));
            }
            let evidence = Evidence::new(report, service, f)?;
            let tx = &report.tx;
            let key = (
                report.utc,
                bits(tx.at.lat),
                bits(tx.at.lon),
                bits(tx.height_m),
            );
            let group = *by_site.entry(key).or_insert_with(|| {
                groups.push(Vec::new());
                groups.len() - 1
            });
            groups[group].push((index, evidence));
        }

        // Prevent nested terminal events or candidate counts being mistaken
        // for completed reports. Keep per-search trace/refinement updates.
        let progress = ctl.clone();
        let nested = ctl.child().on_progress(move |p| {
            let stage = match p.stage {
                Stage::Complete | Stage::Cancelled => return,
                Stage::Fit => Stage::Refine,
                other => other,
            };
            progress.report(stage, p.done, p.total);
        });
        if reports.is_empty() {
            service.validate(f)?;
            self.connect_batch(&Station::default(), &[], options, &nested)?;
        }

        let mut results: Vec<Option<Fit>> = (0..total).map(|_| None).collect();
        let mut done = 0;
        for group in groups {
            if ctl.cancelled() {
                return Err(cancelled(done));
            }
            let tx = &group[0].1.report.tx;
            let targets: Vec<_> = group.iter().map(|(_, e)| e.report.rx.at).collect();
            let sets = match self.connect_batch(&tx.without_terrain(), &targets, options, &nested) {
                Err(Error::Cancelled) => return Err(cancelled(done)),
                other => other?,
            };
            for ((index, evidence), set) in group.into_iter().zip(sets) {
                let fit = evidence.score(set, f, |_| !ctl.cancelled());
                if ctl.cancelled() {
                    return Err(cancelled(done));
                }
                results[index] = Some(fit);
                done += 1;
                ctl.report(Stage::Fit, done, total);
            }
        }
        if ctl.cancelled() {
            return Err(cancelled(done));
        }
        let out = results
            .into_iter()
            .map(|fit| fit.expect("one fit per connection set"))
            .collect();
        ctl.report(Stage::Complete, done, total);
        Ok(out)
    }
}
