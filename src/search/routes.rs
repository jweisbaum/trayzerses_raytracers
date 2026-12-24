//! Endpoint-relative geometry and receiver-dependent selection for homed rays.
use super::*;

/// Which verified paths may participate in link predictions and fitting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PathPolicy {
    /// Keep all alternatives and identify the strongest eligible ray.
    #[default]
    Automatic,
    OffGreatCircleOnly,
    GreatCircleOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathClass {
    GreatCircle,
    OffGreatCircle,
    /// The requested endpoints do not determine a unique great-circle plane.
    Indeterminate,
}

impl PathPolicy {
    pub fn accepts(self, class: PathClass) -> bool {
        matches!(
            (self, class),
            (Self::Automatic, _)
                | (Self::OffGreatCircleOnly, PathClass::OffGreatCircle)
                | (Self::GreatCircleOnly, PathClass::GreatCircle)
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OffGreatCircle {
    pub policy: PathPolicy,
    /// Inclusive threshold on the largest absolute cross-track excursion.
    pub threshold_km: f64,
    /// Half-width of the fine launch fan around each permitted arc.
    pub initial_span_deg: f64,
    /// Maximum departure from the reference bearing, up to 180 (full circle).
    pub max_span_deg: f64,
    pub az_step_deg: f64,
    pub adaptive: bool,
    /// Additional launch directions per arc for adaptive refinement.
    pub max_extra: usize,
}

impl Default for OffGreatCircle {
    fn default() -> Self {
        Self {
            policy: PathPolicy::Automatic,
            threshold_km: 5.,
            initial_span_deg: 15.,
            max_span_deg: 90.,
            az_step_deg: 3.,
            adaptive: true,
            max_extra: 256,
        }
    }
}

impl OffGreatCircle {
    pub(super) fn validate(self) -> Result<(), Error> {
        if !(self.threshold_km > 0. && self.threshold_km.is_finite())
            || !(0.0..=180.).contains(&self.max_span_deg)
            || !(0.0..=self.max_span_deg).contains(&self.initial_span_deg)
            || !(0.1..=180.).contains(&self.az_step_deg)
            || self.max_extra > 65_536
        {
            return Err(Error::Invalid("off-great-circle search"));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HopDeviation {
    /// Largest distance to each side, both non-negative, in travel direction.
    pub left_km: f64,
    pub right_km: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PathDeviation {
    pub class: PathClass,
    /// Positive to the left of the chosen arc, negative to the right.
    /// Undefined at antipodes, as are the two bearing offsets.
    pub peak_km: Option<f64>,
    /// Signed clockwise departures from the reference outward bearings.
    pub tx_offset_deg: Option<f64>,
    pub rx_offset_deg: Option<f64>,
    /// Empty if the endpoint plane is undefined.
    pub hops: Vec<HopDeviation>,
    /// Ground track minus the requested arc. Signed because the long arc is
    /// not the shortest route and because a landing can miss by a finite tolerance.
    pub excess_surface_km: f64,
}

fn wrap(deg: f64) -> f64 {
    (deg + 180.).rem_euclid(360.) - 180.
}

impl PathDeviation {
    /// Return the long-arc flag and displacement for a verified hit.
    /// Keep leg paths in a survey to measure 3D winding and peak deviation.
    pub fn measure(tx: Geo, rx: Geo, hit: &Hit, threshold: f64) -> (bool, Self) {
        let normal = tx.ecef(0.).unit().cross(rx.ecef(0.).unit());
        let defined = normal.norm() > 1e-12;
        let distance = tx.distance(rx);
        // Measure winding about the reference normal. A sufficiently bowed
        // short path can have a ground track longer than half the circumference.
        // Antipodes have two equal arcs. A tiny positive landing residual
        // must not turn an indeterminate route into a forbidden long path.
        let mut long = false;
        let mut n = if defined {
            normal.unit()
        } else {
            Vec3::default()
        };
        if defined && hit.surface_km >= PI * EARTH - hit.at.distance(rx) {
            let mut prev = tx.ecef(0.).unit();
            let mut angle = 0.;
            for p in hit.legs.iter().flat_map(|l| l.path.iter().chain([&l.end])) {
                let next = p.unit();
                angle += n
                    .dot(prev.cross(next))
                    .atan2(prev.dot(next) - n.dot(prev) * n.dot(next));
                prev = next;
            }
            long = angle < 0.;
        }
        let reference = if long {
            2. * PI * EARTH - distance
        } else {
            distance
        };
        let mut m = Self {
            class: PathClass::Indeterminate,
            tx_offset_deg: None,
            rx_offset_deg: None,
            peak_km: None,
            hops: Vec::new(),
            excess_surface_km: hit.surface_km - reference,
        };
        if !defined {
            return (long, m);
        }
        let reverse = if long { 180. } else { 0. };
        if long {
            n = -n;
        }
        m.tx_offset_deg = Some(wrap(hit.launch.az_deg - tx.bearing(rx) - reverse));
        m.rx_offset_deg = Some(wrap(hit.arrival.az_deg - rx.bearing(tx) - reverse));
        let mut peak: f64 = 0.;
        for leg in &hit.legs {
            let mut hop = HopDeviation::default();
            for p in leg.path.iter().chain([&leg.apex, &leg.end]) {
                let km = EARTH * n.dot(p.unit()).clamp(-1., 1.).asin();
                hop.left_km = hop.left_km.max(km);
                hop.right_km = hop.right_km.max(-km);
                if km.abs() > peak.abs() {
                    peak = km;
                }
            }
            m.hops.push(hop);
        }
        m.peak_km = Some(peak);
        m.class = if peak.abs() >= threshold {
            PathClass::OffGreatCircle
        } else {
            PathClass::GreatCircle
        };
        (long, m)
    }
}

/// Power of a single ray and of the incoherent sum over eligible modes and paths.
#[derive(Clone, Copy, Debug)]
pub struct LinkBudget {
    pub best_index: usize,
    pub strongest: Reading,
    pub combined: Reading,
    /// Differences from the strongest eligible great-circle ray on the same arc.
    /// Absent without such a reference.
    pub advantage_db: Option<f64>,
    pub extra_delay_ms: Option<f64>,
    pub extra_length_km: Option<f64>,
}

impl Connections {
    pub(super) fn select(
        &mut self,
        tx: &Station,
        rx: Option<&Station>,
        policy: PathPolicy,
        mhz: f64,
    ) {
        self.paths.retain(|p| policy.accepts(p.deviation.class));
        self.best = self.ranked(tx, rx, mhz).next().map(|(i, _)| i);
    }

    /// Index into paths is stable until the caller modifies the vector.
    pub fn best(&self) -> Option<&Connection> {
        self.paths.get(self.best?)
    }

    fn ranked(
        &self,
        tx: &Station,
        rx: Option<&Station>,
        mhz: f64,
    ) -> impl Iterator<Item = (usize, f64)> {
        let mut scores: Vec<_> = self
            .paths
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                let power = p.hit.dbm1(tx, rx, mhz)?;
                power.is_finite().then_some((i, power))
            })
            .collect();
        scores.sort_by(|&(i, a), &(j, b)| {
            let gc = |k: usize| self.paths[k].deviation.class == PathClass::GreatCircle;
            b.total_cmp(&a)
                .then_with(|| gc(j).cmp(&gc(i)))
                .then_with(|| self.paths[i].miss_km.total_cmp(&self.paths[j].miss_km))
        });
        scores.into_iter()
    }

    /// Re-score with the supplied service, including its remote station if present.
    pub fn link_budget(
        &self,
        tx: &Station,
        service: &Service,
        mhz: f64,
    ) -> Result<Option<LinkBudget>, Error> {
        if !(mhz > 0. && mhz <= 70.) {
            return Err(Error::Invalid("frequency"));
        }
        tx.validate(mhz)?;
        service.validate(mhz)?;
        let rx = service.remote.as_ref();
        let mut ranked = self.ranked(tx, rx, mhz);
        let Some((best_index, top)) = ranked.next() else {
            return Ok(None);
        };
        let best = &self.paths[best_index];
        let mut power = 0.;
        let mut reference = None;
        for (i, score) in std::iter::once((best_index, top)).chain(ranked) {
            let path = &self.paths[i];
            power += lin(score - top);
            if reference.is_none()
                && path.long_path == best.long_path
                && path.deviation.class == PathClass::GreatCircle
            {
                reference = Some((score, &path.hit));
            }
        }
        let noise = if service.direction == Direction::Inbound {
            tx.noise_figure_db
        } else {
            rx.and_then(|r| r.noise_figure_db)
        };
        Ok(Some(LinkBudget {
            best_index,
            strongest: service.reading(top, mhz, noise),
            combined: service.reading(top + db(power), mhz, noise),
            advantage_db: reference.map(|(score, _)| top - score),
            extra_delay_ms: reference.map(|(_, hit)| best.hit.delay_ms() - hit.delay_ms()),
            extra_length_km: reference.map(|(_, hit)| best.hit.length_km - hit.length_km),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn nominal_launch_and_apex_can_hide_a_lateral_excursion() {
        let tx = Station::at(Geo::new(0., 175.));
        let env = Chapman::default();
        let e = Engine::new(
            &env,
            Settings {
                max_hops: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let mut survey = e
            .survey(&tx, &[Launch::new(90., 12.)], &Control::default())
            .unwrap();
        let mut h = survey.traces[0].hits.remove(0);
        let rx = h.at;
        let leg = Arc::make_mut(&mut h.legs[0]);
        // Both ends, the apex, and both look directions remain on the equator.
        leg.path = vec![
            tx.at.ecef(0.),
            Geo::new(0.2, 177.).ecef(120.),
            leg.apex,
            Geo::new(-0.3, -172.).ecef(130.),
            leg.end,
        ];
        let (_, d) = PathDeviation::measure(tx.at, rx, &h, 5.);
        assert!(d.tx_offset_deg.unwrap().abs() < 1e-6);
        assert!(d.hops[0].left_km > 22. && d.hops[0].right_km > 33.);
        assert_eq!(d.class, PathClass::OffGreatCircle);
        let peak = -d.peak_km.unwrap();
        assert_eq!(peak, d.hops[0].right_km);
        assert_eq!(
            PathDeviation::measure(tx.at, rx, &h, peak).1.class,
            PathClass::OffGreatCircle
        );
        assert_eq!(
            PathDeviation::measure(tx.at, rx, &h, peak + 0.01).1.class,
            PathClass::GreatCircle
        );
    }
}
