//! Project each hit once. Bin faces in fixed azimuth strips so workers own
//! separate pixels. Preserve original triangle order at seams and shared edges.
use crate::map::{summarize, Contribution};
use crate::*;
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Vertex<'a> {
    h: &'a Hit,
    excursion: f64,
    x: f64,
    y: f64,
    local: Option<f64>,
    remote: Option<f64>,
    history: u32,
}
struct Face<'a> {
    v: [&'a Vertex<'a>; 3],
    x: [f64; 3],
    y: [f64; 3],
    det: f64,
}
fn bounds(a: [f64; 3]) -> (isize, isize) {
    (
        (a.into_iter().fold(f64::INFINITY, f64::min) - 0.5).ceil() as isize,
        (a.into_iter().fold(f64::NEG_INFINITY, f64::max) - 0.5).floor() as isize,
    )
}
fn span(a: [f64; 3]) -> f64 {
    a.into_iter().fold(f64::NEG_INFINITY, f64::max) - a.into_iter().fold(f64::INFINITY, f64::min)
}
impl<'a> Face<'a> {
    fn new(v: [&'a Vertex<'a>; 3], n: f64) -> Option<Self> {
        let x = v.map(|q| v[0].x + (q.x - v[0].x + n * 0.5).rem_euclid(n) - n * 0.5);
        let y = v.map(|q| q.y);
        let det = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]);
        let hops = v[0].h.hops;
        if det.abs() < 1e-10
            || span(x) > n * 0.3
            || span(v.map(|q| q.h.surface_km)) > 2000. * hops as f64
            || (0..hops).any(|i| span(v.map(|q| q.h.legs[i].apex.norm())) > 85.)
        {
            return None;
        }
        Some(Self { v, x, y, det })
    }
    fn paint(
        &self,
        j: isize,
        origin: &Station,
        inbound: bool,
        remote: &[bool],
        endpoint: Option<&Station>,
        filter: Option<OffGreatCircle>,
        cells: &mut [Vec<Contribution>],
    ) {
        let (lo, hi) = bounds(self.y);
        let a = j as f64 + 0.5 - self.x[0];
        let [u, v] = [self.x[1] - self.x[0], self.x[2] - self.x[0]];
        let [w, z] = [self.y[1] - self.y[0], self.y[2] - self.y[0]];
        let h = self.v.map(|q| q.h);
        let az0 = h[0].launch.az_deg;
        let angles = h.map(|q| az0 + (q.launch.az_deg - az0 + 180.).rem_euclid(360.) - 180.);
        let back = h[0].arrival.az_deg;
        let bearings = h.map(|q| back + (q.arrival.az_deg - back + 180.).rem_euclid(360.) - 180.);
        let hist = self.v[0].history;
        let end = (hi + 1).max(0).min(cells.len() as isize) as usize;
        for k in lo.max(0) as usize..end {
            let b = k as f64 + 0.5 - self.y[0];
            let r = (a * z - b * v) / self.det;
            let s = (u * b - w * a) / self.det;
            let t = 1. - r - s;
            if t < -1e-9 || r < -1e-9 || s < -1e-9 {
                continue;
            }
            let interp = |vs: [f64; 3]| t * vs[0] + r * vs[1] + s * vs[2];
            // Keep both sides of a threshold crossing to project the
            // entire face, then classify each arrival in receiver space.
            let class = if let Some(route) = filter {
                let km = interp(self.v.map(|v| v.excursion));
                let class = if !km.is_finite() {
                    PathClass::Indeterminate
                } else if km >= route.threshold_km {
                    PathClass::OffGreatCircle
                } else {
                    PathClass::GreatCircle
                };
                if !route.policy.accepts(class) {
                    continue;
                }
                class
            } else {
                PathClass::Indeterminate
            };
            let az = interp(angles).rem_euclid(360.);
            let launch = Launch::new(az, interp(h.map(|q| q.launch.el_deg)));
            let [Some(aa), Some(bb), Some(cc)] =
                self.v.map(|q| if remote[k] { q.remote } else { q.local })
            else {
                continue;
            };
            // Evaluate the pattern and horizon at the same interpolated
            // direction. A null or ridge can sit between fan vertices.
            let tx_h = match h.map(|q| q.tx_h) {
                [Some(x), Some(y), Some(z)] => Some(interp([x, y, z]).clamp(0., 1.)),
                _ => None,
            };
            let Some(gain) = origin.launch_gain(launch, tx_h) else {
                continue;
            };
            let arrival = interp(h.map(|q| q.arrival.el_deg));
            if remote[k]
                && endpoint.is_some_and(|site| {
                    !site.clears_terrain(Launch::new(interp(bearings), arrival))
                })
            {
                continue;
            }
            let cell = &mut cells[k];
            if cell.iter().any(|q| {
                q.hops == h[0].hops
                    && q.history == hist
                    && (q.launch.el_deg - launch.el_deg).abs() < 1e-6
                    && ((q.launch.az_deg - az + 180.).rem_euclid(360.) - 180.).abs() < 1e-5
            }) {
                continue;
            }
            let mut heights = (f64::INFINITY, f64::NEG_INFINITY);
            for leg in 0..h[0].hops {
                let height = interp(h.map(|q| q.legs[leg].apex.norm())) - EARTH;
                heights = (heights.0.min(height), heights.1.max(height));
            }
            cell.push(Contribution {
                launch,
                class,
                dbm: interp([aa, bb, cc]) + gain,
                hops: h[0].hops,
                history: hist,
                arrival: if inbound { launch.el_deg } else { arrival },
                delay: interp(h.map(|q| q.delay_ms())),
                tx_h,
                apex_span_km: heights,
                sub: h.iter().any(|q| q.substituted),
                approx: inbound || h.iter().any(|q| q.approximate || q.empirical),
            });
        }
    }
}
impl Engine<'_> {
    pub(crate) fn deposit_mesh(
        &self,
        station: &Station,
        service: &Service,
        grid: &Grid,
        traces: &[Trace],
        triangles: &[[usize; 3]],
        ctl: &Control,
    ) -> Result<Raster, Error> {
        let mhz = self.settings.mhz;
        let (cells, rejected_triangles) = self.reduce_mesh(
            station,
            service,
            grid,
            traces,
            triangles,
            None,
            ctl,
            |paths, noise| summarize(paths, service, mhz, noise),
        )?;
        Ok(Raster {
            mhz,
            grid: grid.clone(),
            origin: station.at,
            cells,
            incomplete: ctl.cancelled() || traces.iter().any(|q| !q.complete()),
            rejected_triangles,
            provenance: self.env.provenance(),
            inbound: service.direction == Direction::Inbound,
        })
    }
    pub(crate) fn reduce_mesh<T: Send + Default>(
        &self,
        station: &Station,
        service: &Service,
        grid: &Grid,
        traces: &[Trace],
        triangles: &[[usize; 3]],
        projection: Option<ArcProjection<'_>>,
        ctl: &Control,
        reduce: impl Fn(Vec<Contribution>, Option<f64>) -> T + Sync,
    ) -> Result<(Vec<T>, usize), Error> {
        let freq = self.settings.mhz;
        station.validate(freq)?;
        service.validate(freq)?;
        if traces.iter().any(|t| !t.matches(self, station)) {
            return Err(Error::Invalid("survey engine or site mismatch"));
        }
        let n = grid.columns as f64;
        let inbound = service.direction == Direction::Inbound;
        let isotropic = Station::at(station.at);
        let remote_gain = service.remote.as_ref().map(Station::without_terrain);
        let nodes: Vec<Vec<_>> = traces
            .par_iter()
            .enumerate()
            .map(|(i, tr)| {
                if ctl.cancelled() {
                    return vec![];
                }
                tr.hits
                    .iter()
                    .enumerate()
                    .map(|(j, h)| {
                        let (bearing, distance, excursion) = match projection {
                            Some(arc) if self.settings.geometry == Geometry::Volume => {
                                let (long, km) = arc.deviations[i][j];
                                let bearing = station.at.bearing(h.at);
                                let distance = station.at.distance(h.at);
                                if long == arc.long_path {
                                    (bearing, distance, km)
                                } else {
                                    // Continue the selected endpoint coordinates
                                    // beyond the antipode. These vertices can
                                    // bracket a pixel but cannot land inside it.
                                    (
                                        (bearing + 180.).rem_euclid(360.),
                                        std::f64::consts::TAU * EARTH - distance,
                                        km,
                                    )
                                }
                            }
                            // Unwrap a vertical sweep in its own launch plane.
                            // Opposite sides of the antipode bracket the outer
                            // cells even though their landing bearings flip.
                            Some(arc) if arc.long_path => (
                                (h.launch.az_deg + 180.).rem_euclid(360.),
                                std::f64::consts::TAU * EARTH - h.surface_km,
                                0.,
                            ),
                            Some(_) => (h.launch.az_deg, h.surface_km, 0.),
                            None => (station.at.bearing(h.at), station.at.distance(h.at), 0.),
                        };
                        Vertex {
                            h,
                            excursion,
                            x: bearing * n / 360.,
                            y: distance * grid.ranges as f64 / grid.radius_km,
                            local: h.dbm1(&isotropic, None, freq),
                            remote: remote_gain
                                .as_ref()
                                .and_then(|s| h.dbm1(&isotropic, Some(s), freq)),
                            history: h.history.iter().fold(0u32, |acc, m| {
                                acc.wrapping_mul(2) + u32::from(*m == Mode::X)
                            }),
                        }
                    })
                    .collect()
            })
            .collect();
        let mut rejected = 0;
        let mut bins: Vec<Vec<(usize, isize)>> = vec![Vec::new(); grid.columns];
        let mut faces = Vec::new();
        for &[a, b, c] in triangles {
            if ctl.cancelled() {
                break;
            }
            for (i, p) in nodes[a].iter().enumerate() {
                let find = |id: usize| {
                    nodes[id]
                        .get(i)
                        .filter(|q| q.h.history == p.h.history)
                        .or_else(|| nodes[id].iter().find(|q| q.h.history == p.h.history))
                };
                let (Some(q), Some(r)) = (find(b), find(c)) else {
                    continue;
                };
                let Some(face) = Face::new([p, q, r], n) else {
                    rejected += 1;
                    continue;
                };
                let (front, back) = bounds(face.y);
                if back < 0 || front >= grid.ranges as isize {
                    continue;
                }
                let (lo, hi) = bounds(face.x);
                if lo > hi {
                    continue;
                }
                for j in lo..=hi {
                    bins[j.rem_euclid(grid.columns as isize) as usize].push((faces.len(), j));
                }
                faces.push(face);
            }
        }
        let done = AtomicUsize::new(0);
        let mut cells = Vec::new();
        cells.resize_with(grid.columns * grid.ranges, T::default);
        cells
            .par_chunks_mut(grid.ranges)
            .zip(bins)
            .enumerate()
            .for_each(|(col, (output, bin))| {
                if ctl.cancelled() {
                    return;
                }
                let mut buf = vec![Vec::new(); grid.ranges];
                let mut remote = vec![false; grid.ranges];
                if let Some(r) = &service.remote {
                    for (k, near) in remote.iter_mut().enumerate() {
                        *near = r.at.distance(grid.point(station.at, col, k)) <= 2.;
                    }
                }
                for (idx, j) in bin {
                    if ctl.cancelled() {
                        return;
                    }
                    faces[idx].paint(
                        j,
                        station,
                        inbound,
                        &remote,
                        service.remote.as_ref(),
                        projection.map(|p| p.off_gc),
                        &mut buf,
                    );
                }
                for (k, v) in buf.into_iter().enumerate() {
                    let noise = if inbound {
                        station.noise_figure_db
                    } else if remote[k] {
                        service.remote.as_ref().and_then(|b| b.noise_figure_db)
                    } else {
                        None
                    };
                    output[k] = reduce(v, noise);
                }
                ctl.report(
                    Stage::Raster,
                    done.fetch_add(1, Ordering::Relaxed) + 1,
                    grid.columns,
                );
            });
        ctl.report(
            if ctl.cancelled() {
                Stage::Cancelled
            } else {
                Stage::Complete
            },
            done.load(Ordering::Relaxed),
            grid.columns,
        );
        Ok((cells, rejected))
    }
}
