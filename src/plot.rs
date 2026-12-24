//! Dependency-free rendering of a single bearing in height vs. surface distance.
use crate::{Error, Leg, Stop, Survey, EARTH};
use std::fmt::Write;

const LEFT: f64 = 96.;
const BASE: f64 = 526.;
const WIDTH: f64 = 1056.;
const HEIGHT: f64 = 388.;

fn ticks(limit: f64, count: f64) -> impl Iterator<Item = (f64, String)> {
    let raw = limit / count;
    let unit = 10f64.powf(raw.log10().floor());
    let spacing = [1., 2., 2.5, 5., 10.]
        .into_iter()
        .map(|v| v * unit)
        .find(|&v| v >= raw)
        .unwrap_or(10. * unit);
    let precision = (-(spacing * 2.).log10().floor() + 1.).max(0.) as usize;
    (0..=count as usize)
        .map(move |i| i as f64 * spacing)
        .take_while(move |n| *n <= limit * 1.00000001)
        .map(move |n| {
            let label = format!("{n:.precision$}");
            let label = if label.contains('.') {
                label.trim_end_matches('0').trim_end_matches('.')
            } else {
                &label
            };
            (n / limit, label.to_owned())
        })
}

/// Draw a single-bearing launch fan from a survey with retained paths.
/// Distance follows the ground projection of each saved ECEF segment, so
/// longitude wrap and repeated hops leave the horizontal axis continuous.
/// Axis limits clip the view without changing any stored ray coordinates.
pub fn section_svg(survey: &Survey, max_km: f64, max_height_km: f64) -> Result<String, Error> {
    if ![max_km, max_height_km]
        .iter()
        .all(|n| (1e-6..=1e8).contains(n))
    {
        return Err(Error::Invalid("section dimensions"));
    }
    let first = survey
        .traces
        .first()
        .ok_or(Error::Missing("section traces"))?;
    let bearing = first.launch.az_deg.rem_euclid(360.);
    if !bearing.is_finite()
        || survey.traces.iter().any(|t| {
            let delta = (t.launch.az_deg - bearing).to_radians();
            !delta.is_finite() || delta.sin().atan2(delta.cos()).abs() > 1e-8
        })
    {
        return Err(Error::Invalid("section requires one bearing"));
    }
    let launches = survey.traces.len();
    let status = if survey.cancelled {
        "  ·  cancelled"
    } else if survey.traces.iter().any(|t| !t.complete()) {
        "  ·  partial"
    } else {
        ""
    };
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="620" viewBox="0 0 1200 620" role="img" aria-labelledby="title subtitle">
<title id="title">Ionospheric ray paths</title>
<desc id="subtitle">Altitude above spherical Earth against accumulated ground distance. Bearing {bearing:.2} degrees, {launches} launches{status}.</desc>
<defs>
<clipPath id="window"><rect x="96" y="138" width="1056" height="389"/></clipPath>
<linearGradient id="sky" x2="0" y2="1"><stop stop-color="#eaf1f8"/><stop offset="1" stop-color="#f9fcfe"/></linearGradient>
<style>
text{{font:15px system-ui,sans-serif;fill:#42566b;font-variant-numeric:tabular-nums}}
.label{{font-size:13px;font-weight:650;letter-spacing:1.7px;fill:#007875}}
.title{{font-weight:680;font-size:32px;fill:#10273f}}
.axis{{font-weight:550;fill:#243e57}}
.grid{{stroke:#ccdae5;stroke-width:1}}
.return{{stroke:#007575}}
.escape{{stroke:#bd590d}}
.partial{{stroke:#68599e;stroke-dasharray:5 4}}
</style>
</defs>
<rect width="1200" height="620" fill="#fff"/>
<text x="96" y="38" class="label">HF PROPAGATION</text>
<text x="96" y="78" class="title">Ionospheric ray paths</text>
<text x="1152" y="77" text-anchor="end">Bearing {bearing:.2}°  ·  Launches {launches}{status}</text>
<text x="96" y="115" class="axis">Altitude (km)</text>
<g stroke-width="3">
<path class="return" d="M704 110h28"/><path class="escape" d="M880 110h28"/><path class="partial" d="M1030 110h28"/>
</g>
<text x="741" y="115">Ground return</text><text x="917" y="115">Escape</text><text x="1067" y="115">Incomplete</text>
<rect x="96" y="138" width="1056" height="388" fill="url(#sky)"/>
"##
    );
    for (t, label) in ticks(max_km, 10.) {
        let x = LEFT + WIDTH * t;
        writeln!(svg,r#"<path class="grid" d="M{x:.2} 138V526"/><text text-anchor="middle" x="{x:.2}" y="555">{label}</text>"#).unwrap();
    }
    for (t, label) in ticks(max_height_km, 7.) {
        let y = BASE - HEIGHT * t;
        writeln!(svg,r#"<path class="grid" d="M96 {y:.2}H1152"/><text text-anchor="end" x="81" y="{:.2}">{label}</text>"#,y+5.).unwrap();
    }
    let opacity = if launches > 40 { 0.55 } else { 0.85 };
    writeln!(svg,r#"<g clip-path="url(#window)" fill="none" stroke-width="1.55" stroke-linejoin="round" stroke-opacity="{opacity}">"#).unwrap();
    let mut plotted = false;
    for trace in &survey.traces {
        let mut draw = |leg: &Leg, mut range: f64, hop: usize| -> Result<(), Error> {
            if leg.path.len() < 2 || range > max_km {
                return Ok(());
            }
            let (class, label) = match leg.stop {
                Stop::Ground => ("return", "Ground return"),
                Stop::Escape => ("escape", "Escape"),
                _ => ("partial", "Incomplete"),
            };
            write!(svg, r#"<path class="{class}" d="M"#).unwrap();
            let mut prev = leg.path[0];
            for &p in &leg.path {
                range += EARTH * prev.cross(p).norm().atan2(prev.dot(p));
                let x = LEFT + WIDTH * range / max_km;
                let y = BASE - HEIGHT * (p.norm() - EARTH) / max_height_km;
                if !x.is_finite() || !y.is_finite() || p.norm() == 0. {
                    return Err(Error::Invalid("ray samples"));
                }
                write!(svg, "{x:.2},{y:.2} ").unwrap();
                prev = p;
                if range > max_km {
                    break;
                }
            }
            writeln!(
                svg,
                r#""><title>{label} · {:.2}° elevation · hop {hop}</title></path>"#,
                trace.launch.el_deg
            )
            .unwrap();
            plotted = true;
            Ok(())
        };
        // Hits contain cumulative histories. Each final leg occurs once.
        for hit in &trace.hits {
            if let Some(leg) = hit.legs.last() {
                draw(leg, (hit.surface_km - leg.range_km).max(0.), hit.hops)?;
            }
        }
        // An escaping branch can start at a previous ground reflection.
        for leg in &trace.exits {
            let Some(&origin) = leg.path.first() else {
                continue;
            };
            let parent = trace.hits.iter().find(|h| {
                h.legs
                    .last()
                    .is_some_and(|p| (p.end - origin).norm() < 1e-6)
            });
            let (range, hop) = parent.map_or((0., 1), |h| (h.surface_km, h.hops + 1));
            draw(leg, range, hop)?;
        }
    }
    if !plotted {
        return Err(Error::Missing("section paths"));
    }
    svg.push_str(
        r##"</g>
<path d="M96 526H1152" stroke="#42566b" stroke-width="1.5"/>
<text class="axis" x="624" y="593" text-anchor="middle">Ground distance (km)</text>
</svg>"##,
    );
    Ok(svg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::*;
    fn fan(paths: bool) -> Survey {
        let medium = Chapman::default();
        let engine = Engine::new(
            &medium,
            Settings {
                paths,
                method: Method::G,
                max_hops: 2,
                ..Default::default()
            },
        )
        .unwrap();
        engine
            .survey(
                &Station::at(Geo::new(45., 179.)),
                &[Launch::new(90., 10.), Launch::new(90., 85.)],
                &Control::default(),
            )
            .unwrap()
    }
    #[test]
    fn repeated_hops_and_escape() {
        let rays = fan(true);
        let svg = section_svg(&rays, 6000., 500.).unwrap();
        assert_eq!(svg.matches("Ground return ·").count(), 2);
        assert!(svg.contains("Escape · 85.00° elevation · hop 1"));
        let x = LEFT + WIDTH * rays.traces[0].hits[0].surface_km / 6000.;
        assert!(svg.contains(&format!("d=\"M{x:.2},526.00")));
        assert!(svg.ends_with("</svg>"));
    }
    #[test]
    fn input_guards() {
        assert!(section_svg(&fan(false), 6000., 500.).is_err());
        let mut rays = fan(true);
        assert!(section_svg(&rays, 0., 500.).is_err());
        rays.traces[1].launch.az_deg = 20.;
        assert!(section_svg(&rays, 6000., 500.).is_err());
    }
}
