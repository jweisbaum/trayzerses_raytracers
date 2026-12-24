use crate::*;
use std::f64::consts::{PI, TAU};
use std::fmt::Write;

/// A north-up, equidistant polar plot. Each wedge is a run of cells in a
/// single SNR class. Unknown support stays grey at all zoom levels.
pub fn snr_svg(map: &Raster, subtitle: &str) -> Result<String, Error> {
    let g = &map.grid;
    if g.columns.checked_mul(g.ranges) != Some(map.cells.len()) || g.columns < 4 || g.ranges == 0 {
        return Err(Error::Invalid("raster dimensions"));
    }
    let colors = [
        "#dce3eb", "#26326c", "#3d579d", "#367fb2", "#33aba9", "#75c898", "#c9df7c", "#f6cf61",
        "#eb8c40", "#bc4439",
    ];
    let bins = [-20., -10., 0., 10., 20., 30., 40., 50.];
    let mut tracks = vec![String::new(); colors.len()];
    let radius = 323.;
    let radial = radius / g.ranges as f64;
    let classify = |i: usize| {
        map.cells[i]
            .as_ref()
            .map_or(0, |c| 1 + bins.partition_point(|v| *v <= c.reading.snr_db))
    };
    for col in 0..g.columns {
        let th = TAU * col as f64 / g.columns as f64 - PI / 2.;
        let (dy, dx) = th.sin_cos();
        let (ey, ex) = (th + TAU / g.columns as f64).sin_cos();
        let mut start = 0;
        while start < g.ranges {
            let class = classify(col * g.ranges + start);
            let mut end = start + 1;
            while end < g.ranges && classify(col * g.ranges + end) == class {
                end += 1
            }
            let r = radial * start as f64;
            let u = radial * end as f64;
            if class > 0 {
                let t = &mut tracks[class];
                write!(
                    t,
                    "M{:.2},{:.2}L{:.2},{:.2}A{u:.2},{u:.2} 0 0 1 {:.2},{:.2}L{:.2},{:.2}",
                    dx * r,
                    dy * r,
                    dx * u,
                    dy * u,
                    ex * u,
                    ey * u,
                    ex * r,
                    ey * r
                )
                .unwrap();
                if r > 0. {
                    write!(t, "A{r:.2},{r:.2} 0 0 0 {:.2},{:.2}", dx * r, dy * r).unwrap()
                }
                t.push('Z');
            }
            start = end;
        }
    }
    let subtitle = subtitle
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;");
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1130 885" width="1130" height="885">
<title>HF propagation · Signal to noise ratio</title>
<rect width="1130" height="885" fill="#f7fafc"/>
<style>text{{font:16px system-ui,sans-serif;fill:#1c3953}}.meta{{font-size:14px;fill:#526e82}}.head{{font-size:31px;font-weight:650}}.tag{{font-weight:650;font-size:13px;letter-spacing:1.4px;fill:#146969}}</style>
<text x="46" y="47" class="tag">HF PROPAGATION     /     {}</text>
<text x="46" y="94" class="head">Signal-to-noise ratio</text><text x="46" y="124">{subtitle}</text>
<g transform="translate(393,511)"><circle r="323" fill="#dce3eb"/>
"##,
        if map.inbound { "INBOUND" } else { "OUTBOUND" }
    );
    for (track, fill) in tracks.iter().zip(colors).skip(1) {
        writeln!(
            svg,
            r#"<path fill="{fill}" stroke="{fill}" stroke-width="0.48" d="{track}"/>"#
        )
        .unwrap();
    }
    for i in 1..=4 {
        let r = radius * i as f64 / 4.;
        writeln!(svg,r##"<circle r="{r}" fill="none" stroke="#142f42" stroke-opacity=".37" stroke-width="1.1"/>"##).unwrap();
    }
    for i in 0..12 {
        let a = TAU * i as f64 / 12.;
        let (s, c) = a.sin_cos();
        let caption = match i {
            0 => "N".into(),
            3 => "E".into(),
            6 => "S".into(),
            9 => "W".into(),
            _ => format!("{}°", 30 * i),
        };
        writeln!(svg,r##"<path d="M0,0 L{:.2},{:.2}" stroke="#ffffff" stroke-opacity=".48" stroke-dasharray="3 5"/><text x="{:.2}" y="{:.2}" text-anchor="middle">{caption}</text>"##,s*radius,-c*radius,s*348.,-c*348.+5.).unwrap()
    }
    svg.push_str(
        r##"<circle r="5" fill="#132f46" stroke="white" stroke-width="2"/></g>
<rect x="790" y="169" width="301" height="667" rx="14" fill="white" stroke="#d9e3ed"/>
<text x="818" y="205" class="tag">SNR IN DECIBELS</text>"##,
    );
    let labels = [
        "No sampled path",
        "Below −20",
        "−20 to −10",
        "−10 to 0",
        "0 to 10",
        "10 to 20",
        "20 to 30",
        "30 to 40",
        "40 to 50",
        "50 and above",
    ];
    for j in 0..colors.len() {
        let i = colors.len() - j - 1;
        let y = 227 + 30 * j;
        writeln!(svg,r#"<rect x="818" y="{y}" rx="3" width="43" height="22" fill="{}"/><text x="878" y="{}">{}</text>"#,colors[i],y+17,labels[i]).unwrap();
    }
    let n = map.cells.iter().flatten().count();
    writeln!(
        svg,
        r##"<text x="818" y="564" class="tag">GROUND DISTANCE</text>
<text x="818" y="594">{:.0} km per ring</text><text x="818" y="619">{:.0} km to outer edge</text>
<text x="818" y="667" class="tag">STATION</text><text x="818" y="697">{:.3}° lat, {:.3}° lon</text>
<text x="818" y="744" class="tag">SAMPLED COVERAGE</text>
<text x="818" y="774">{n} of {} cells</text><text x="818" y="801" class="meta">{}</text>
</svg>"##,
        g.radius_km / 4.,
        g.radius_km,
        map.origin.lat,
        map.origin.lon,
        map.cells.len(),
        if map.incomplete {
            "Partial trace"
        } else {
            "Interpolated between launches"
        }
    )
    .unwrap();
    Ok(svg)
}
