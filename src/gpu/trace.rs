//! Forward preview, group range as the independent variable. Coordinates
//! and travel integrals use compensated updates. Native grid lookup differentiates
//! the same monotone tensor product as the native CPU grid.
//! Status 2 checkpoints a live flight. Status 0 requests GPU refinement.
kernels! { [
    // Split each increment at a binary quantum. The high words are
    // exact multiples of this quantum, and the next step consumes the
    // low words. Ordinary Kahan sums can be reassociated away on Metal.
    fn high(x:f32, scale:f32) -> f32 {
        (x * scale + 0.5f32).floor() / scale
    }
    fn cubic(a: f32, b: f32, c: f32, d: f32, t: f32) -> f32 {
        let s = 1.0f32 - t;
        b + (c - b) * t * t * (3.0f32 - 2.0f32 * t) + t * s * (s * a - t * d)
    }
    fn derivative(a: f32, b: f32, c: f32, d: f32, t: f32) -> f32 {
        let s = 1.0f32 - t;
        (c - b) * 6.0f32 * t * s + s * (1.0f32 - 3.0f32 * t) * a + t * (3.0f32 * t - 2.0f32) * d
    }
    fn slope(u: f32, v: f32) -> f32 {
        let mut m = 0.0f32;
        if u * v > 0.0f32 { m = 2.0f32 * u * v / (u + v); }
        m
    }
    // Differentiate the harmonic slope limiter along an inner axis.
    fn tangent(u: f32, v: f32, du: f32, dv: f32) -> f32 {
        let mut m = 0.0f32;
        if u * v > 0.0f32 {
            let a = v / (u + v);
            let b = u / (u + v);
            m = 2.0f32 * (a * a * du + b * b * dv);
        }
        m
    }
    fn along(a: f32, b: f32, c: f32, d: f32, da: f32, db: f32, dc: f32, dd: f32, t: f32) -> f32 {
        cubic(tangent(b-a, c-b, db-da, dc-db), db, dc, tangent(c-b, d-c, dc-db, dd-dc), t)
    }
    fn vert(scene: &[f32], k: usize, dh: f32, t: f32) -> f32 {
        cubic(dh * scene[k+1usize], scene[k], scene[k+2usize], dh * scene[k+3usize], t)
    }
    fn vert_d(scene: &[f32], k: usize, dh: f32, t: f32) -> f32 {
        derivative(dh * scene[k+1usize], scene[k], scene[k+2usize], dh * scene[k+3usize], t) / dh
    }
    fn interp(scene: &[f32], k: usize, q: usize, nx: usize, ax: f32, ay: f32) -> f32 {
        let a = scene[k] + ax * (scene[k + nx] - scene[k]);
        let b = scene[k + q] + ax * (scene[k + q + nx] - scene[k + q]);
        a + ay * (b - a)
    }
    fn magnetic(scene: &[f32], k: usize, row: usize, plane: usize, u: f32, v: f32, w: f32) -> f32 {
        let a = interp(scene, k, row, 3usize, u, v);
        let b = interp(scene, k + plane, row, 3usize, u, v);
        a + w * (b - a)
    }
    fn contraction(scene: &[f32], k: usize, a: f32, b: f32, c: f32) -> f32 {
        a * scene[k] + b * scene[k + 1usize] + c * scene[k + 2usize]
    }
    // The dashboard's four-point section interpolant and its derivative
    // with respect to the local fraction. Both are linear in the knots.
    fn blend(a: f32, b: f32, c: f32, d: f32, t: f32) -> f32 {
        let first = c - b;
        let left = first - (b - a);
        let right = (d - c) - first;
        let curvature = left + (right - left) * t * t * (3.0f32 - 2.0f32 * t);
        b + (first + curvature * (0.5f32 * (t - 1.0f32))) * t
    }
    fn slope4(a: f32, b: f32, c: f32, d: f32, t: f32) -> f32 {
        let first = c - b;
        let left = first - (b - a);
        let right = (d - c) - first;
        let curvature = left + (right - left) * t * t * (3.0f32 - 2.0f32 * t);
        let u = t * (1.0f32 - t);
        first + (t - 0.5f32) * curvature - 3.0f32 * (right - left) * u * u
    }
    fn height4(scene: &[f32], k: usize, t: f32) -> f32 {
        blend(scene[k], scene[k + 1usize], scene[k + 2usize], scene[k + 3usize], t)
    }
    fn radial4(scene: &[f32], k: usize, t: f32) -> f32 {
        slope4(scene[k], scene[k + 1usize], scene[k + 2usize], scene[k + 3usize], t)
    }
]
    pub fn kernel(scene: &[f32], inputs: &[f32], output: &mut [f32]) {
        let offset = ABSOLUTE_POS * 58usize;
        if offset < inputs.len() {
            // Eight launch values, a 44-word checkpoint the plane normal and the range limit.
            let stride = output.len() / (inputs.len() / 58usize);
            let dest = ABSOLUTE_POS * stride;
            let mut plot = dest + 44usize;
            let mut peak = 0.0f32;
            let coleman = scene[13usize] == 1.0f32;
            let haselgrove = scene[13usize] == 2.0f32;
            let earth = 6371.009f32;
            let ox = inputs[offset];
            let mut rx = 0.0f32;
            let oy = inputs[offset + 1usize];
            let mut ry = 0.0f32;
            let oz = inputs[offset + 2usize];
            let mut rz = 0.0f32;
            let mut px = inputs[offset + 3usize];
            let mut py = inputs[offset + 4usize];
            let mut pz = inputs[offset + 5usize];
            let mode = inputs[offset + 6usize];
            let state = offset + 8usize;
            let mhz = inputs[offset + 56usize];
            let scale_y = scene[4usize] / mhz;
            let scale_x = scale_y * scale_y;
            let mut cap = inputs[offset + 57usize] * (-inputs[state]).max(0.015625f32).min(1.0f32);
            let mut dt = cap;
            let mut last_err = 0.0f32;
            let nx = scene[0usize] as usize;
            let ny = scene[1usize] as usize;
            let nz = scene[2usize] as usize;
            let sx = inputs[offset + 52usize];
            let sy = inputs[offset + 53usize];
            let sz = inputs[offset + 54usize];
            let normal = sx*(oy*pz-oz*py) + sy*(oz*px-ox*pz) + sz*(ox*py-oy*px);
            let mut vx = px;
            let mut vy = py;
            let mut vz = pz;
            let mut ax = 0.0f32;
            let mut ay = 0.0f32;
            let mut az = 0.0f32;
            let mut ex = 0.0f32;
            let mut ey = 0.0f32;
            let mut ez = 0.0f32;
            let mut status = 0.0f32;
            let mut apex = 0.0f32;
            let mut tx = ox;
            let mut ty = oy;
            let mut tz = oz;
            let mut ground = 0.0f32;
            let mut geom = 0.0f32;
            let mut phase = 0.0f32;
            let mut group = 0.0f32;
            let mut eg = 0.0f32;
            let mut ep = 0.0f32;
            let mut er = 0.0f32;
            let mut residual = 0.0f32;
            let mut height = inputs[offset + 7usize];
            let mut cxp = 0.0f32;
            let mut cyp = 0.0f32;
            let mut czp = 0.0f32;
            let mut cg = 0.0f32;
            let mut steps = 0usize;
            let mut radial_p = (px * ox + py * oy + pz * oz) / (earth + height);
            // Grazing rays are sensitive to sub-metre altitude errors near
            // the E peak. Integrate altitude from the short displacement
            // instead of repeatedly subtracting two Earth-sized radii.
            let shallow = radial_p.abs() < 0.15f32;
            let mut radial_a = (1.0f32 - radial_p * radial_p) / (earth + height);
            let mut q_comp = 0.0f32;
            let mut tangential = 0.0f32;
            if inputs[state] == 2.0f32 {
                px = inputs[state + 4usize];
                py = inputs[state + 5usize];
                pz = inputs[state + 6usize];
                group = inputs[state + 7usize];
                geom = inputs[state + 8usize];
                phase = inputs[state + 9usize];
                ground = inputs[state + 10usize];
                tx = inputs[state + 11usize];
                ty = inputs[state + 12usize];
                tz = inputs[state + 13usize];
                residual = inputs[state + 15usize];
                rx = inputs[state + 16usize];
                ry = inputs[state + 17usize];
                rz = inputs[state + 18usize];
                vx = inputs[state + 19usize];
                vy = inputs[state + 20usize];
                vz = inputs[state + 21usize];
                ax = inputs[state + 22usize];
                ay = inputs[state + 23usize];
                az = inputs[state + 24usize];
                ex = inputs[state + 25usize];
                ey = inputs[state + 26usize];
                ez = inputs[state + 27usize];
                eg = inputs[state + 28usize];
                ep = inputs[state + 29usize];
                er = inputs[state + 30usize];
                height = inputs[state + 31usize];
                radial_p = inputs[state + 32usize];
                radial_a = inputs[state + 33usize];
                q_comp = inputs[state + 34usize];
                tangential = inputs[state + 35usize];
                dt = inputs[state + 36usize];
                apex = inputs[state + 37usize];
                cap = inputs[state + 38usize];
                cxp = inputs[state + 40usize];
                cyp = inputs[state + 41usize];
                czp = inputs[state + 42usize];
                cg = inputs[state + 43usize];
                last_err = inputs[state + 39usize];
            }
            let mut attempts = 0usize;
            while attempts < 4096usize {
                if steps >= 2048usize {
                    status = 2.0f32;
                    break;
                }
                attempts += 1usize;
                let old_vx = vx;
                let old_vy = vy;
                let old_vz = vz;
                let old_ax = ax;
                let old_ay = ay;
                let old_az = az;
                let old_radial = radial_a;
                let old_tangent = tangential;
                let half = 0.5f32 * dt;
                let x = ox + (rx + (half * vx - ex));
                let y = oy + (ry + (half * vy - ey));
                let z = oz + (rz + (half * vz - ez));
                let mx = px + (half * ax - cxp);
                let my = py + (half * ay - cyp);
                let mz = pz + (half * az - czp);
                let radius = (x * x + y * y + z * z).sqrt();
                let dx0 = ox + (rx-ex);
                let dy0 = oy + (ry-ey);
                let dz0 = oz + (rz-ez);
                let delta2 = half * (vx*(2.0f32*dx0 + half*vx) + vy*(2.0f32*dy0 + half*vy) + vz*(2.0f32*dz0 + half*vz));
                let h = (height + delta2 / (radius + earth + height)).max(0.0f32).min(scene[3usize]);
                let ux = x / radius;
                let uy = y / radius;
                let uz = z / radius;
                let mut density = 0.0f32;
                let mut radial = 0.0f32;
                let mut east = 0.0f32;
                let mut north = 0.0f32;
                let mut east_x = 0.0f32;
                let mut east_y = 0.0f32;
                let mut east_z = 0.0f32;
                if nz == 0usize {
                    let a = (h - scene[11usize]) / scene[12usize];
                    let b = (-a).min(80.0f32).exp();
                    density = scene[10usize] * (0.5f32 * (1.0f32 - a - b)).exp();
                    radial = density * (b - 1.0f32) * 0.5f32 / scene[12usize];
                }
                if nz > 0usize && ny == 0usize {
                    // Project onto the original great circle in ECEF. This
                    // stays continuous across the poles and the date line.
                    let u = contraction(scene, 16usize, x, y, z);
                    let v = contraction(scene, 19usize, x, y, z);
                    let r2 = u * u + v * v;
                    if r2 < 1.0f32 { break; }
                    let scale = (nx as f32) * 0.15915494f32;
                    let angle = v.atan2(u) * scale;
                    let frac = angle - angle.floor();
                    let i = ((angle.floor() + (nx as f32)) as usize) % nx;
                    let level = h * scene[10usize];
                    let j = (level as usize).min(nz - 2usize);
                    let t = (level - (j as f32)).min(1.0f32);
                    let width = nz + 2usize;
                    let a = 22usize + j + ((i + nx - 1usize) % nx) * width;
                    let b = 22usize + j + i * width;
                    let c = 22usize + j + ((i + 1usize) % nx) * width;
                    let d = 22usize + j + ((i + 2usize) % nx) * width;
                    let va = height4(scene, a, t);
                    let vb = height4(scene, b, t);
                    let vc = height4(scene, c, t);
                    let vd = height4(scene, d, t);
                    density = blend(va, vb, vc, vd, frac).max(0.0f32);
                    if density > 0.0f32 {
                        radial = scene[10usize] * blend(radial4(scene, a, t), radial4(scene, b, t),
                            radial4(scene, c, t), radial4(scene, d, t), frac);
                        if !coleman {
                            east = slope4(va, vb, vc, vd, frac) * scale / r2;
                            east_x = u * scene[19usize] - v * scene[16usize];
                            east_y = u * scene[20usize] - v * scene[17usize];
                            east_z = u * scene[21usize] - v * scene[18usize];
                        }
                    }
                }
                if nz > 0usize && ny > 0usize {
                    // Sample native density and, for sensitivity runs, its
                    // dimensionless correction at the same physical point.
                    // Each has independent horizontal axes and height knots.
                    let mut grids = 1usize;
                    if scene[15usize] >= 2.0f32 { grids = 2usize; }
                    let mut longitude = 0.0f32;
                    let mut latitude = 0.0f32;
                    if nx > 1usize || grids > 1usize {
                        let d = (x * x + y * y).sqrt();
                        if d < 0.0001f32 { break; }
                        east_x = -y / d;
                        east_y = x / d;
                        longitude = y.atan2(x) * 0.15915494f32;
                        latitude = z.atan2(d) * 57.29578f32;
                    }
                    let mut base = 0usize;
                    density = 1.0f32;
                    while grids > 0usize {
                        let count_x = scene[base] as usize;
                        let count_y = scene[base + 1usize] as usize;
                        let count_z = scene[base + 2usize] as usize;
                        let mut de = 0.0f32;
                        let mut dn = 0.0f32;
                        let mut lo = 0usize;
                        let mut hi = count_z - 1usize;
                        while hi > lo + 1usize {
                            let mid = (lo + hi) / 2usize;
                            if scene[base + 16usize + mid] < h {
                                lo = mid;
                            } else {
                                hi = mid;
                            }
                        }
                        let dh = scene[base + 16usize + hi] - scene[base + 16usize + lo];
                        let t = ((h - scene[base + 16usize + lo]) / dh).max(0.0f32).min(1.0f32);
                        let k = base + 16usize + count_z + 2usize * lo;
                        let mut value = 0.0f32;
                        let mut dr = 0.0f32;
                        if count_x == 1usize {
                            value = vert(scene, k, dh, t);
                            dr = vert_d(scene, k, dh, t);
                        } else {
                            let turns = longitude - scene[base + 10usize];
                            let xx = (turns - turns.floor()) * (count_x as f32);
                            let yy = (latitude - scene[base + 11usize]) / scene[base + 12usize];
                            let cy = yy.max(0.0f32).min((count_y - 1usize) as f32);
                            let ix = (xx as usize) % count_x;
                            let iy = cy as usize;
                            let fx = xx - xx.floor();
                            let fy = cy - cy.floor();
                            let width = count_z * 2usize;
                            let left = ((ix + count_x - 1usize) % count_x) * width;
                            let mid = ix * width;
                            let right = ((ix + 1usize) % count_x) * width;
                            let far = ((ix + 2usize) % count_x) * width;
                            let mut a = 0.0f32;
                            let mut b = 0.0f32;
                            let mut c = 0.0f32;
                            let mut d = 0.0f32;
                            let mut ra = 0.0f32;
                            let mut rb = 0.0f32;
                            let mut rc = 0.0f32;
                            let mut rd = 0.0f32;
                            let mut ea = 0.0f32;
                            let mut eb = 0.0f32;
                            let mut ec = 0.0f32;
                            let mut ed = 0.0f32;
                            let mut j = 0usize;
                            while j < 4usize {
                                let yj = (iy + j).max(1usize).min(count_y) - 1usize;
                                let row = k + yj * width * count_x;
                                let va = vert(scene, row+left, dh, t);
                                let vb = vert(scene, row+mid, dh, t);
                                let vc = vert(scene, row+right, dh, t);
                                let vd = vert(scene, row+far, dh, t);
                                let sl = slope(vb-va, vc-vb);
                                let sr = slope(vc-vb, vd-vc);
                                a = b; b = c; c = d;
                                d = cubic(sl, vb, vc, sr, fx);
                                ra = rb; rb = rc; rc = rd;
                                rd = along(va, vb, vc, vd, vert_d(scene, row+left, dh, t),
                                    vert_d(scene, row+mid, dh, t), vert_d(scene, row+right, dh, t),
                                    vert_d(scene, row+far, dh, t), fx);
                                ea = eb; eb = ec; ec = ed;
                                ed = derivative(sl, vb, vc, sr, fx);
                                j += 1usize;
                            }
                            let sl = slope(b-a, c-b);
                            let sr = slope(c-b, d-c);
                            value = cubic(sl, b, c, sr, fy);
                            dr = along(a, b, c, d, ra, rb, rc, rd, fy);
                            if !coleman {
                                let rho = (x*x + y*y).sqrt().max(0.001f32);
                                de = along(a, b, c, d, ea, eb, ec, ed, fy) * (count_x as f32) * 0.15915494f32 / rho;
                                dn = derivative(sl, b, c, sr, fy) * 57.29578f32 / (radius * scene[base + 12usize]);
                            }
                        }
                        // Product rule in the local radial, east and north basis.
                        radial = radial * value + density * dr;
                        east = east * value + density * de;
                        north = north * value + density * dn;
                        density *= value;
                        base += 16usize + count_z + count_x * count_y * count_z * 2usize;
                        grids -= 1usize;
                    }
                }
                density *= scale_x;
                radial *= scale_x;
                east *= scale_x;
                north *= scale_x;
                let grad_x = ux * radial + east * east_x - north * uz * east_y;
                let grad_y = uy * radial + east * east_y + north * uz * east_x;
                let grad_z = uz * radial + east * east_z + north * (ux * east_y - uy * east_x);
                vx = mx;
                vy = my;
                vz = mz;
                ax = -0.5f32 * grad_x;
                ay = -0.5f32 * grad_y;
                az = -0.5f32 * grad_z;
                let q = 1.0f32 - density;
                let pp = mx * mx + my * my + mz * mz;
                let mut err = pp - q;
                let mut phase_rate = q;
                if coleman {
                    // PHaRLAP-like section ray. Q and the local index determine
                    // the horizontal momentum. Use r*b at constant profile.
                    let qm = radial_p + (half * radial_a - q_comp);
                    let b2 = q.max(0.0f32) - qm * qm;
                    tangential = b2.abs().sqrt();
                    if nx <= 1usize {
                        tangential = normal / radius;
                    }
                    radial_a = tangential * tangential / radius - 0.5f32 * radial;
                    vx = qm * ux + tangential * (sy * uz - sz * uy);
                    vy = qm * uy + tangential * (sz * ux - sx * uz);
                    vz = qm * uz + tangential * (sx * uy - sy * ux);
                    err = qm * qm + tangential * tangential - q;
                }
                if mode.abs() == 1.0f32 && density > 0.00000001f32 {
                    let rr = earth / radius;
                    let mut gyro = 0.8677672f32;
                    if haselgrove {
                        gyro = scene[14usize];
                    }
                    let gy = gyro * rr * rr * rr / mhz;
                    let pole = 3.0f32 * (scene[6usize] * ux + scene[7usize] * uy + scene[8usize] * uz);
                    let mut bx = (scene[6usize] - ux * pole) * gy;
                    let mut by = (scene[7usize] - uy * pole) * gy;
                    let mut bz = (scene[8usize] - uz * pole) * gy;
                    let mut cell = 0usize;
                    let mut fu = 0.0f32;
                    let mut fv = 0.0f32;
                    let mut fw = 0.0f32;
                    let rho = (x * x + y * y).sqrt();
                    let mut mrow = 0usize;
                    let mut mplane = 0usize;
                    let mut mdx = 57.29578f32;
                    let mut mdy = 57.29578f32;
                    let mut mdz = 0.0f32;
                    if scene[15usize] == 1.0f32 || scene[15usize] == 3.0f32 {
                        if rho < 0.0001f32 { break; }
                        let meta = scene.len() - 7usize;
                        let mxn = scene[meta + 4usize] as usize;
                        let myn = scene[meta + 5usize] as usize;
                        let mzn = scene[meta + 6usize] as usize;
                        mdz = scene[meta + 3usize];
                        let raw_u = y.atan2(x) * mdx - scene[meta];
                        let raw_v = z.atan2(rho) * mdy - scene[meta + 1usize];
                        let raw_w = (h - scene[meta + 2usize]) * mdz;
                        let u = raw_u.max(0.0f32).min((mxn - 1usize) as f32);
                        let v = raw_v.max(0.0f32).min((myn - 1usize) as f32);
                        let w = raw_w.max(0.0f32).min((mzn - 1usize) as f32);
                        if raw_u != u { mdx = 0.0f32; }
                        if raw_v != v { mdy = 0.0f32; }
                        if raw_w != w { mdz = 0.0f32; }
                        let i = (u as usize).min(mxn - 2usize);
                        let j = (v as usize).min(myn - 2usize);
                        let l = (w as usize).min(mzn - 2usize);
                        mrow = mxn * 3usize;
                        mplane = mrow * myn;
                        cell = meta - mplane * mzn + i * 3usize + j * mrow + l * mplane;
                        fu = u - i as f32;
                        fv = v - j as f32;
                        fw = w - l as f32;
                        bx = scale_y * magnetic(scene, cell, mrow, mplane, fu, fv, fw);
                        by = scale_y * magnetic(scene, cell + 1usize, mrow, mplane, fu, fv, fw);
                        bz = scale_y * magnetic(scene, cell + 2usize, mrow, mplane, fu, fv, fw);
                    }
                    let b = bx * bx + by * by + bz * bz;
                    let w = mx * bx + my * by + mz * bz;
                    let ww = w * w;
                    let disc = (b - ww) * (b - ww) + 4.0f32 * q * ww;
                    if disc <= 1e-12f32 * (b + ww) * (b + ww) {
                        break;
                    }
                    let root = disc.sqrt();
                    let sum = b + ww + root;
                    let mut u = 2.0f32 * ww / sum;
                    let mut du = root;
                    if mode < 0.0f32 {
                        if (q - b).abs() < 1e-8f32 {
                            break;
                        }
                        u = -0.5f32 * sum / (q - b);
                        du = -root;
                    }
                    err -= density * u;
                    // Use the same sign convention for the spatial
                    // derivatives in both Hamiltonians. K's e2 and J
                    // enter with the opposite sign to the D/I terms.
                    let mut hx = 0.0f32;
                    let mut jx = 0.0f32;
                    let mut jy = 0.0f32;
                    let mut jz = 0.0f32;
                    let mut dx = 0.0f32;
                    let mut dy = 0.0f32;
                    let mut dz = 0.0f32;
                    let mut dot = 0.0f32;
                    let mut den = 0.0f32;
                    if haselgrove {
                        // Same normalized e1..e4 system as the K CPU
                        // solver. u = |Y| t and du = signed root.
                        let mag = b.sqrt();
                        let t = u / mag;
                        let c1 = 2.0f32 * density * (u - 1.0f32);
                        let e1 = -w * c1 / mag;
                        let e2 = mag * ((1.0f32 - b) * t * t - 1.0f32) - 2.0f32 * (q - b) * t;
                        let e3 = 2.0f32 * du / mag;
                        let e4 = t * c1;
                        jx = -(e1 * mx + e4 * bx);
                        jy = -(e1 * my + e4 * by);
                        jz = -(e1 * mz + e4 * bz);
                        dot = bx * jx + by * jy + bz * jz;
                        dx = e3 * mx - e1 * bx;
                        dy = e3 * my - e1 * by;
                        dz = e3 * mz - e1 * bz;
                        hx = -e2;
                        den = mx * dx + my * dy + mz * dz + 2.0f32 * density * hx + dot;
                        if den.abs() < 1e-10f32 {
                            break;
                        }
                    } else {
                        hx = 1.0f32 - u - density * u * u / du;
                        let dw = 2.0f32 * density * w * (1.0f32 - u) / du;
                        let db = 2.0f32 * density * (u * u - u) / du;
                        dx = 2.0f32 * mx - bx * dw;
                        dy = 2.0f32 * my - by * dw;
                        dz = 2.0f32 * mz - bz * dw;
                        jx = -bx * db - mx * dw;
                        jy = -by * db - my * dw;
                        jz = -bz * db - mz * dw;
                        dot = bx * jx + by * jy + bz * jz;
                        den = mx * dx + my * dy + mz * dz + 2.0f32 * density * hx + dot;
                        if den < 1e-10f32 {
                            break;
                        }
                    }
                    let jr = ux * jx + uy * jy + uz * jz;
                    let br = 0.5f32 * (bx * ux + by * uy + bz * uz);
                    let c = -3.0f32 / radius;
                    ax = -(hx * grad_x + c * (ux * dot + bx * jr - (jx + ux * jr) * br)) / den;
                    ay = -(hx * grad_y + c * (uy * dot + by * jr - (jy + uy * jr) * br)) / den;
                    az = -(hx * grad_z + c * (uz * dot + bz * jr - (jz + uz * jr) * br)) / den;
                    if cell > 0usize {
                        // Differentiate the same trilinear field used by the ray.
                        let a0 = scale_y * contraction(scene, cell, jx, jy, jz);
                        let a1 = scale_y * contraction(scene, cell + 3usize, jx, jy, jz);
                        let a2 = scale_y * contraction(scene, cell + mrow, jx, jy, jz);
                        let a3 = scale_y * contraction(scene, cell + mrow + 3usize, jx, jy, jz);
                        let b0 = scale_y * contraction(scene, cell + mplane, jx, jy, jz);
                        let b1 = scale_y * contraction(scene, cell + mplane + 3usize, jx, jy, jz);
                        let b2 = scale_y * contraction(scene, cell + mplane + mrow, jx, jy, jz);
                        let b3 = scale_y * contraction(scene, cell + mplane + mrow + 3usize, jx, jy, jz);
                        let l0 = a0 + fu * (a1 - a0);
                        let l1 = a2 + fu * (a3 - a2);
                        let h0 = b0 + fu * (b1 - b0);
                        let h1 = b2 + fu * (b3 - b2);
                        let dr = ((h0 - l0) * (1.0f32 - fv) + (h1 - l1) * fv) * mdz;
                        let dn = ((l1 - l0) * (1.0f32 - fw) + (h1 - h0) * fw) * mdy / radius;
                        let de = (((a1 - a0) * (1.0f32 - fv) + (a3 - a2) * fv) * (1.0f32 - fw)
                            + ((b1 - b0) * (1.0f32 - fv) + (b3 - b2) * fv) * fw) * mdx / rho;
                        ax = -(hx * grad_x + dr * ux - (de * y + dn * uz * x) / rho) / den;
                        ay = -(hx * grad_y + dr * uy + (de * x - dn * uz * y) / rho) / den;
                        az = -(hx * grad_z + dr * uz + dn * rho / radius) / den;
                    }
                    vx = dx / den;
                    vy = dy / den;
                    vz = dz / den;
                }
                if scene[9usize] > 0.0f32 && !coleman {
                    let a1 = sx * ax + sy * ay + sz * az;
                    let v1 = sx * vx + sy * vy + sz * vz;
                    ax -= sx * a1;
                    ay -= sy * a1;
                    az -= sz * a1;
                    vx -= sx * v1;
                    vy -= sy * v1;
                    vz -= sz * v1;
                }
                let speed = (vx * vx + vy * vy + vz * vz).sqrt();
                let vr = vx * ux + vy * uy + vz * uz;
                // Estimate error at the trial midpoint. Near a turning point
                // resolve the sign of radial velocity before accepting a step.
                let turning = vr.abs() < 0.12f32 && density > 0.035f32 && radial.abs() < 0.002f32;
                let drift = (err-last_err).abs();
                let difficult = err.abs() > 0.002f32 || density < -0.00001f32;
                let near_cutoff = pp < 0.0005f32;
                let r0 = earth+height;
                let dh2 = dt*(vx*(2.0f32*dx0+dt*vx)+vy*(2.0f32*dy0+dt*vy)+vz*(2.0f32*dz0+dt*vz));
                let next_h = height + dh2/((r0*r0+dh2).sqrt()+r0);
                let thin = shallow && h > 88.0f32 && apex < 106.0f32;
                let landing = next_h <= 0.0f32 && vr < 0.0f32;
                let refine = difficult || (thin && dt > 0.0625f32) || (density > 0.01f32 && dt > 1.0f32) || drift > 0.00008f32 ||
                    ((turning || near_cutoff || (landing && vr > -0.06f32)) && dt > 0.25f32);
                if refine && dt > 0.03125f32 {
                    // Reject the trial, including the predictor derivatives.
                    vx = old_vx; vy = old_vy; vz = old_vz;
                    ax = old_ax; ay = old_ay; az = old_az;
                    radial_a = old_radial;
                    tangential = old_tangent;
                    dt *= 0.5f32;
                } else {
                    if difficult {
                        break;
                    }
                    if landing {
                        if height <= 0.0f32 || apex < 40.0f32 { break; }
                        // Bracket the contact along the accepted displacement.
                        // Linear interpolation of heights biases grazing hits.
                        let mut low = 0.0f32;
                        let mut high = dt;
                        let mut it = 0usize;
                        let radial2 = 2.0f32*(dx0*vx+dy0*vy+dz0*vz);
                        while it < 16usize {
                            let trial = (low+high)*0.5f32;
                            let above = height*(r0+earth)+trial*(radial2+trial*speed*speed);
                            if above > 0.0f32 { low=trial; } else { high=trial; }
                            it+=1usize;
                        }
                        dt = (low+high)*0.5f32;
                        status = 1.0f32;
                    }
                    // End a range-limited orbit at the configured event even if
                    // it would later return to ground or leave the atmosphere.
                    let arc_rate = earth / radius * (speed * speed - vr * vr).max(0.0f32).sqrt();
                    let remaining = inputs[offset + 55usize] - (ground - er);
                    if dt * arc_rate > remaining && arc_rate > 0.0f32 {
                        dt = remaining.max(0.0f32) / arc_rate;
                        status = 3.0f32;
                    }
                    residual = residual.max(err.abs());
                    last_err = err;
                    steps += 1usize;
                    let ddx = dt * vx - ex;
                    let ddy = dt * vy - ey;
                    let ddz = dt * vz - ez;
                    let r1 = high(ddx, 1024.0f32);
                    let r2 = high(ddy, 1024.0f32);
                    let r3 = high(ddz, 1024.0f32);
                    ex = r1 - ddx;
                    ey = r2 - ddy;
                    ez = r3 - ddz;
                    rx += r1;
                    ry += r2;
                    rz += r3;
                    if coleman {
                        let inc = dt * radial_a - q_comp;
                        let upd = high(inc, 4194304.0f32);
                        q_comp = upd - inc;
                        radial_p += upd;
                    } else {
                        // Accumulate small deflections even during near-horizontal flight.
                        let dpx = dt * ax - cxp;
                        let dpy = dt * ay - cyp;
                        let dpz = dt * az - czp;
                        let qx = high(dpx, 4194304.0f32);
                        let qy = high(dpy, 4194304.0f32);
                        let qz = high(dpz, 4194304.0f32);
                        cxp = qx - dpx;
                        cyp = qy - dpy;
                        czp = qz - dpz;
                        px += qx;
                        py += qy;
                        pz += qz;
                        phase_rate = vx * mx + vy * my + vz * mz;
                    }
                    if stride > 44usize && steps % 8usize == 0usize && status == 0.0f32 && next_h < scene[3usize] {
                        // A 47-word row keeps the greatest angular excursion
                        // on this checkpoint for map projection only.
                        if stride == 47usize {
                            let value = (sx*(ox+rx)+sy*(oy+ry)+sz*(oz+rz)).abs()/(earth+next_h);
                            if plot == dest + 44usize || value > peak {
                                peak = value;
                                output[dest+44usize] = ox + rx;
                                output[dest+45usize] = oy + ry;
                                output[dest+46usize] = oz + rz;
                                plot = dest+47usize;
                            }
                        } else {
                        output[plot] = ox + rx;
                        output[plot + 1usize] = oy + ry;
                        output[plot + 2usize] = oz + rz;
                        plot += 3usize;
                        }
                    }
                    let delta = dt * speed - eg;
                    let range = high(delta, 1024.0f32);
                    eg = range - delta;
                    geom += range;
                    let delay = dt * phase_rate - ep;
                    let ph = high(delay, 1024.0f32);
                    ep = ph - delay;
                    phase += ph;
                    let arc = dt * arc_rate - er;
                    let surf = high(arc, 1024.0f32);
                    er = surf - arc;
                    ground += surf;
                    let gd = dt - cg;
                    let new_group = high(gd, 1024.0f32);
                    cg = new_group - gd;
                    group += new_group;
                    height = next_h;
                    if next_h > apex {
                        apex = next_h;
                        tx = ox + rx;
                        ty = oy + ry;
                        tz = oz + rz;
                    }
                    if status > 0.0f32 {
                        break;
                    }
                    if height >= scene[3usize] {
                        status = -1.0f32;
                        break;
                    }
                    if !turning && !near_cutoff && drift < 0.00001f32 {
                        let mut upper = cap;
                        if density > 0.005f32 { upper = cap.min(1.0f32); }
                        if thin { upper = upper.min(0.0625f32); }
                        dt = (dt * 1.25f32).min(upper);
                    }
                }
            }
            if status != 2.0f32 {
                rx -= ex; ry -= ey; rz -= ez;
                px -= cxp; py -= cyp; pz -= czp;
                geom -= eg; phase -= ep; group -= cg; ground -= er;
                radial_p -= q_comp;
            }
            if coleman && status != 2.0f32 {
                // Use the endpoint normal, including at reflection.
                let end_x = (ox + rx) / (earth + height);
                let end_y = (oy + ry) / (earth + height);
                let end_z = (oz + rz) / (earth + height);
                if status == 1.0f32 {
                    tangential = (1.0f32 - radial_p * radial_p).max(0.0f32).sqrt();
                }
                px = end_x * radial_p + tangential * (sy * end_z - sz * end_y);
                py = end_y * radial_p + tangential * (sz * end_x - sx * end_z);
                pz = end_z * radial_p + tangential * (sx * end_y - sy * end_x);
            }
            // Initialize unused slots so buffer reuse cannot leak data.
            while plot < dest + stride {
                output[plot] = 0.0f32;
                plot += 1usize;
            }
            output[dest] = status;
            output[dest + 1usize] = ox + rx;
            output[dest + 2usize] = oy + ry;
            output[dest + 3usize] = oz + rz;
            output[dest + 4usize] = px;
            output[dest + 5usize] = py;
            output[dest + 6usize] = pz;
            output[dest + 7usize] = group;
            output[dest + 8usize] = geom;
            output[dest + 9usize] = phase;
            output[dest + 10usize] = ground;
            output[dest + 11usize] = tx;
            output[dest + 12usize] = ty;
            output[dest + 13usize] = tz;
            output[dest + 14usize] = steps as f32;
            output[dest + 15usize] = residual;
            output[dest + 16usize] = rx;
            output[dest + 17usize] = ry;
            output[dest + 18usize] = rz;
            output[dest + 19usize] = vx;
            output[dest + 20usize] = vy;
            output[dest + 21usize] = vz;
            output[dest + 22usize] = ax;
            output[dest + 23usize] = ay;
            output[dest + 24usize] = az;
            output[dest + 25usize] = ex;
            output[dest + 26usize] = ey;
            output[dest + 27usize] = ez;
            output[dest + 28usize] = eg;
            output[dest + 29usize] = ep;
            output[dest + 30usize] = er;
            output[dest + 31usize] = height;
            output[dest + 32usize] = radial_p;
            output[dest + 33usize] = radial_a;
            output[dest + 34usize] = q_comp;
            output[dest + 35usize] = tangential;
            output[dest + 36usize] = dt;
            output[dest + 37usize] = apex;
            output[dest + 38usize] = cap;
            output[dest + 40usize] = cxp;
            output[dest + 41usize] = cyp;
            output[dest + 42usize] = czp;
            output[dest + 43usize] = cg;
            output[dest + 39usize] = last_err;
        }
    }
}
#[cfg(test)]
mod tests {
    use crate::*;
    fn check(env: &dyn Medium, method: Method, geometry: Geometry) {
        let e = Engine::new(
            env,
            Settings {
                method,
                geometry,
                paths: false,
                max_hops: 1,
                ..Settings::default()
            },
        )
        .unwrap();
        let scene = super::super::scene::pack(&e).unwrap();
        let site = Station::at(Geo::new(15., 176.));
        let fan: Vec<_> = [5., 12., 20., 22., 27., 30., 45., 60.]
            .map(|el| Launch::new(82., el))
            .into();
        let cpu = e.survey(&site, &fan, &Control::default()).unwrap();
        let mut good = 0;
        for row in &cpu.traces {
            let p = site.at.ecef(0.);
            let d = site.at.direction(row.launch.az_deg, row.launch.el_deg);
            for hit in &row.hits {
                let m = match hit.history[0] {
                    Mode::Scalar => 0.,
                    Mode::O => 1.,
                    Mode::X => -1.,
                };
                let inp = [
                    p.0 as f32, p.1 as f32, p.2 as f32, d.0 as f32, d.1 as f32, d.2 as f32, m, 0.,
                ];
                let mut job = [0.; 58];
                job[56] = e.settings.mhz as f32;
                job[57] = scene[5];
                job[55] = 40100.;
                let Vec3(a, b, c) = p.cross(d).unit();
                job[52..55].copy_from_slice(&[a as f32, b as f32, c as f32]);
                job[..8].copy_from_slice(&inp);
                job[8] = -1.;
                let mut v = [0.; 44];
                for _ in 0..32 {
                    super::host::kernel(&scene, &job, &mut v);
                    if v[0] != 2. {
                        break;
                    }
                    job[8..52].copy_from_slice(&v);
                }
                if v[0] == 0. {
                    continue;
                }
                let landing = Geo::from_ecef(Vec3(v[1] as f64, v[2] as f64, v[3] as f64));
                let km = landing.distance(hit.at);
                let delay = (v[7] as f64 - hit.group_km).abs();
                eprintln!("{method:?} {:?} {:.1}° miss {km:.4} km, group difference {delay:.4} km, residual {}",hit.history,row.launch.el_deg,v[15]);
                assert_eq!(v[0], 1.);
                assert!(km < 7. && delay < 7.);
                good += 1;
            }
        }
        assert!(good >= 4, "{good} usable results");
    }
    #[test]
    fn forward_kernel_matches_cpu() {
        let p = Chapman::default();
        for m in [Method::C, Method::D, Method::K] {
            check(&p, m, Geometry::Section);
            check(&p, m, Geometry::Volume);
        }
        let field = Volume::prepare(
            vec![Source::new(Provider::Other, "smooth varying", 0)],
            (0..=500).map(|i| i as f64 * 2.).collect(),
            (37, 72),
            DensityUnit::PerM3,
            |g, z, v| {
                let a = g.ecef(0.).unit();
                let m = Chapman {
                    fo_mhz: 8. + 0.4 * a.1,
                    hm_km: 300. + 5. * a.2,
                    ..Default::default()
                };
                for (&h, x) in z.iter().zip(v) {
                    *x = m.ne(g.ecef(h))
                }
                Ok(Anchors::default())
            },
            &Control::default(),
        )
        .unwrap();
        // L–P can sample a custom magnetic field after the native density
        // array. Compare device launches crossing the date line against
        // the CPU with a substantially different field from the dipole.
        struct Custom(Volume, Option<Volume>);
        impl Medium for Custom {
            fn ne(&self, p: Vec3) -> f64 {
                self.0.ne(p) * self.1.as_ref().map_or(1., |factors| factors.ne(p))
            }
            fn field(&self, p: Vec3) -> Vec3 {
                dipole(p) * 0.55
            }
            fn allow_field_table(&self) -> bool {
                true
            }
            fn device_density(&self) -> Option<DensitySource<'_>> {
                Some(match &self.1 {
                    None => DensitySource::Grid(&self.0),
                    Some(factors) => DensitySource::ScaledGrid {
                        base: &self.0,
                        factors,
                    },
                })
            }
        }
        check(&field, Method::K, Geometry::Section);
        for m in [Method::C, Method::I, Method::K] {
            check(&field, m, Geometry::Volume);
        }
        let mut custom = Custom(field, None);
        for m in [Method::M, Method::D, Method::I, Method::K] {
            check(&custom, m, Geometry::Volume);
        }
        // Offset longitudes and different height knots exercise both the
        // product's gradient and the magnetic table following both grids.
        custom.1 = Some(
            Volume::prepare_native(
                Source::new(Provider::Other, "correction", 0),
                vec![0., 110., 200., 310., 700., 1000.],
                (-90., 10., 19),
                (17., 36),
                DensityUnit::PerM3,
                |i, j, out| {
                    let lon = (17. + 10. * j as f64).to_radians();
                    let lat = (-90. + 10. * i as f64).to_radians();
                    for (k, v) in out.iter_mut().enumerate() {
                        *v = 0.82 + 0.04 * k as f64 + 0.08 * lon.sin() * lat.cos();
                    }
                    Ok(())
                },
                &Control::default(),
            )
            .unwrap(),
        );
        check(&custom, Method::C, Geometry::Sweep);
        check(&custom, Method::K, Geometry::Volume);
    }
}
