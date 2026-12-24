use std::ops::{Add, Div, Mul, Neg, Sub};
pub const EARTH: f64 = 6371.0088;
pub const C_KM_S: f64 = 299792.458;
pub(crate) fn critical_density(mhz: f64) -> f64 {
    1.24e10 * mhz * mhz
}
pub fn plasma_ratio(ne: f64, mhz: f64) -> f64 {
    ne / critical_density(mhz)
}
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Vec3(pub f64, pub f64, pub f64);
impl Vec3 {
    pub fn dot(self, v: Self) -> f64 {
        self.0 * v.0 + self.1 * v.1 + self.2 * v.2
    }
    pub fn cross(self, v: Self) -> Self {
        Self(
            self.1 * v.2 - self.2 * v.1,
            self.2 * v.0 - self.0 * v.2,
            self.0 * v.1 - self.1 * v.0,
        )
    }
    pub fn norm(self) -> f64 {
        self.dot(self).sqrt()
    }
    pub fn unit(self) -> Self {
        self / self.norm()
    }
    pub fn finite(self) -> bool {
        self.0.is_finite() && self.1.is_finite() && self.2.is_finite()
    }
}
impl Add for Vec3 {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self(self.0 + b.0, self.1 + b.1, self.2 + b.2)
    }
}
impl Sub for Vec3 {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        Self(self.0 - b.0, self.1 - b.1, self.2 - b.2)
    }
}
impl Mul<f64> for Vec3 {
    type Output = Self;
    fn mul(self, f: f64) -> Self {
        Self(self.0 * f, self.1 * f, self.2 * f)
    }
}
impl Mul<Vec3> for f64 {
    type Output = Vec3;
    fn mul(self, v: Vec3) -> Vec3 {
        v * self
    }
}
impl Div<f64> for Vec3 {
    type Output = Self;
    fn div(self, f: f64) -> Self {
        Self(self.0 / f, self.1 / f, self.2 / f)
    }
}
impl Neg for Vec3 {
    type Output = Self;
    fn neg(self) -> Self {
        self * (-1.)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Geo {
    pub lat: f64,
    pub lon: f64,
}
impl Geo {
    pub fn new(lat: f64, lon: f64) -> Self {
        Self {
            lat,
            lon: (lon + 180.).rem_euclid(360.) - 180.,
        }
    }
    pub fn valid(self) -> bool {
        self.lat.abs() <= 90. && self.lon.is_finite()
    }
    pub fn ecef(self, height_km: f64) -> Vec3 {
        let (s, c) = self.lat.to_radians().sin_cos();
        let (y, x) = self.lon.to_radians().sin_cos();
        Vec3(c * x, c * y, s) * (EARTH + height_km)
    }
    pub fn from_ecef(p: Vec3) -> Self {
        Self {
            lat: p.2.atan2(p.0.hypot(p.1)).to_degrees(),
            lon: p.1.atan2(p.0).to_degrees(),
        }
    }
    pub fn distance(self, other: Geo) -> f64 {
        let a = self.ecef(0.);
        let b = other.ecef(0.);
        EARTH * a.cross(b).norm().atan2(a.dot(b))
    }
    pub fn bearing(self, other: Geo) -> f64 {
        self.angles(other.ecef(0.)).0
    }
    pub fn destination(self, az_deg: f64, km: f64) -> Self {
        let (s, c) = (km / EARTH).sin_cos();
        Self::from_ecef(self.ecef(0.) * (c / EARTH) + self.direction(az_deg, 0.) * s)
    }
    /// Local north, east, down in the Earth-fixed frame.
    pub fn ned(self) -> (Vec3, Vec3, Vec3) {
        let (s, c) = self.lon.to_radians().sin_cos();
        let e = Vec3(-s, c, 0.);
        let d = self.ecef(0.) / (-EARTH);
        (e.cross(d), e, d)
    }
    pub fn direction(self, az_deg: f64, el_deg: f64) -> Vec3 {
        let (n, e, d) = self.ned();
        let (s, c) = az_deg.to_radians().sin_cos();
        let (u, h) = el_deg.to_radians().sin_cos();
        (n * c + e * s) * h - d * u
    }
    pub fn angles(self, v: Vec3) -> (f64, f64) {
        let (n, e, d) = self.ned();
        let (x, y) = (v.dot(n), v.dot(e));
        (
            y.atan2(x).to_degrees().rem_euclid(360.),
            (-v.dot(d)).atan2(x.hypot(y)).to_degrees(),
        )
    }
}
