// Same scene layout as trace.rs. The last four input words carry the
// requested step, tolerance, radial symmetry flag and carrier in MHz.
@group(0) @binding(0) var<storage, read> scene: array<f32>;
@group(0) @binding(1) var<storage, read> shots: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
const earth = 6371.0088f;
const gauss = vec4f(0.069431844, 0.33000948, 0.66999052, 0.93056816);
const weight = vec4f(0.17392742,0.32607258,0.32607258,0.17392742);

// Private variables are per invocation, including continuation jobs.
var<private> carrier:f32;
var<private> scaleY:f32;
fn setCarrier(j:u32) {
    carrier=shots[j+59];
    scaleY=scene[4]/carrier;
}
fn read3(k:u32) -> vec3f { return vec3f(scene[k],scene[k+1],scene[k+2]); }
fn input3(k:u32) -> vec3f { return vec3f(shots[k],shots[k+1],shots[k+2]); }
fn write3(k:u32, v:vec3f) { out[k]=v.x; out[k+1]=v.y; out[k+2]=v.z; }
fn tangent(up:vec3f,p:vec3f) -> vec3f {
    let a=p-up*dot(up,p);
    if length(a)>1e-6 { return normalize(a); }
    return normalize(cross(up, select(vec3f(0,0,1),vec3f(1,0,0),abs(up.z)>0.9)));
}
fn height(origin:vec3f, h0:f32, offset:vec3f) -> f32 {
    let v = dot(offset, 2.*origin+offset);
    let r = earth+h0;
    return h0+v/(sqrt(r*r+v)+r);
}

// Derivative of a limited Hermite slope. Carry the lower-dimensional
// derivatives through each axis, including the nonuniform altitude knots.
fn slope(u:vec4f,v:vec4f) -> vec4f {
    if u.w*v.w<=0. { return vec4f(0); }
    let a = v.w/(u.w+v.w);
    let b = u.w/(u.w+v.w);
    return 2.*vec4f(a*a*u.xyz+b*b*v.xyz,u.w*a);
}
fn hermite(a:vec4f,b:vec4f,c:vec4f,d:vec4f,t:f32,axis:vec3f) -> vec4f {
    let l=slope(b-a,c-b);
    let r=slope(c-b,d-c);
    let u=1.-t;
    let value=b+(c-b)*(t*t*(3.-2.*t))+t*u*(u*l-t*r);
    let rate=(c.w-b.w)*6.*t*u+u*(1.-3.*t)*l.w+t*(3.*t-2.)*r.w;
    return value + vec4f(axis*rate,0);
}
fn vertical(k:u32, dh:f32, t:f32) -> vec4f {
    let u=1.-t;
    let b=scene[k]; let c=scene[k+2]; let a=scene[k+1]; let d=scene[k+3];
    let z=b+(c-b)*t*t*(3.-2.*t)+dh*t*u*(u*a-t*d);
    let dz=(c-b)*6.*t*u/dh+u*(1.-3.*t)*a+t*(3.*t-2.)*d;
    return vec4f(dz,0,0,z);
}
fn grid(base:u32, h:f32, lon:f32, lat:f32) -> vec4f {
    let nx=u32(scene[base]); let ny=u32(scene[base+1]); let nz=u32(scene[base+2]);
    let z0=base+16;
    var lo=0u; var hi=nz-1;
    while hi>lo+1 {
        let mid=(hi+lo)/2;
        if scene[z0+mid]<h {lo=mid;} else {hi=mid;}
    }
    let dh=scene[z0+hi]-scene[z0+lo];
    let t=clamp((h-scene[z0+lo])/dh,0.,1.);
    let k=z0+nz+2*lo;
    if nx==1 {return vertical(k,dh,t);}
    let x=fract(lon-scene[base+10])*f32(nx);
    let y=clamp((lat-scene[base+11])/scene[base+12],0.,f32(ny-1));
    let width=2*nz;
    var a=vec4f(0); var b=a; var c=a; var d=a;
    for(var j=0u;j<4;j++){
        let row=k+(clamp(u32(y)+j,1u,ny)-1)*width*nx;
        let col=u32(x)+nx;
        a=b; b=c; c=d;
        d=hermite(vertical(row+((col-1)%nx)*width,dh,t),
                  vertical(row+(col%nx)*width,dh,t),
                  vertical(row+((col+1)%nx)*width,dh,t),
                  vertical(row+((col+2)%nx)*width,dh,t),fract(x),vec3f(0,f32(nx)*0.15915494,0));
    }
    return hermite(a,b,c,d,fract(y),vec3f(0,0,57.29578/scene[base+12]));
}
// Uniform great-circle sections use the dashboard's four-point blend.
fn blend(a:vec4f,b:vec4f,c:vec4f,d:vec4f,t:f32,axis:vec3f) -> vec4f {
    let jump=c-b;
    let l=jump-(b-a); let delta=d-c-jump-l;
    let curvature=l+delta*t*t*(3.-2.*t);
    let u=t*(1.-t);
    let rate=jump.w+(t-0.5)*curvature.w-3.*delta.w*u*u;
    return b+jump*t-curvature*(0.5*u)+vec4f(axis*rate,0);
}
fn column(k:u32,t:f32) -> vec4f {
    let f=vec4f(0,0,0,1);
    return blend(f*scene[k],f*scene[k+1],f*scene[k+2],f*scene[k+3],t,vec3f(scene[10],0,0));
}
// X and its spatial gradient. Explicit altitude avoids subtracting two
// Earth radii in the turning-point quadrature and near grazing incidence.
fn referenceSample(r:vec3f, altitude:f32) -> vec4f {
    let h=clamp(altitude,0.,scene[3]); let up=normalize(r);
    if scene[2]==0. {
        let z=(h-scene[11])/scene[12];
        let b=exp(min(-z,80.)); let x=scene[10]*exp(0.5*(1.-z-b));
        return vec4f(up*(x*(b-1.)*0.5/scene[12]),x);
    }
    if scene[1]==0. {
        let u=dot(read3(16),r); let v=dot(read3(19),r);
        let scale=scene[0]*0.15915494;
        let angle=atan2(v,u)*scale;let nx=u32(scene[0]);
        let i=u32(floor(angle)+scene[0]);
        let level=h*scene[10]; let j=min(u32(level),u32(scene[2])-2);
        let t=min(level-f32(j),1.); let width=u32(scene[2])+2;
        let k=22+j;
        let f=blend(column(k+((i-1)%nx)*width,t),column(k+(i%nx)*width,t),
            column(k+((i+1)%nx)*width,t),column(k+((i+2)%nx)*width,t),fract(angle),vec3f(0,scale,0));
        if f.w<=0. {return vec4f(0);}
        return vec4f(up*f.x+(u*read3(19)-v*read3(16))*(f.y/max(u*u+v*v,1.)),f.w);
    }
    let rho=max(length(r.xy),0.001);
    let lon=atan2(r.y,r.x)*0.15915494; let lat=atan2(r.z,rho)*57.29578;
    var g=grid(0,h,lon,lat);
    if scene[15]>=2. {
        let f=grid(16u+u32(scene[2])*(1u+2u*u32(scene[0])*u32(scene[1])),h,lon,lat);
        g=vec4f(g.xyz*f.w+g.w*f.xyz,g.w*f.w);
    }
    let east=vec3f(-r.y,r.x,0)/rho;
    return vec4f(up*g.x+east*(g.y/rho)+cross(up,east)*(g.z/(earth+h)),g.w);
}
fn sampleAt(r:vec3f, altitude:f32) -> vec4f {
    return referenceSample(r,altitude)*(scaleY*scaleY);
}
fn plasma(r:vec3f)->f32 { return sampleAt(r,length(r)-earth).w; }

// The first 16 result words match the established device leg ABI.
// travel = group path, geometric length, phase path and surface range.
fn finish(k:u32, status:f32, r:vec3f, p:vec3f, travel:vec4f, apex:vec3f, steps:u32){
    out[k]=status; write3(k+1,r); write3(k+4,normalize(p));
    out[k+7]=travel.x;out[k+8]=travel.y;out[k+9]=travel.z;out[k+10]=travel.w;
    write3(k+11,apex);out[k+14]=f32(steps);
}
fn clearRow(k:u32,width:u32){
    for(var i=0u;i<width;i++){out[k+i]=0.;}
}
