// Smoothly interpolate Earth-fixed Y and differentiate that same interpolant.
// The scene already holds the dashboard's gyrofrequency grid. Wrap longitude
// through the seam, using one-sided cubic stencils at the other boundaries.
struct Field { y:vec3f, derivative:mat3x3f }
fn weights(t:f32) -> vec4f {
    let a=t-1.;let b=t-2.;let c=t-3.;
    return vec4f(-a*b*c,3.*t*b*c,-3.*t*a*c,t*a*b)/6.;
}
fn slopes(t:f32) -> vec4f {
    return vec4f(-3.*t*t+12.*t-11.,9.*t*t-30.*t+18.,-9.*t*t+24.*t-9.,3.*t*t-6.*t+2.)/6.;
}
fn outer(a:vec3f,b:vec3f)->mat3x3f {return mat3x3f(a*b.x,a*b.y,a*b.z);}
fn field(r:vec3f,mode:f32) -> Field {
    if mode==0. {return Field();}
    let radius=length(r);let up=r/radius;
    let h=clamp(radius-earth,0.,scene[3]);
    if (u32(scene[15])&1u)==0 {
        let pole=read3(6);
        let scale=earth/(earth+h);
        let y=(pole-3.*up*dot(up,pole))*(0.86776727*scale*scale*scale/carrier);
        let I=mat3x3f(vec3f(1,0,0),vec3f(0,1,0),vec3f(0,0,1));
        let jac=outer(y,up)+outer(up,y)-(I+outer(up,up))*(0.5*dot(up,y));
        return Field(y,jac*(-3./radius));
    }
    let rho=max(length(r.xy),0.001);
    let gridInfo=arrayLength(&scene)-7u;
    let nx=u32(scene[gridInfo+4]);let ny=u32(scene[gridInfo+5]);let nz=u32(scene[gridInfo+6]);
    let rowStride=nx*3u;let planeStride=rowStride*ny;
    let gridScale=vec3f(57.29578,57.29578,scene[gridInfo+3]);
    let coord=vec3f(atan2(r.y,r.x),atan2(r.z,rho),h-scene[gridInfo+2])*gridScale-vec3f(scene[gridInfo],scene[gridInfo+1],0);
    let pos=clamp(coord,vec3f(0),vec3f(f32(nx-1),f32(ny-1),f32(nz-1)));
    let scale=select(vec3f(0),gridScale,coord==pos);
    let u=pos.x;let v=pos.y;let w=pos.z;
    let periodic=nx==361u;
    let i=select(clamp(u32(u),1u,nx-3u)-1u,u32(u)+nx-2u,periodic);
    let period=select(nx,nx-1u,periodic);
    let j=clamp(u32(v),1u,ny-3u)-1u;
    let k=clamp(u32(w),1u,nz-3u)-1u;
    let fx=select(u-f32(i),fract(u)+1.,periodic);
    let x=weights(fx);let dx=slopes(fx);
    let y=weights(v-f32(j)); let dy=slopes(v-f32(j));
    let z=weights(w-f32(k)); let dz=slopes(w-f32(k));
    var value=vec3f(0);var du=value;var dv=value;var dw=value;
    let base=gridInfo-planeStride*nz+planeStride*k+rowStride*j;
    for(var l=0u;l<4;l++){
        for(var m=0u;m<4;m++){
            let row=base+planeStride*l+rowStride*m;
            let a=read3(row+3*(i%period));let b=read3(row+3*((i+1)%period));
            let c=read3(row+3*((i+2)%period));let d=read3(row+3*((i+3)%period));
            let f=a*x.x+b*x.y+c*x.z+d*x.w;
            value+=f*(y[m]*z[l]);
            du+=(a*dx.x+b*dx.y+c*dx.z+d*dx.w)*(y[m]*z[l]);
            dv+=f*(dy[m]*z[l]);dw+=f*(y[m]*dz[l]);
        }
    }
    let east=vec3f(-r.y,r.x,0)/rho;
    let J=outer(du,east)*(scale.x/rho)+outer(dv,cross(up,east))*(scale.y/radius)+outer(dw,up)*scale.z;
    return Field(value*scaleY,J*scaleY);
}
