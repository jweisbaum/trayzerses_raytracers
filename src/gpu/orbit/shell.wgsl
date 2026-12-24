// A. Reciprocal-radius, displaced quasi-parabolic shells (fast/shell.rs).
struct Shell { up:vec3f, side:vec3f, r:f32, tang:f32, radial:f32, a:f32, b:f32 }
struct Arc { dx:vec3f, p:vec3f, rate:f32 }
fn radial(sh:Shell,t:f32)->vec2f {
    let u=sh.a*t*t;
    let v=t*(1.+u*(1./6.+u*(1./120.+u*(1./5040.+u/362880.))));
    let w=t*t*(0.5+u*(1./24.+u*(1./720.+u*(1./40320.+u/3628800.))));
    return vec2f(sh.radial*v+sh.b*w, sh.radial*(1.+sh.a*w)+sh.b*v);
}
fn arc(sh:Shell,t:f32)->Arc {
    let state=radial(sh,t);let r=sh.r+state.x;
    var inv=0.;
    for(var i=0u;i<4;i++){inv+=weight[i]/(sh.r+radial(sh,t*gauss[i]).x);}
    let phi=sh.tang*t*inv;let s=sin(phi);let c=cos(phi);
    return Arc(sh.up*(state.x-r*s*s/(1.+c))+sh.side*(r*s),
        (sh.up*(c*state.y-s*sh.tang)+sh.side*(s*state.y+c*sh.tang))*(sh.r/r),r/sh.r);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u){
    let j=id.x*60u;
    if j>=arrayLength(&shots){return;}
    setCarrier(j);
    let width=arrayLength(&out)/(arrayLength(&shots)/60u);
    let k=id.x*width;clearRow(k,width);
    // Status 4 delegates a complete leg to the scalar kernel, as fast::leg does.
    out[k]=4.;
    let origin=input3(j);let h0=shots[j+7];
    var plane=input3(j+52);
    if length(plane)<0.1 {plane=tangent(normalize(origin),vec3f(-origin.y,origin.x,0));}
    var rel=vec3f(0);var level=1.-plasma(origin);
    var p=input3(j+3)*sqrt(level);var apex=origin;var travel=vec4f(0);
    if shots[j+8]==2. {
        rel=input3(j+24);p=input3(j+27);level=shots[j+30];
        apex=input3(j+19);travel=vec4f(input3(j+15),shots[j+18]);
    }
    for(var n=1u;n<=2048;n++){
        let x=origin+rel; let r=length(x);let h=height(origin,h0,rel);
        let vertical=x/r;var up=vertical;
        let thin=h>=85. && h<145.;
        let dh=select(2.,0.6,thin);
        var lo=plasma(x-up*dh);var hi=plasma(x+up*dh);
        if shots[j+58]==0. && h>dh && h<scene[3]-dh {
            let along=normalize(cross(plane,vertical));let across=cross(vertical,along);
            var hor=along*(plasma(x+dh*along)-plasma(x-dh*along));
            if scene[9]==0. {hor+=across*(plasma(x+dh*across)-plasma(x-dh*across));}
            if length(hor)>2.e-11*dh {
                if length(hor)>0.5*abs(hi-lo){return;}
                up=normalize(vertical+hor/(hi-lo));
                lo=plasma(x-up*dh);hi=plasma(x+up*dh);
            }
        }
        // Fit the curvature using density differences before subtracting
        // from one. This retains the vacuum limit in f32.
        let f=dh/r;
        let a=(2.*(1.-level)-hi-lo+2.*f*(lo-hi)+f*f*(2.-hi-lo))/(2.*dh*dh);
        let b=((lo-hi)*(1.+f*f)+2.*f*(2.-lo-hi))/(4.*dh);
        let side=tangent(up,p);
        let sh=Shell(up,side,r,dot(p,side),dot(p,up),a,b);
        var dt=min(min(shots[j+56],40.),select(5.,1.,thin)/max(abs(sh.radial),0.02));
        dt=min(dt,0.5/max(sqrt(abs(a)),1.e-12));
        var endpoint=Arc();
        for(var it=0u;it<16;it++){
            let mid=arc(sh,0.5*dt);
            endpoint=arc(sh,dt);
            level=1.-plasma(x+endpoint.dx);
            if abs(1.-plasma(x+mid.dx)-dot(mid.p,mid.p))<=0.0003 && abs(level-dot(endpoint.p,endpoint.p))<=0.0003 {break;}
            dt*=0.5;
            if dt<0.01 {return;}
        }
        let z=height(origin,h0,rel+endpoint.dx);
        var status=0.;
        if z>=scene[3] || (z<=0. && dot(x+endpoint.dx,endpoint.p)<0.) {
            status=select(-1.,1.,z<=0.);
            var left=0.; var right=dt;
            for(var t=0u;t<18;t++){
                let mid=(left+right)*0.5;
                let alt=height(origin,h0,rel+arc(sh,mid).dx);
                if alt>=scene[3] || alt<=0. {right=mid;}else{left=mid;}
            }
            dt=right;endpoint=arc(sh,dt);
        }
        for(var i=0u;i<4;i++){
            let state=arc(sh,gauss[i]*dt);let speed=length(state.p);
            travel+=vec4f(1.,speed,speed*speed,0.)*(weight[i]*dt*state.rate);
        }
        travel.w+=earth*atan2(length(cross(x,endpoint.dx)),dot(x,x+endpoint.dx));
        rel+=endpoint.dx;let end=origin+rel;
        if length(end)>length(apex) {apex=end;}
        if status!=0. {finish(k,status,end,endpoint.p,travel,apex,n);return;}
        if level<=0. {return;}
        let axis=normalize(up*r+endpoint.dx);
        let normal=dot(axis,endpoint.p);let tang=endpoint.p-axis*normal;
        let kr=level-dot(tang,tang);
        p=select(normalize(endpoint.p)*sqrt(level),tang+axis*sign(normal)*sqrt(max(kr,0.)),kr>=0.);
        if width>44 && n%8==0 {write3(k+44+(n/8-1)*3,end);}
    }
    finish(k,2.,origin+rel,p,travel,apex,2048u);
    write3(k+16,rel);write3(k+19,p);out[k+22]=level;
}
