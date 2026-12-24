// H. Conserve the vertical action over twelve horizontal drift/kick
// intervals. A missing F-layer turn, mixed layer or rapid variation
// requests a full C leg. A radial field needs only one column.
struct Orbit {
    samples:array<vec2f,7>,
    peak:f32, action:f32, ground:bool, valid:bool,
    halfPath:vec4f, extra:vec4f, launchPhase:f32,
    start:vec4f, end:vec4f, level:f32, heights:vec4f,
}
fn radial(up:vec3f,q:f32,z:f32)->f32 {
    let f=earth/(earth+z);
    return 1.-sampleAt(up,z).w-q*f*f;
}
fn orbit(up:vec3f,q:f32,h0:f32,radialField:bool,stepLimit:f32,
         first:f32,last:f32,render:bool)->Orbit {
    var result=Orbit();
    let base=select(0.,h0,radialField);
    var h=base; var maxX=0.;var top=scene[3];
    var previous=radial(up,q,h);var before=previous;
    var prior=h;
    for(var i=0u;i<20000;i++){
        if h>=top {break;}
        let dz=min(select(2.,0.5,h>=83. && h<148.),max(stepLimit,0.1));
        var probe=min(h+dz,top);
        let x=sampleAt(up,probe).w;
        let f=earth/(earth+probe);
        var curr=1.-x-q*f*f;
        // Resolve a pair of roots within a survey interval.
        if previous<before && previous<curr && previous<max(before+curr-2.*previous,1.e-7) {
            var lo=prior;var hi=probe;
            for(var j=0u;j<16;j++){
                let dx=(hi-lo)/3.;
                if radial(up,q,lo+dx)<radial(up,q,hi-dx){hi-=dx;}else{lo+=dx;}
            }
            let mid=(lo+hi)*0.5;
            let value=radial(up,q,mid);
            if abs(value)<1.e-7 {return result;}
            if value<0. {h=prior;probe=mid;curr=value;}
        }
        if curr<=0. {
            for(var j=0u;j<20;j++){
                let mid=(h+probe)*0.5;
                if radial(up,q,mid)>0. {h=mid;}else{probe=mid;}
            }
            top=(h+probe)*0.5;
            if !radialField && top<165. {return result;}
            result.ground=true;break;
        }
        if !radialField && x<maxX-0.008 {return result;}
        maxX=max(maxX,x);prior=h;h=probe;before=previous;previous=curr;
    }
    if !result.ground && !radialField {return result;}
    let dz=top-base;
    if dz<=0. {return result;}
    result.peak=top;
    let panels=clamp(u32(ceil(dz/6.)),32u,256u);
    let da=1.57079632679/f32(panels);
    let root=sqrt(q);
    // Use the local slope in the last metres of a turn. Evaluating
    // n²-Q(R/r)² there directly loses the last few significant bits.
    let turnSlope=radial(up,q,top-0.02)/0.02;
    if result.ground && turnSlope<=0. {return result;}
    if result.ground && base>0. {
        for(var i=0u;i<8;i++){
            for(var j=0u;j<4;j++){
                let z=base*(f32(i)+gauss[j])/8.;
                let f=earth/(earth+z);let n=1.-sampleAt(up,z).w;
                if n<=q*f*f {return result;}
                result.extra+=vec4f(1.,sqrt(n),n,f*f*root)*(weight[j]*base/(8.*sqrt(n-q*f*f)));
            }
        }
    }
    result.samples[0]=vec2f(base,0);
    var launch=0.;
    // The second pass samples only the required phases. It avoids a
    // per-thread array of 512 intermediate quadrature records.
    for(var sweep=0u;sweep<select(1u,2u,render);sweep++){
        var path=vec4f(0);var prevH=base;
        for(var i=0u;i<panels;i++){
            let prev=path;
            for(var j=0u;j<4;j++){
                let angle=(f32(i)+gauss[j])*da;
                let s=sin(angle);let c=cos(angle);
                let z=base+dz*s*s;let ratio=earth/(earth+z);
                let n=1.-sampleAt(up,z).w;
                var w=n-q*ratio*ratio;
                if result.ground && dz*c*c<0.02 {w=turnSlope*dz*c*c;}
                if w<=0. {return result;}
                let ds=weight[j]*dz*2.*s*c*da/sqrt(w);
                path+=vec4f(1.,sqrt(n),n,root*ratio*ratio)*ds;
                if sweep==0 {result.action+=w*ds;}
            }
            let a=sin(f32(i+1)*da);let edge=base+dz*a*a;
            if radialField {
                let mark=((i+1)*6u)/panels;
                if mark>i*6u/panels {result.samples[mark]=vec2f(edge,path.w);}
            }
            if h0>=prevH && h0<=edge {
                launch=mix(prev.w,path.w,(h0-prevH)/max(edge-prevH,1.e-8));
            }
            if sweep==1 {
                for(var j=0u;j<6;j++){
                    var f=first;
                    if j==1 {f=last;}
                    if j>1 {f=mix(first,last,gauss[j-2]);}
                    let down=f>0.5 && result.ground;
                    let targetRange=select(f,1.-f,down)*result.halfPath.w*select(1.,2.,result.ground);
                    if prev.w<=targetRange && targetRange<=path.w {
                        let t=clamp((targetRange-prev.w)/max(path.w-prev.w,1.e-12),0.,1.);
                        let mark=mix(prev,path,t);let z=mix(prevH,edge,t);
                        let point=select(mark,2.*result.halfPath-mark,down);
                        if j==0 {result.start=point;}
                        if j==1 {result.end=point;result.level=z;}
                        if j>1 {result.heights[j-2]=z;}
                    }
                }
            }
            prevH=edge;
        }
        if sweep==0 {result.halfPath=path;}
    }
    result.launchPhase=launch/max(2.*result.halfPath.w,1.e-10);
    result.valid=true;
    return result;
}
// G uses the same spherical Snell integral at the launch, midpoint
// and arrival columns. Reject the approximation on the CPU solver's
// turn or range consistency tests and request a complete scalar replay.
fn rangeOf(ray:Orbit)->f32 {
    return ray.halfPath.w*select(1.,2.,ray.ground)+ray.extra.w;
}
fn compatible(a:Orbit,b:Orbit)->bool {
    return b.valid && a.ground==b.ground && abs(rangeOf(a)-rangeOf(b))<=0.08*rangeOf(a)+10.;
}
fn phase(part:u32,offset:f32)->f32 {
    let t=f32(part)/12.;
    return t+max(0.,1.-2.*t)*offset;
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u){
    let j=id.x*60u;
    if j>=arrayLength(&shots){return;}
    setCarrier(j);
    let width=arrayLength(&out)/(arrayLength(&shots)/60u);
    let k=id.x*width;
    clearRow(k,width); out[k]=4.;
    let origin=input3(j);var up=normalize(origin);
    let d=input3(j+3); var fwd=tangent(up,d);
    let h0=shots[j+7];let radialField=shots[j+58]>0.;
    let n0=1.-plasma(origin);let sinTheta=length(cross(up,d))*(1.+h0/earth);
    let q0=n0*sinTheta*sinTheta;
    if n0<=0. || (!radialField && (q0<1e-6 || q0>=1. || radial(up,q0,0.)<=0.)) {return;}
    var q=q0;var action=0.;var peak=0.;var total=0.;var offset=0.;
    var travel=vec4f(0);var apex=origin;
    var attempt=0u;var part=0u;
    for(var roundIndex=0u;roundIndex<79;roundIndex++){
        let initial=roundIndex==0;
        let finalNode=part==12;
        let start=phase(part,offset);let end=phase(part+1,offset);
        let delta=end-start;
        let angle=0.5*delta*total/earth;
        let mid=select(up*cos(angle)+fwd*sin(angle),up,initial || finalNode);
        var ray=orbit(mid,q,select(0.,h0,initial),radialField,shots[j+56],start,end,!initial && !finalNode);
        if !ray.valid {return;}
        if radialField {
            if shots[j+58]==2. {
                let angleMid=0.5*rangeOf(ray)/earth;
                let column=normalize(up*cos(angleMid)+fwd*sin(angleMid));
                let center=orbit(column,q,h0,true,shots[j+56],0.,1.,false);
                if !compatible(ray,center) {return;}
                ray=center;
                let angleEnd=rangeOf(ray)/earth;
                let endpoint=normalize(up*cos(angleEnd)+fwd*sin(angleEnd));
                let last=orbit(endpoint,q,h0,true,shots[j+56],0.,1.,false);
                if !compatible(ray,last) {return;}
            }
            // Some Metal devices approximate sin and cos independently.
            // Restore unit radius before converting to ECEF kilometres.
            let path=ray.halfPath*select(1.,2.,ray.ground)+ray.extra;
            let count=select(6u,12u,ray.ground);
            if width>44 {
                for(var i=1u;i<count;i++){
                    let index=select(i,12u-i,i>6);
                    let point=ray.samples[index];
                    let a=select(point.y,2.*ray.halfPath.w-point.y,i>6)/earth;
                    write3(k+44+(i-1)*3,normalize(up*cos(a)+fwd*sin(a))*(earth+point.x));
                }
            }
            let a=ray.halfPath.w/earth;
            apex=normalize(up*cos(a)+fwd*sin(a))*(earth+ray.peak);
            let b=path.w/earth;
            let axis=normalize(up*cos(b)+fwd*sin(b));
            let stop=axis*(earth+select(scene[3],0.,ray.ground));
            let n=1.-plasma(stop);
            if n<=0. {return;}
            let side=min(1.,sqrt(q/n)*earth/length(stop));
            let p=(fwd*cos(b)-up*sin(b))*side+axis*sqrt(max(0.,1.-side*side))*select(1.,-1.,ray.ground);
            finish(k,select(-1.,1.,ray.ground),stop,p,path,apex,count);return;
        }
        if initial {
            if h0>=ray.peak {return;}
            action=ray.action;peak=ray.peak;total=2.*ray.halfPath.w;
            offset=ray.launchPhase;continue;
        }
        let err=ray.action-action;
        if abs(err)>=1.e-5*max(1.,action) {
            q+=2.*sqrt(q)*err/ray.halfPath.w;
            attempt++;
            if q<1.e-6 || q>=1. || attempt>=6 {return;}
            continue;
        }
        attempt=0;
        if finalNode {
            let n=1.-sampleAt(up,0.).w;
            if n<=q {return;}
            finish(k,1.,up*earth,fwd*sqrt(q)-up*sqrt(n-q),travel,apex,12u);return;
        }
        if abs(q-q0)>0.06 || abs(2.*ray.halfPath.w-total)>0.06*total+2. || abs(ray.peak-peak)>30. {return;}
        total=2.*ray.halfPath.w;
        let dx=total*delta;
        var dy=0.;
        if scene[9]==0. {
            let side=normalize(cross(up,fwd));
            let shift=5./earth;
            for(var i=0u;i<4;i++){
                let z=ray.heights[i];
                let a=gauss[i]*dx/earth;
                let center=(up*cos(a)+fwd*sin(a))*cos(shift);
                let across=side*sin(shift);
                let ratio=1.+z/earth;
                dy+=weight[i]*ratio*ratio*(sampleAt(center-across,z).w-sampleAt(center+across,z).w);
            }
            dy*=0.05*dx/q;
        }
        if abs(dy)>0.025 {return;}
        let s=sin(0.5*dx/earth);let c=cos(0.5*dx/earth);
        let center=up*c+fwd*s;let heading=fwd*c-up*s;
        let bent=heading*cos(dy)+cross(center,heading)*sin(dy);
        up=normalize(center*c+bent*s);fwd=normalize(bent*c-center*s);
        travel+=vec4f(ray.end.xyz-ray.start.xyz,dx);
        let point=up*(earth+ray.level);
        if length(point)>length(apex){apex=point;}
        if width>44 && part<11 {write3(k+44+part*3,point);}
        part++;
    }
}
