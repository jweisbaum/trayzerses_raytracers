// L AU-Ray, M IONORT, N IonoTrace (MIT, see ionotrace/LICENSE),
// O AutoNVIS, P PyRayHF (MIT, see PYRAYHF-LICENSE).
// The device density contract uses empirical loss. All equations below
// therefore take the zero-collision limit of the corresponding CPU solver.
// The source models use slightly different critical-density constants.
const normalization=select(select(1.,0.9996432,model==12),0.999643171,model>=15);
struct Rate { v:vec3f, a:vec3f, travel:vec4f }
struct Flow { rate:Rate, residual:f32 }
fn plus(a:Rate,b:Rate,k:f32)->Rate {
    return Rate(a.v+k*b.v,a.a+k*b.a,a.travel+k*b.travel);
}
fn scale(a:Rate,k:f32)->Rate {return Rate(k*a.v,k*a.a,k*a.travel);}
fn error(d:Rate)->f32 {
    var e=max(length(d.a),length(d.v)*0.01);
    if model==16 {e=max(e,abs(d.travel.x)*0.01);}
    if model==13 {e=max(e,max(abs(d.travel.y),max(abs(d.travel.z),abs(d.travel.w)))*0.005);}
    return e;
}
fn index2(x:f32,y:vec3f,axis:vec3f,mode:f32)->vec2f {
    let y2=dot(y,y);
    if y2<1e-20 || mode==0. {return vec2f(1.-x,1.);}
    let cut=select(1.,1.-sqrt(y2),mode<0.);
    if cut<=0. {return vec2f(-1.,0.);}
    let u=min(x,cut*0.999999);
    let q=1.-u;
    let w=dot(y,axis);let l=w*w;
    let t=0.5*max(0.,y2-l);
    let beta=sqrt(t*t+l*q*q);
    let b=t+beta;
    let db=t+(t*t+0.5*l*q*(q-2.*u))/beta;
    let a=select(1.-b/q,1.+l*q/b,mode>0.);
    let da=select(-(db+b*u/q)/q,l*((q-u)-q*db/b)/b,mode>0.);
    return vec2f(1.-u/a-(x-u)/cut,1.-u*da/(a*a));
}
fn flow(r:vec3f,z:f32,p:vec3f,plane:vec3f,mode:f32,booker:bool)->Flow {
    let radius=length(r); let up=r/radius;
    let ne=sampleAt(r,z)*normalization;
    let x=ne.w; let q=1.-x;
    let t=dot(p,p);
    var v=p; var a=ne.xyz*(-0.5); var residual=t-q;
    var group=1.; var phase=t;
    if mode!=0. && (x>1e-12 || dot(ne.xyz,ne.xyz)>1e-20 || booker) {
        let f=field(r,mode);
        let y=f.y; let b=dot(y,y); let w=dot(p,y);
        if model>=15 {
            var axis=up;
            if model==15 && t>1e-20 {axis=normalize(p);}
            if model==16 {group=index2(x,y,up,mode).y;}
            let cutoff=select(1.,1.-sqrt(b),mode<0.);
            // O holds the normal fixed, P follows the local vertical.
            // Use one native density stencil in smooth regions. Keep O's
            // centred probes in thin layers and close to cutoffs and turns.
            let regular_cell=(z<75. || z>155.) && x+2.*length(ne.xyz)<cutoff*0.97
                && abs(dot(p,up))>0.55 && length(ne.xyz)<0.006;
            if (model==16 || regular_cell) && b>1e-20 && x<cutoff*0.999999 {
                let u=dot(y,axis);
                let l=u*u;
                let normalDerivative=select(vec3f(0),(y-up*u)/radius,model==16);
                let dl=2.*u*(axis*f.derivative+normalDerivative);
                let t0=0.5*max(0.,b-l);
                let dt=y*f.derivative-0.5*dl;
                let beta=sqrt(t0*t0+l*q*q);
                let c=t0+beta;
                let dq= -ne.xyz;
                let dc=dt+(t0*dt+0.5*q*q*dl+l*q*dq)/beta;
                let den=select(1.-c/q,1.+l*q/c,mode>0.);
                let dd=select((c/q*dq-dc)/q,(q*dl+l*dq-l*q/c*dc)/c,mode>0.);
                a=(x/den*dd-ne.xyz)*(0.5/den);
            } else {
                // O holds the wave normal fixed. Use the original centered
                // stencil also across P's continuation past cutoff.
                let d=select(1.,0.1,model==16);
                for(var i=0u;i<3;i++){
                    var off=vec3f(0); off[i]=d;
                    let positive=select(axis,normalize(r+off),model==16);
                    let negative=select(axis,normalize(r-off),model==16);
                    // Linearize the smooth geomagnetic field over this short
                    // stencil. Retain full native plasma samples at both ends.
                    let diff=f.derivative[i]*d;
                    let hi=index2(normalization*sampleAt(r+off,height(r,z,off)).w,y+diff,positive,mode);
                    let lo=index2(normalization*sampleAt(r-off,height(r,z,-off)).w,y-diff,negative,mode);
                    a[i]=(hi.x-lo.x)/(4.*d);
                }
            }
        } else if b>1e-20 {
            var dp=vec3f(0); var dy=vec3f(0); var hx=0.; var den=0.;
            if model==13 {
                // M uses the regular momentum form of Appleton-Hartree.
                let ww=w*w;
                let disc=(b-ww)*(b-ww)+4.*q*ww;
                let du=mode*sqrt(max(disc,0.));
                let sum=b+ww+abs(du);
                let u=select(-0.5*sum/(q-b),2.*ww/sum,mode>0.);
                let uw=2.*w*(1.-u)/du;
                dp=2.*p-y*(x*uw);
                dy= -x*(y*(2.*(u*u-u)/du)+p*uw);
                hx=1.-u-x*u*u/du;
                residual-=x*u;
                den=dot(p,dp)+2.*x*hx+dot(y,dy);
            } else if model==12 && booker {
                // AU-Ray fixes the Booker sheet for all Cash-Karp stages.
                let e=1.-t; let m=x-e;
                dp=2.*p*(2.*q*m+b*(e-m)+x*w*w)-y*(2.*x*e*w);
                dy=y*(2.*e*m)-p*(2.*x*e*w);
                hx= -m*m+2.*q*m+e*(b-w*w);
                den=dot(p,dp)+2.*x*hx+dot(y,dy);
            } else {
                // OT 75-76 partials of n²/2. The real, low-X Appleton
                // branch of L has the same derivatives with a different
                // off-shell frequency derivative.
                let l=w*w/t; let u=max(0.,b-l);
                let rad=mode*sqrt(u*u+4.*l*q*q);
                let d=2.*q-u+rad; let d2=d*d;
                let n=1.-2.*x*q/d;
                let dx= -(2.*q*q-u*(1.-2.*x)+(u*u*(1.-2.*x)+4.*l*q*q*q)/rad)/d2;
                let db=2.*x*q*(-u+(u*u+2.*l*q*q)/rad)/(d2*b);
                let angle=2.*x*q*(-1.+(u-2.*q*q)/rad)/d2;
                dp=p-(p*l-y*w)*(angle/t);
                dy=p*(angle*w/t)-y*(db+angle*l/b);
                hx= -dx;
                residual=t-n;
                den=select(n,t,model==12)+2.*x*hx+dot(y,dy);
                if model==14 {phase=n/den;}
            }
            v=dp/den;
            a= -(hx*ne.xyz+dy*f.derivative)/den;
        }
    }
    v-=plane*dot(plane,v);
    a-=plane*dot(plane,a);
    if model<14 {phase=dot(p,v);}
    return Flow(Rate(v,a,vec4f(group,length(v),phase,earth*length(cross(up,v))/radius)),residual);
}

// One flow evaluation site per stage keeps the expensive native sampler
// inside a loop, even on compilers that inline all function calls.
struct Step { delta:Rate, end:Flow, err:f32 }
fn step(r:vec3f,z:f32,p:vec3f,plane:vec3f,mode:f32,booker:bool,h:f32,
        start:Flow,h1:Rate,h2:Rate,h3:Rate,adams:bool)->Step {
    let a=start.rate;
    var b=Rate();var c=Rate();var d=Rate();var e=Rate();var f=Rate();
    var inc=Rate();var low=Rate();var last=Flow();
    let count=select(select(4u,6u,model==12 || model==16),2u,adams);
    for(var i=1u;i<=count;i++){
        if adams {
            if i==1 {
                inc=scale(plus(plus(plus(scale(a,55.),h1,-59.),h2,37.),h3,-9.),1./24.);
                low=inc;
            } else {
                inc=scale(plus(plus(plus(scale(b,9.),a,19.),h1,-5.),h2,1.),1./24.);
            }
        } else if model==12 || model==16 {
            // Embedded Cash-Karp (L) and Dormand-Prince (P).
            if i==1 {inc=scale(a,0.2);}
            if i==2 {inc=plus(scale(a,3./40.),b,9./40.);}
            if model==12 {
                if i==3 {inc=plus(plus(scale(a,0.3),b,-0.9),c,1.2);}
                if i==4 {inc=plus(plus(plus(scale(a,-11./54.),b,2.5),c,-70./27.),d,35./27.);}
                if i==5 {inc=plus(plus(plus(plus(scale(a,1631./55296.),b,175./512.),c,575./13824.),d,44275./110592.),e,253./4096.);}
                if i==6 {
                    inc=plus(plus(plus(scale(a,37./378.),c,250./621.),d,125./594.),f,512./1771.);
                    low=plus(plus(plus(plus(scale(a,2825./27648.),c,18575./48384.),d,13525./55296.),e,277./14336.),f,0.25);
                }
            } else {
                if i==3 {inc=plus(plus(scale(a,44./45.),b,-56./15.),c,32./9.);}
                if i==4 {inc=plus(plus(plus(scale(a,19372./6561.),b,-25360./2187.),c,64448./6561.),d,-212./729.);}
                if i==5 {inc=plus(plus(plus(plus(scale(a,9017./3168.),b,-355./33.),c,46732./5247.),d,49./176.),e,-5103./18656.);}
                if i==6 {inc=plus(plus(plus(plus(scale(a,35./384.),c,500./1113.),d,125./192.),e,-2187./6784.),f,11./84.);}
            }
        } else {
            // RK4, also used to bootstrap Adams after every step change.
            if i==1 {inc=scale(a,0.5);}
            if i==2 {inc=scale(b,0.5);}
            if i==3 {inc=c;}
            if i==4 {inc=scale(plus(plus(plus(a,b,2.),c,2.),d,1.),1./6.);}
        }
        last=flow(r+h*inc.v,height(r,z,h*inc.v),p+h*inc.a,plane,mode,booker);
        switch i {
            case 1:{b=last.rate;}case 2:{c=last.rate;}case 3:{d=last.rate;}
            case 4:{e=last.rate;}case 5:{f=last.rate;}default:{}
        }
    }
    var err=0.;
    if model==12 {
        let diff=scale(plus(inc,low,-1.),h);
        let dr=diff.v/(vec3f(0.001)+max(abs(r),abs(r+h*inc.v)));
        let dp=diff.a/(vec3f(47.71345/carrier)+max(abs(p),abs(p+h*inc.a)));
        err=sqrt((dot(dr,dr)+dot(dp,dp))/6.);
    }
    if model==16 {
        let diff=plus(plus(plus(plus(plus(scale(a,71./57600.),c,-71./16695.),d,71./1920.),e,-17253./339200.),f,22./525.),last.rate,-1./40.);
        err=h*error(diff);
    }
    if model==13 || model==14 {
        err=h*error(plus(d,last.rate,-1.))/6.;
        if adams {err=h*error(plus(inc,low,-1.))*(19./270.);}
        err=max(err,abs(last.residual-start.residual)/select(15.,8.,model==14));
    }
    return Step(scale(inc,h),last,err);
}
fn partialStep(s:Step,first:Rate,h:f32,t:f32)->Rate {
    let u=1.-t;
    return plus(plus(scale(s.delta,t*t*(1.+2.*u)),first,h*t*u*u),s.end.rate,-h*t*t*u);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u){
    let j=id.x*60u;
    if j>=arrayLength(&shots){return;}
    setCarrier(j);
    let width=arrayLength(&out)/(arrayLength(&shots)/60u);
    let k=id.x*width;
    clearRow(k,width);
    let origin=input3(j); let h0=shots[j+7];let mode=shots[j+6];
    let limit=shots[j+55];let tol=max(shots[j+57],2.e-7);
    var plane=vec3f(0);
    if scene[9]>0. {
        plane=input3(j+52);
        if length(plane)<0.1 {plane=tangent(normalize(origin),vec3f(-origin.y,origin.x,0));}
    }
    var cap=min(shots[j+56],select(20.,25.,model==12 || model==13));
    if model==15 {cap=min(cap,clamp(4.*pow(tol*1e6,0.2),0.5,6.));}
    var rel=vec3f(0);var p=input3(j+3);var apex=origin;
    var travel=vec4f(0);var h=cap;
    var dr=vec3f(0);var dp=vec3f(0);var ds=vec4f(0);
    if shots[j+8]==2. {
        rel=input3(j+24);p=input3(j+27);apex=input3(j+19);
        travel=vec4f(input3(j+15),shots[j+18]);
        dr=input3(j+30);dp=input3(j+33);ds=vec4f(input3(j+36),shots[j+39]);
        cap=shots[j+40]; h=shots[j+41];
    } else {
        cap*=min(1.,-shots[j+8]/clamp(sqrt(shots[j+57]*1e6),0.0625,1.));
        h=select(cap,min(0.029979246,cap),model==12);
        let x=normalization*plasma(origin);
        if x>1e-12 {
            let n=index2(x,field(origin,mode).y,select(p,normalize(origin),model==16),mode);
            if n.x<=0. {return;}
            p*=sqrt(n.x);
        }
    }
    var altitude=h0;
    if shots[j+8]==2. {altitude=shots[j+42];}
    var booker=model==12 && normalization*plasma(origin+rel+dr)>0.1;
    var initial=flow(origin+(rel+dr),altitude,p+dp,plane,mode,booker);
    var history=0u;var b=Rate();var c=Rate();var d=Rate();
    var status=0.;var steps=0u;var peak= -1.;
    for(var trial=0u;trial<1024u;trial++){
        let r=origin+(rel+dr);let mom=p+dp;
        let z=altitude;
        var upper=cap;
        // Resolve narrow E/F layers on the way to near-critical P turns.
        // Embedded error estimates can miss a whole density interval.
        if model==16 && z>=60. && z<=500. {upper=min(upper,5.);}
        if model<=14 && z>=60. && z<=select(140.,145.,model==14) {upper=min(upper,2.);}
        if h>upper {h=upper;history=0;}
        let s=step(r,z,mom,plane,mode,booker,h,initial,b,c,d,history==3);
        let err=s.err;
        var next=h;
        if model==12 || model==16 {
            next=clamp(h*clamp(0.9*pow(tol/max(err,1e-20),0.2),0.2,2.),0.001,cap);
        }
        if !(err<=tol) || !(length(s.delta.v)<=h*2.) {
            if h<=0.001 {break;}
            h=max(0.001,min(next,h*0.5)); history=0;
            continue;
        }
        if model==13 || model==14 {
            let bound=clamp(tol*1000.,1e-5,0.01);
            let invalid=!(abs(s.end.residual)<=bound);
            // Allow for f32 roundoff at the tightest tolerances.
            if invalid || abs(s.end.residual-initial.residual)>max(bound*0.01,1e-6) {
                if h>0.001 {h=max(0.001,h*0.5); history=0; continue;}
                if invalid {break;}
            }
            if history==3 && err<tol/64. {next=min(cap,2.*h);}
            d=c;c=b;b=initial.rate;history=min(3u,history+1);
            if h!=next {history=0;}
        }
        var inc=s.delta;
        var hi=1.;
        var alt=height(r,z,inc.v);
        let va=dot(r,initial.rate.v);let vb=dot(r+inc.v,s.end.rate.v);
        // Check for an intervening extremum before bracketing a grazing contact.
        // Roundoff in a horizontal launch can make the initial
        // velocity a few ulps negative. The launch itself is never a hit.
        let airborne=travel.x>0. || h0>1.e-6;
        if va*vb<0. && airborne {
            let t=va/(va-vb);
            let offset=rel+(dr+partialStep(s,initial.rate,h,t).v);
            let a=height(r,z,partialStep(s,initial.rate,h,t).v);
            if a<0. || a>=scene[3] {alt=a;hi=t;}
            else if length(origin+offset)>length(apex){apex=origin+offset;}
        }
        let land=alt<=0. && va<0. && airborne;
        if land || alt>=scene[3] || travel.w+ds.w+inc.travel.w>=limit {
            var lo=0.;status=select(-1.,1.,land);
            if !land && alt<scene[3] {status=3.;}
            for(var it=0u;it<20;it++){
                let t=(lo+hi)*0.5;
                let mid=partialStep(s,initial.rate,h,t);
                let a=height(r,z,mid.v);
                if travel.w+ds.w+mid.travel.w>=limit {hi=t;status=3.;}
                else if (land && a<=0.) || a>=scene[3] {hi=t;status=select(-1.,1.,land);}
                else {lo=t;}
            }
            inc=partialStep(s,initial.rate,h,hi);
        }
        // Keep sub-quantum updates separate across long paths and checkpoints.
        altitude=height(r,z,inc.v);
        dr+=inc.v; dp+=inc.a; ds+=inc.travel;
        let dx=round(dr*1024.)/1024.;let dk=round(dp*4194304.)/4194304.;
        let dl=round(ds*1024.)/1024.;
        rel+=dx;dr-=dx;p+=dk;dp-=dk;travel+=dl;ds-=dl;
        steps++;
        let end=origin+(rel+dr);
        if length(end)>length(apex) {apex=end;}
        if status!=0. {break;}
        if width>44 && steps%2==0 {
            if width==47 {
                let value=abs(dot(normalize(end),input3(j+52)));
                if value>peak {peak=value;write3(k+44,end);}
            }else{write3(k+44+(steps/2-1)*3,end);}
        }
        h=next;
        if steps==256 {status=2.;break;}
        initial=s.end;
        if model==12 {
            let switchSheet=normalization*plasma(end)>0.1;
            if switchSheet!=booker {
                booker=switchSheet;
                initial=flow(end,altitude,p+dp,plane,mode,booker);
            }
        }
    }
    if status==2. {
        finish(k,status,origin+rel,p,travel,apex,steps);
        write3(k+16,rel);write3(k+19,p);write3(k+22,dr);write3(k+25,dp);
        write3(k+28,ds.xyz);out[k+31]=ds.w;out[k+32]=cap;out[k+33]=h;out[k+34]=altitude;
    } else if status!=0. {
        var pos=origin+(rel+dr);
        if status!=3. {pos=normalize(pos)*(earth+select(scene[3],0.,status==1.));}
        finish(k,status,pos,p+dp,travel+ds,apex,steps);
    }
}
