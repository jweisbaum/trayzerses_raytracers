// B. Face-to-face march on the same gnomonic triangles / tetrahedra
// as fast/mesh.rs. Local coordinates are (along, height, across).
struct Chart { axes:mat3x3f, width:f32, depth:f32, n0:i32, n1:i32, dim:u32 }
struct Vertex { x:vec3f, density:f32 }
fn vertex(chart:Chart,idx:vec3i)->Vertex {
    let m=clamp(idx.y,chart.n0,chart.n1)-chart.n0;
    let h=chart.depth*(f32(idx.y)-0.75*f32(m));
    let uv=chart.width*vec2f(f32(idx.x)-0.37,select(0.,f32(idx.z)-0.63,chart.dim==3));
    let d=sqrt(earth*earth+dot(uv,uv));
    let f=(earth+h)/d;
    let x=vec3f(uv.x*f,h-f*dot(uv,uv)/(earth+d),uv.y*f);
    let point=chart.axes*(x+vec3f(0,earth,0));
    return Vertex(x,sampleAt(point,h).w);
}
fn outward(a:f32,b:f32,c:f32)->f32 {
    if a<=1.e-6 && (b< -1.e-8 || (abs(b)<1.e-8 && c<0.)) {return 0.;}
    let disc=b*b-4.*max(a,0.)*c;
    if disc>0. {
        if b<0. {return 2.*max(a,0.)/(sqrt(disc)-b);}
        if c<0. {return (-b-sqrt(disc))/(2.*c);}
    }
    return 1.e10;
}
fn altitude(x:vec3f)->f32 {
    let d=2.*earth*x.y+dot(x,x);
    return d/(earth+sqrt(earth*earth+d));
}
fn axisSet(i:u32)->vec3u {
    switch i {
        case 0:{return vec3u(0,1,2);}case 1:{return vec3u(1,0,2);}
        case 2:{return vec3u(2,1,0);}case 3:{return vec3u(2,0,1);}
        case 4:{return vec3u(0,2,1);}default:{return vec3u(1,2,0);}
    }
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u){
    let j=id.x*60u;
    if j>=arrayLength(&shots){return;}
    setCarrier(j);
    let width=arrayLength(&out)/(arrayLength(&shots)/60u);
    let k=id.x*width;clearRow(k,width);out[k]=4.;
    let origin=input3(j);let up=normalize(origin);let dir=input3(j+3);
    let along=tangent(up,dir);let axes=mat3x3f(along,up,normalize(cross(up,along)));
    let w=clamp(shots[j+56],1.,30.);let depth=clamp(w/10.,0.1,2.);
    let dim=select(2u,3u,scene[9]==0.);
    let n0=i32(84./depth);let n1=n0+i32(248./depth);
    let chart=Chart(axes,w,depth,n0,n1,dim);
    let h=shots[j+7];let z=h/depth;
    var level=i32(z);
    if level>=n0 {level=n0+i32((z-f32(n0))*4.);}
    if level>=n1 {level=n1+i32(z-f32(n0)-0.25*f32(n1-n0));}
    var base=vec3i(0,level,0);var order=axisSet(0);
    var pos=vec3f(0,h,0);var p=dir*axes;
    var travel=vec4f(0);var apex=origin;
    var search=0u;var init=true;var rebuild=true;
    if shots[j+8]==2. {
        pos=input3(j+24);p=input3(j+27);base=vec3i(input3(j+30));
        order=vec3u(input3(j+33));apex=input3(j+19);
        travel=vec4f(input3(j+15),shots[j+18]);init=false;
    }
    var v:array<Vertex,4>;var g:array<vec3f,4>;
    var steps=0u;var ties=0u;
    for(var count=0u;count<4096;count++){
        if rebuild {
            var idx=base;
            for(var i=0u;i<=dim;i++){
                v[i]=vertex(chart,idx);
                if i<dim {idx[order[i]]++;}
            }
            rebuild=false;
        }
        let a=v[1].x-v[0].x;let b=v[2].x-v[0].x;
        let c=select(vec3f(0,0,1),v[3].x-v[0].x,dim==3);
        let vol=dot(a,cross(b,c));
        g[1]=cross(b,c)/vol; g[2]=cross(c,a)/vol;
        if dim==3 {g[3]=cross(a,b)/vol;}
        g[0]= -g[1]-g[2]-g[3];
        var beta=vec4f(1,0,0,0);
        var grad=vec3f(0);var value=0.;var lowest=1.;
        for(var i=0u;i<=dim;i++){
            beta[i]+=dot(g[i],pos-v[0].x);
            lowest=min(lowest,beta[i]);
            grad-=g[i]*(v[i].density-v[0].density);
            value+=beta[i]*v[i].density;
        }
        if init {
            if lowest< -1.e-5 {
                search++;
                let permutations=select(2u,6u,dim==3);
                if search>=2*permutations {return;}
                order=axisSet(search%permutations);base.y=level+i32(search/permutations);
                rebuild=true;continue;
            }
            if value>=1. {return;}
            p*=sqrt(1.-value);init=false;
        }
        let center=vec3f(0,earth,0);
        if lowest< -0.002 || pos.y+earth<0.45*length(pos+center){return;}
        var face=0u;var dt=1.e10;
        for(var i=0u;i<=dim;i++){
            let t=outward(beta[i],dot(g[i],p),dot(g[i],grad)*0.25);
            if t<dt {face=i;dt=t;}
        }
        if dt>10000. {return;}
        if dt>1.e-9 {
            let start=pos;
            var end=pos+dt*(p+grad*(0.25*dt));
            let alt=altitude(end);
            var status=0.;
            if (alt<=0. && dot(end+center,p+grad*(0.5*dt))<0.) || alt>=scene[3] {
                status=select(1.,-1.,alt>=scene[3]);
                var lo=0.;var hi=dt;
                for(var i=0u;i<18;i++){
                    let mid=(lo+hi)*0.5;
                    let z1=altitude(pos+mid*(p+grad*(0.25*mid)));
                    if z1<=0. || z1>=scene[3] {hi=mid;}else{lo=mid;}
                }
                dt=hi;end=pos+dt*(p+grad*(0.25*dt));
            }
            for(var i=0u;i<4;i++){
                let speed=length(p+grad*(0.5*gauss[i]*dt));
                travel+=vec4f(1.,speed,speed*speed,0.)*(weight[i]*dt);
            }
            travel.w+=earth*atan2(length(cross(start+center,end-start)),dot(start+center,end+center));
            p+=grad*(0.5*dt);pos=end;steps++;ties=0;
            let world=axes*(pos+center);
            if length(world)>length(apex){apex=world;}
            if status!=0. {finish(k,status,world,axes*p,travel,apex,steps);return;}
            if width>44 && steps%8==0 {write3(k+44+(steps/8-1)*3,world);}
        } else {
            ties++;
            if ties>8 {return;}
        }
        // The next simplex shares a face. Retain all but one vertex.
        var slot=face;
        if face==0 {
            base[order.x]++;
            order=select(order.yxz,order.yzx,dim==3);
            for(var i=0u;i<dim;i++){v[i]=v[i+1];}
            slot=dim;
        } else if face==dim {
            base[order[dim-1]]--;
            order=select(order.yxz,order.zxy,dim==3);
            for(var i=dim;i>0;i--){v[i]=v[i-1];}
            slot=0;
        } else {
            order=select(order.xzy,order.yxz,face==1);
        }
        if steps==2048 {
            finish(k,2.,axes*(pos+center),axes*p,travel,apex,steps);
            write3(k+16,pos);write3(k+19,p);
            write3(k+22,vec3f(base));write3(k+25,vec3f(order));return;
        }
        var idx=base;
        for(var i=0u;i<slot;i++){idx[order[i]]++;}
        v[slot]=vertex(chart,idx);
    }
}
