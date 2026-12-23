#version 330
in vec2 uv;
out vec4 frag;
uniform sampler2D sky;
uniform sampler3D lattice;

uniform float t;
uniform int shot;
uniform vec2 dims;
uniform float seed;
uniform float sunX;
uniform float sunEl;
uniform float drama;
uniform vec4 cam; // cam pitch, roll, height, dolly
uniform vec4 lens; // fov, yaw, tilt, cloud cover
// The main take and the gently moving hold share one physical camera.
uniform float phase;
uniform float period;
uniform float cameraLead;
float rainw(){
    return shot==0 ? smoothstep(.224,.67,t) : (shot==2?1.-smoothstep(0.,.43,t):0.);
}
#define PI 3.14159265359
float sat(float a){return clamp(a,0.,1.);}
float hash(vec2 p){vec3 p3=fract(vec3(p.xyx)*.1031);p3+=dot(p3,p3.yzx+33.33);return fract((p3.x+p3.y)*p3.z);}
float n2(vec2 q){return textureLod(lattice,(vec3(q,52.)+.5)/128.,0.).b;}
float fbm(vec2 x){float a=.0;float s=.55;for(int i=0;i<7;i++){a+=s*n2(x);s*=.503;x=x*mat2(1.62,-1.09,1.19,1.58);}return a;}
mat2 r2(float a){return mat2(cos(a),sin(a),-sin(a),cos(a));}
vec3 sampleSky(vec3 v){
    vec2 p=v.xy/max(.02,v.z);
    vec2 c=(p-vec2(0.,.76))/vec2(2.9,1.68)+.5;
    vec3 k=textureLod(sky,clamp(c,vec2(.0001),vec2(.9999)),0.).rgb;
    if(v.z<.1)k=mix(k,vec3(.10,.21,.34),1.-smoothstep(.02,.1,v.z));
    return k;
}
vec3 mountain(vec3 dir, vec3 sun){
    vec3 c=sampleSky(dir);
    float g=pow(max(0.,dot(dir,sun)),11.0)*(1.-rainw());
    float vx=dir.x/max(.06,dir.z);
    for(int i=0;i<6;i++){
        float z=float(i);
        vec2 id=vec2(vx*(2.5-.09*z)+seed*13.,7.8*z+11.5);
        float m=fbm(id);
        float dh=m*(.195-.019*z)-.022-.004*z-.042*g;
        float l=(max(.006+.0002*z,dh)-dir.y);
        float a=smoothstep(-.00085,.00085,l);
        float f=z/5.;
        vec3 base=mix(vec3(.261,.231,.236),vec3(.009,.022,.042),pow(f,.65));
        base+=vec3(.94,.32,.064)*g*(.54-.43*f)*(.66+sat(l*19.));
        float mist=.88*sat(l*20.)*(.20+.9*fbm(1.3*id+vec2(3.,dir.y*23.)));
        base+=mist*mix(vec3(.27,.22,.17),vec3(.046,.067,.084),f)*.72;
        base=mix(base,mix(vec3(.026,.054,.073),vec3(.165,.24,.28),1.-f*.84)*.49, rainw());
        c=mix(c,base,a);
    }
    return c;
}
vec3 film(vec3 col){
    col=max(vec3(.0),col);
    col=col*(2.51*col+.03)/(col*(2.43*col+.59)+.14);
    col=pow(clamp(col,.0,1.),vec3(.5));
    col=mix(vec3(dot(col,vec3(.2,.69,.11))),col,1.04);
    col+=vec3(.013,.023,.033)*(1.-col);
    col*=1.-.26*pow(length((uv-.5)*vec2(1.21,1.)),2.);
    float grain=(hash(uv*dims+79.)+hash(uv*dims*3.77)-1.);
    col+=vec3(.013)*grain;
    return col;
}
float lineAA(float q,float w,float dx){
    return sat((w+dx*.73-abs(q))/max(.00002,1.46*dx))*min(1.,2.*w/max(dx,.00001));
}
float gridAA(float x, float size, float lineW,float dx){
    float s=(fract(x/size+.5)-.5)*size;
    float a=lineAA(s,lineW,dx);
    return mix(a,2.*lineW/size,smoothstep(.17,.6,dx/size));
}
// Short streaks through the frustum, with a speed gradient by distance.
float drops(vec2 q,float tm,float density,float scale){
   q=vec2(q.x-.23*q.y,q.y)*scale;
   q.y+=tm*4.;
   // Wrap the falling rain outside the frustum. At phase zero all original
   // cell IDs, including the two offset layers, are exactly the same.
   if(period>0.){
       float rows=round(tm*4.*period/9.);
       float low=floor(tm*4.)-4.;
       q.y=low+mod(q.y-low+rows*phase,rows);
   }
   vec2 id=floor(q);
   vec2 p=fract(q);
   float m=hash(id);
   float x=.08+.84*hash(id+12.11);
   float y=.16+.68*hash(id+19.3);
   vec2 delta=(p-vec2(x,y));
   float r=abs(delta.x-.94*delta.y);
   float fall=(1.-smoothstep(.0,.047+.033*(1.-m),r))*(1.-smoothstep(.0,.104+.076*m,abs(delta.y)));
   return step(1.-density,m)*fall;
}
float impacts(vec2 p,float tm){
    vec2 id=floor(p);vec2 z=fract(p)-.5;
    float idx=hash(id);
    z+=.24*vec2(idx-.5,hash(id+5.6)-.5);
    float rate=tm*(.79+.45*idx);
    float age=fract(rate+hash(id+3.8)*3.+round(rate*period/9.)*phase);
    float r=length(z)-age*.34;
    return smoothstep(.31,.77,idx)*(1.-age)*(1.-age)*(1.-smoothstep(.0,.021,abs(r))+.28*(1.-smoothstep(.0,.021,abs(r+.065))));
}
vec3 farm(vec3 ro,vec3 rd,vec3 sun,mat2 turn){
    // Panel tables, aluminium frames, interconnect ribbons and front busbars.
    vec3 dir=rd;
    ro.xz=turn*ro.xz;
    rd.xz=turn*rd.xz;
    float slope=lens.z;
    vec3 N=normalize(vec3(0.,1.,slope));
    const float span=4.5;
    const float pitch=6.1;
    const float width=13.52;
    const float stepX=13.84;
    float entry=(ro.y-.5*span*slope)/(-rd.y);
    float z0=ro.z+rd.z*entry;
    float band=floor((z0+pitch*.5)/pitch);
    float d=1e8;
    float side=0.,brace=0.;
    vec2 id;vec3 p;
    float flip=sign(rd.z);
    for(int i=-1;i<3;i++){
        float ind=band+float(i)*flip;
        float ct=pitch*ind;
        float h=-(ro.y+slope*(ro.z-ct))/(rd.y+rd.z*slope);
        float edgeDist=(ct-flip*.5*span-ro.z)/rd.z;
        vec3 edge=ro+edgeDist*rd;
        float dy=flip*.5*span*slope-edge.y;
        float xside=edge.x-stepX*round(edge.x/stepX);
        if(edgeDist>0.&&edgeDist<d&&abs(xside)<width*.5&&dy>=0.&&dy<.115){
            d=edgeDist; side=1.;brace=dy;
        }
        float postDist=(ct-.7*flip-ro.z)/rd.z;
        vec3 edge2=ro+postDist*rd;
        float xpost=edge2.x-stepX*round(edge2.x/stepX);
        float xn=abs(fract((xpost+width*.5)/2.704)-.5);
        if(postDist>0.&&postDist<d&&abs(xpost)<width*.5&&edge2.y<.0&&edge2.y>-1.62&&(xn<.023||abs(edge2.y+.16)<.063)){
            d=postDist; side=2.;
        }
        vec3 P=ro+h*rd;
        vec2 local=vec2(P.x-stepX*round(P.x/stepX),P.z-ct);
        if(h>0. && h<d && abs(local.y)<.5*span && abs(local.x)<.5*width && dot(rd,N)<.0){
            d=h; side=0.;
            p=vec3(local.x,P.y,local.y);
            id=vec2(round(P.x/stepX),ind);
        }
    }
    if(d>720.){ // between racks
        float dd=(ro.y+1.5)/-rd.y;
        vec3 w=ro+rd*dd;
        float m=n2(w.xz*1.31)+.72*n2(w.xz*17.);
        vec3 soil=vec3(.008,.012,.016)*(m+.1);
        if(shot==1)soil=vec3(.019,.049,.042)*(m*.9+.5);
        float e=fract(w.z/pitch+.5);
        soil*=.49+.32*smoothstep(.6,.95,e);
        return mix(soil,vec3(.024,.037,.048),smoothstep(55.,330.,dd));
    }
    if(side>0.){
        vec3 braceCol=side>1.5?vec3(.009,.013,.018):mix(vec3(.012,.024,.036),vec3(.13,.15,.17),exp(-brace*54.));
        if(side<1.5)braceCol*=.86+.14*sin(brace*210.);
        return mix(braceCol,vec3(.045,.056,.067),1.-exp(-.004*d));
    }
    vec2 p2=p.xz+vec2(width,span)*.5;
    vec2 md=vec2(width/12.,span/2.);
    vec2 cell=md/vec2(6.,12.);
    vec2 ruv=floor(p2/md);
    float noise=hash(id+ruv*vec2(.5433,.114));
    float factor=hash(floor(p2/cell)*.114+id);
    vec3 w=ro+rd*d;
    float dx=lens.x*d/(dims.y);
    vec2 pd=vec2(dx*(1.1+abs(rd.x)/max(.014,-dot(rd,N))),dx*(.87+abs(rd.z)/max(.014,-dot(rd,N))));
    float inter=max(gridAA(p2.x,md.x,.009,pd.x),gridAA(p2.y,md.y,.011,pd.y));
    float cellrim=max(gridAA(p2.x,cell.x,.0012,pd.x),gridAA(p2.y,cell.y,.00115,pd.y));
    float fingers=gridAA(p2.x,cell.x/4.,.00053,pd.x);
    float rimX=lineAA(abs(p.x)-width*.5,.018,pd.x);
    float rimY=lineAA(abs(p.z)-span*.5,.036,pd.y);
    N.x=.0006*(factor-.5)+.002*(noise-.5);
    N.z+=.0012*(noise-.5)+.0024*(hash(id)-.5);
    N=normalize(N);
    vec3 ref=reflect(rd,N); ref.xz=transpose(turn)*ref.xz;
    vec3 lit=sampleSky(ref);
    float h=abs(dot(rd,N));
    float silver=max(max(rimX,rimY),inter);
    float v=sat(dot(ref,sun));
    vec3 warm=vec3(1.46,.657,.226);
    float glint=1.4*pow(v,984.)+4.7*pow(v,7200.);
    float broad=pow(v,24.);
    float fresh=.68+.34*factor+.12*noise;
    float shadow=smoothstep(.3,.7,fbm((w.xz+vec2(130.*t,50.*t))*.013));
    float light=(.42+1.40*shadow);
    vec3 c=vec3(.003,.023,.054)*fresh*(.8+light);
    if(shot==1){
        vec2 wind=vec2(-115.,48.)*.019;
        vec2 loc=w.xz*.019+wind*t;
        float s=fbm(loc+wind*(phase*period/9.));
        if(period>0.){
            float next=fbm(loc+wind*((phase-1.)*period/9.));
            float k=smoothstep(.10,.90,phase);
            s=.5+(mix(s,next,k)-.5)*inversesqrt(k*k+(1.-k)*(1.-k));
        }
        light=.05+2.30*smoothstep(.41,.63,s);
        c=vec3(.003,.025,.068)*fresh*(.33+light);
    }
    float fres=.046+.53*pow(1.-h,4.);
    c+=lit*fres*mix(vec3(.55,.66,.85),vec3(.45,.60,.8),broad)*(.55+.35*noise+.09*factor);
    float rain=rainw();
    c+=warm*glint*fres*pow(1.-rain,2.);
    if(rain>0.&&d<18.){
        vec2 z=w.xz*33.;
        vec2 beads=fract(z)-.5;
        vec2 id=floor(z);
        beads+=.54*vec2(hash(id+3.1)-.5,hash(id+8.6)-.5);
        float rad=.038+.18*pow(hash(id+8.),3.);
        float mark=1.-smoothstep(rad*.63,rad,length(beads));
        float shine=1.-smoothstep(.001,rad*.55,length(beads-.42*rad*vec2(.52,.85)));
        float ip=impacts(w.xz*6.,t*22.);
        c+=rain*vec3(.17,.245,.286)*((shine*.91+.131*mark)*(1.-smoothstep(1.35,5.,d)) + ip*.87*(1.-smoothstep(3.,12.,d)));
    }
    c*=1.-.74*sat(1.-light)*float(shot==1);
    vec3 metal=(vec3(.18,.215,.27)*(.5+light*.6)+warm*(broad*.26+glint)*.6*(1.-rain));
    c=mix(c,metal*.88,sat(cellrim*.85+fingers*.77));
    c=mix(c,metal,silver*.99);
    float g=pow(max(0.,dot(dir,sun)),14.);
    vec3 air=vec3(.063,.083,.108)+g*warm*.22;
    air=mix(air,vec3(.079,.136,.178),rain);
    c=mix(c,c*vec3(.46,.65,.79)+vec3(.003,.011,.018)*rain,rain);
    return mix(c,air,(1.-exp(-.003*d))*(shot==1?.32:1.));
}
void main(){
    vec2 frame=(uv-.5)*vec2(dims.x/dims.y,1.);
    frame=r2(cam.y)*frame;
    vec3 rd=normalize(vec3(frame*lens.x,1.));
    rd.yz=r2(-cam.x)*rd.yz;
    vec3 sun=normalize(vec3(sunX,sunEl,1.));
    vec3 ro=vec3(2.3+cam.w*.58,cam.z,cam.w);
    if(shot==0)ro.x=3.8+cam.w*.549+.56*sin((t+cameraLead)*4.6);
    if(shot==1)ro.x=3.75+cam.w*.203;
    vec3 col;
    if(shot>=3 && shot<=6){col=sampleSky(rd);}
    else{
        if(rd.y>-.005)col=mountain(rd,sun);
        else {
            col=farm(ro,rd,sun,r2(lens.y));
            col=mix(col,mountain(vec3(rd.x,0.,rd.z),sun),smoothstep(-.10,-.005,rd.y));
        }
        vec3 bloom=vec3(1.65,.68,.167);
        float m=sat(dot(sun,rd));
        col+=pow(1.-rainw(),3.)*bloom*(.16*pow(m,70.)+.065*pow(m,11.)+.32*pow(m,548.)+.78*pow(m,1240.));
    }
    float wet=rainw();
    if(wet>.001){
        float depth=1.-smoothstep(-.47,-.02,-abs(rd.y));
        float mist=fbm(vec2((uv.x*3.7+2.2*t),uv.y*4.35));
        float haze=.30*(1.-depth)*(.38+1.6*mist);
        col=mix(col,vec3(.101,.155,.186),wet*haze);
        vec2 q=vec2(uv.x*1.7777778,uv.y);
        float a=drops(q*vec2(1.,.247),t*27.,.27,91.);
        float b=drops((q-.27)*vec2(1.,.185),t*34.,.22,47.);
        float cc=drops((q+1.31)*vec2(1.,.196),t*43.,.10,27.);
        col+=wet*vec3(.145,.189,.224)*(a*.77+b*.94+cc*1.05);
        col*=1.-wet*.15;
    }
    frag=vec4(film(col),1.);
}
