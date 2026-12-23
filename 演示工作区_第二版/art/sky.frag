#version 330
in vec2 uv;
out vec4 frag;
uniform sampler3D lattice;
uniform vec2 dims;
uniform float t;
uniform float seed;
uniform float cover;
uniform float sunEl;
uniform float sunX;
uniform float drama;
uniform int samples;
uniform int profile;
uniform float phase;
uniform float period;
float cloudTime;
float wetness(){
  if(profile==0)return smoothstep(.205,.65,t);
  if(profile==2)return 1.-smoothstep(.0,.49,t);
  return 0.;
}
#define PI 3.14159265358979
float sat(float v){return clamp(v,0.,1.);}
float hash(vec2 p){vec3 p3=fract(vec3(p.xyx)*.1031);p3+=dot(p3,p3.yzx+33.33);return fract((p3.x+p3.y)*p3.z);}
float n(vec3 p){return textureLod(lattice,(p+0.5)/128.,0.).r;}
float n2(vec2 p){return textureLod(lattice,(vec3(p,0.)+.5)/128.,0.).g;}
float field(vec3 p,float detail){
    float h=(p.y-1.15)/2.8;
    if (h<=0.||h>=1.)return 0.;
    p.x+=seed*17.531+cloudTime*.95;
    if(profile==0){p.x+=4.55*cloudTime;p.z-=cloudTime*1.41;}
    if(profile==2){p.x-=2.7*cloudTime;p.z+=cloudTime*1.35;}
    p.z-=seed*11.31+cloudTime*.35;
    vec2 a=(p.xz+vec2(.8,.15)*h)*vec2(.26,.39);
    float weather=.62*n2(a*.56)+.38*n2(a*1.16);
    float he=mix(.16,1.,smoothstep(.28,.79,weather+.12*(cover-.5)));
    float layer=smoothstep(.0,.065,h)*(1.-smoothstep(.19,1.,h/he));
    if (layer<.005) return 0.;
    vec3 q=(p+vec3(h*.75-.3*cloudTime,.0,h*.27))*vec3(1.04,1.35,1.14);
    float m=.5*n(q*.93)+.28*n(q*1.96)+.14*n(q*4.3)+.08*n(q*8.8);
    float val=weather*.79+.73*m-1.118+cover*.67-(1.-layer)*.43;
    if(val<-.065) return 0.;
    if(detail>.0){
        float edge=abs(n(q*15.26+cloudTime*.64)-.5)*.165+abs(n(q*32.+cloudTime)-.5)*.116+abs(n(q*67.)-.5)*.055;
        if (detail>.7)edge+=.036*abs(n(q*124.)-.5)+.021*abs(n(q*260.)-.5);
        val+=(edge-.092)*detail*.97;
    }
    return max(0.,val)*layer;
}
vec3 cumulus(vec3 v,vec3 sun,vec3 bg,float mu,vec2 rayUV){
    if(v.y<.037)return bg;
    float start=1.15/v.y,finish=min(32.,3.95/v.y);
    float stepSz=(finish-start)/float(samples);
    float s=start+stepSz*hash(rayUV*dims);
    float tr=1.;
    vec3 col=vec3(0.);
    vec3 sunTint=mix(vec3(1.08,1.09,1.1),vec3(1.56,.735,.26),drama);
    float glare=pow(max(mu,0.),16.);
    for(int i=0;i<224;i++){
        if(i>=samples || tr<.006)break;
        vec3 p=v*s;
        float depth=field(p,1.);
        if(depth>0.00015){
            float occl=0.;
            float dist=.036;
            for(int j=0;j<6;j++){
                occl+=field(p+sun*dist,j==0?.64:0.)*dist*1.03;
                dist*=2.20;
            }
            float h=smoothstep(1.12,3.7,p.y);
            float sunlit=1.48*exp(-occl*25.)+.22*exp(-occl*4.2)+.02*exp(-occl*1.65);
            float ice=0.58+.62*smoothstep(.002,.083,depth);
            vec3 ambient=mix(vec3(.066,.097,.157),vec3(.57,.62,.67),h*.95);
            ambient=mix(ambient,vec3(.021,.032,.062)+vec3(.16,.133,.123)*h,drama);
            vec3 closeCloud=(.67+ice*.3)*ambient+sunTint*(ice*sunlit)*(.45+mu*.13+glare*.70+pow(max(mu,0.),112.)*3.6);
            float haze=1.-exp(-s*mix(.028,.052,drama));
            vec3 hazeTint=mix(vec3(.295,.513,.705),mix(vec3(.27,.29,.35),vec3(.98,.53,.21),glare),drama);
            vec3 cloud=mix(closeCloud,hazeTint,haze*.58);
            float darkness=wetness();
            float moody=.54+clamp(.52-occl*.52,.0,.56);
            cloud=mix(cloud,vec3(.067,.113,.153)*moody*(.69+.55*h)+.041*sunTint*sunlit, darkness);
            float a=1.-exp(-depth*stepSz*34.);
            col+=tr*cloud*a;
            tr*=1.-a;
        }
        s+=stepSz;
    }
    vec3 sky=col+bg*tr;
    return mix(bg,sky,smoothstep(.036,.112,v.y));
}
void main(){
    vec2 q=(uv-.5)*vec2(2.9,1.68)+vec2(0.,.76);
    vec3 v=normalize(vec3(q,1.));
    vec3 sun=normalize(vec3(sunX,sunEl,1.));
    float h=max(v.y,.0),mu=dot(v,sun);
    float glow=pow(sat(mu),6.);
    vec3 horizon=mix(vec3(.51,.69,.87),mix(vec3(.24,.24,.23),vec3(1.42,.635,.23),glow),drama);
    vec3 top=mix(vec3(.001,.093,.30),vec3(.002,.019,.057),drama);
    vec3 bg=mix(top,horizon,exp(-h*mix(4.9,8.8,drama)));
    bg+=mix(vec3(.7,.75,.83),vec3(1.5,.57,.14),drama)*(.055*glow+.23*pow(sat(mu),25.)+.54*pow(sat(mu),230.)+1.9*pow(sat(mu),1790.));
    float storm=wetness();
    bg=mix(bg,mix(vec3(.195,.286,.348),vec3(.026,.059,.104),smoothstep(.0,.34,h)),storm);
    // Two passes of the same volume move downwind. Crossfade their radiance
    // before computing the PV reflection, so the sun and the terrain stay put.
    float stride=profile==2 ? period*.053 : 0.;
    cloudTime=t+stride*phase;
    vec3 col=cumulus(v,sun,bg,mu,uv);
    if(stride>0. && phase>.12){
        cloudTime=t+stride*(phase-1.);
        col=mix(col,cumulus(v,sun,bg,mu,uv),smoothstep(.12,.88,phase));
    }
    float disk=1.-smoothstep(.08,.48,storm);
    col+=smoothstep(.999738,.99979,mu)*vec3(8.,6.,3.5)*disk;
    col=mix(col,col*vec3(.34,.43,.53),storm*.8);
    frag=vec4(col,1.);
}
