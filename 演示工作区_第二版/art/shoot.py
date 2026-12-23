"""Offline path integration of the cloud volume and perspective PV array. OpenGL 3.3."""
from pathlib import Path
import sys,time,argparse,subprocess,os,math
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W.parent/'lib'))
import numpy as np
import moderngl as gl
from PIL import Image
c=gl.create_standalone_context()
vertex='''#version 330
out vec2 uv;
void main(){
 vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));
 uv=p; gl_Position=vec4(p*2.-1.,0.,1.);
}'''
def shader(name):
    g=c.program(vertex_shader=vertex,fragment_shader=(W/(name+'.frag')).read_text(encoding='utf8'))
    return g,c.vertex_array(g,[])
gs,vs=shader('sky')
gf,vf=shader('land')
l=c.texture3d((128,128,128),4,np.random.default_rng(333).integers(0,256,(128,128,128,4),dtype=np.uint8).tobytes())
l.filter=(gl.LINEAR,gl.LINEAR)
l.use(2)
def setu(g,**kw):
    for k,v in kw.items():
        if k in g:g[k].value=v
def controls(shot,t,seed):
    def smooth(x,a,b):
        u=min(1,max(0,(x-a)/(b-a)));return u*u*(3-2*u)
    if shot==0:
        # A continuous flight. Positions in metres relative to the rack centres.
        wind=smooth(t,.216,.69)
        plummet=smooth(t,.13,.795)
        sweep=smooth(t,.02,.605)
        close=smooth(t,.539,1)
        travel=2.1+44.0*(1.0-(1.-t)**1.56)
        pitch=-.138+.059*sweep-.541*close
        height=10.7-8.48*plummet-1.71*close
        return seed,.432+.503*wind,.181,.358,1.-.68*wind,(pitch,.015-.055*sweep+.05*close,height,travel),(.91-.083*sweep+.033*close,.415,.052,.5)
    if shot==1:
        u=smooth(t,0,1)
        return seed,.54,.21,.68,.2,(-.455-.85*u,.015+.169*u,8.5+51.*t,3.4+66.*t),(.91,-.51,.118,.5)
    if shot==2:
        u=smooth(t,.0,.77)
        return seed,.47+.295*(1.-u),.176+.016*t,-.34,.85+.15*u,(-.347+.393*u,.043-.05*u,1.+13.*t,4.1+21.*t),(.81,-.43,.061,.5)
    if shot==7:return seed,.48,.124-.021*t,-.302,.95,(-.079+.13*t,-.021+.021*t,1.08+.38*t,4.57+.34*t),(.778,.23,.014,.47)
    if shot==8:return seed,.58,.139,.28,.97,(-.186+.09*t,.013-.012*t,1.54+.2*t,-2.+t*1.),(.68,-.65,.04,.58)
    if shot==3:return seed,.91,.106,.85,.4,(.375,0.,.0,.0),(.51,0.,0.,.91)
    if shot==4:return seed,.60,.232,.85,.07,(.38,0.,.0,.0),(.6,0.,0.,.61)
    if shot==5:return seed,.32,.335,-.06,.68,(.343,0.,.0,.0),(.58,0.,0.,.32)
    if shot==6:return seed,.52,.284,.239,.92,(.337,0.,.0,.0),(.63,0.,0.,.5)
def setup(w,h,sz):
    global sky,window,ts,fc,fbo
    ts=(int(sz),int(sz*.58))
    sky=c.texture(ts,4,dtype='f2');sky.filter=(gl.LINEAR,gl.LINEAR);sky.use(1)
    window=c.framebuffer([sky])
    fc=c.texture((w,h),4,dtype='f1');fbo=c.framebuffer([fc])
    setu(gs,dims=ts,lattice=2)
    setu(gf,dims=(w,h),lattice=2,sky=1)
def frame(shot,t,seed,samples):
    seed,cover,se,sx,dr,cam,lens=controls(shot,t,seed)
    par=dict(t=t,seed=seed,sunEl=se,sunX=sx,drama=dr,profile=shot)
    window.use()
    setu(gs,**par,samples=samples,cover=cover)
    vs.render(vertices=3)
    fbo.use()
    setu(gf,**par,shot=shot,cam=cam,lens=lens)
    vf.render(vertices=3)
    return fbo.read(components=3,alignment=1)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--shot',type=int,default=0)
    a.add_argument('--seeds',default='1')
    a.add_argument('--pos',type=float,default=.5)
    a.add_argument('--name',default="test")
    a.add_argument('--width',type=int,default=960)
    a.add_argument('--ss',type=int,default=1)
    a.add_argument('--sz',type=int,default=1720)
    a.add_argument('--samples',type=int,default=90)
    a.add_argument('--duration',type=float,default=0)
    a.add_argument('--fps',type=int,default=24)
    a.add_argument('--crf',type=float,default=18)
    o=a.parse_args()
    w,h=o.width,int(o.width*9/16)
    setup(o.ss*w,o.ss*h,o.sz)
    for seed in map(float,o.seeds.split(',')):
        start=time.time()
        if o.duration:
            count=round(o.duration*o.fps)
            cmd=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-video_size',f'{w*o.ss}x{h*o.ss}','-framerate',str(o.fps),'-i','-','-vf',f'vflip,scale={w}:{h}:flags=lanczos:out_color_matrix=bt709:out_range=tv,format=yuv420p','-vcodec','libx264','-pix_fmt','yuv420p','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709','-crf',str(o.crf),'-tune','film','-g','24','-bf','3','-threads','6','-preset','medium','-an','-movflags','+faststart','-y',str(W/(o.name+'.mp4'))]
            pr=subprocess.Popen(cmd,stdin=subprocess.PIPE)
            for i in range(count):
                im=frame(o.shot,i/(count-1),seed,o.samples)
                pr.stdin.write(im)
                if i%24==0:print('frame',i,'of',count,'elapsed',round(time.time()-start,2),flush=True)
            pr.stdin.close()
            assert pr.wait()==0
        else:
            dst=W/f'{o.name}{seed:g}.png'
            pic=Image.frombytes("RGB",(w*o.ss,h*o.ss),frame(o.shot,o.pos,seed,o.samples)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            if o.ss>1:pic=pic.resize((w,h),Image.Resampling.LANCZOS)
            pic.save(dst)
        print('shot',o.shot,seed,round(time.time()-start,3),flush=True)
