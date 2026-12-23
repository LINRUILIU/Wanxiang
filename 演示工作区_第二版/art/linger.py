"""Render a camera move and a matching periodic weather pass for each live slide."""
from pathlib import Path
import subprocess, time, sys
import shoot as s

TARGET = Path(__file__).parent / 'live'
TARGET.mkdir(exist_ok=True)
FPS = 30
TAKES = [('stormflight', 9, 4.5), ('overhead', 9, 9), ('sundown', 10, 12)]

def draw(i, t, phase=0., period=0.):
    seed, cover, elevation, azimuth, drama, _, _ = s.controls(i, t, 7.)
    # Brake only the camera over its final two seconds. Rain continues at
    # normal speed and the weather at the join comes from the same shader.
    edge = 2. / TAKES[i][1]
    u = max(0., (t-1.+edge)/edge)
    lead = edge*u**3*(1.-u)
    cam, lens = s.controls(i, min(1., t+lead), seed)[-2:]
    par = dict(t=t, seed=seed, sunEl=elevation, sunX=azimuth, drama=drama,
               profile=i, phase=phase, period=period)
    if not period or not phase or i==2:
        s.window.use()
        s.setu(s.gs, **par, samples=88, cover=cover)
        s.vs.render(vertices=3)
    s.fbo.use()
    s.setu(s.gf, **par, shot=i, cam=cam, lens=lens, cameraLead=lead)
    s.vf.render(vertices=3)
    return s.fbo.read(components=3,alignment=1)

def write(i, loop):
    name, length, period = TAKES[i]
    n = round(FPS*(period if loop else length))
    output = TARGET / (name + ('-hold' if loop else '') + '.mp4')
    crf = ([22.5,24.5,24.5] if loop else [22,22.5,22.5])[i]
    t0 = time.time()
    cmd = ['ffmpeg','-nostdin','-hide_banner','-loglevel','error',
           '-f','rawvideo','-pix_fmt','rgb24','-video_size','3840x2160','-framerate',str(FPS),'-i','-',
           '-vf','vflip,scale=1920:1080:flags=lanczos:out_color_matrix=bt709:out_range=tv,format=yuv420p',
           '-vcodec','libx264','-pix_fmt','yuv420p','-colorspace','bt709','-color_trc','bt709',
           '-color_primaries','bt709','-crf',str(crf),'-g','60','-bf','3','-threads','7',
           '-preset','slow' if loop and i else 'medium','-an','-movflags','+faststart','-y',str(output)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for j in range(n):
            # The last frame of the moving shot is frame zero of the hold.
            # Advance directly to frame one to avoid a duplicate at the join.
            frame = draw(i,1.,((j+1)%n)/n,period) if loop else draw(i,j/(n-1))
            proc.stdin.write(frame)
        proc.stdin.close()
        assert proc.wait()==0
    print(output.name, output.stat().st_size, round(time.time()-t0,2),'s',flush=True)

if __name__ == '__main__':
    s.setup(3840,2160,1900)
    print(s.c.info['GL_RENDERER'],flush=True)
    for i in (list(map(int,sys.argv[1:])) or range(3)):
        write(i,False)
        write(i,True)
