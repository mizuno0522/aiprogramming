import sys, math, json, random
import numpy as np
from PIL import Image
img=np.array(Image.open(sys.argv[1]).convert('L'))
img=np.flipud(img); img=np.fliplr(img); img=np.flipud(img)
occ=(img<128); H,W=occ.shape; res=0.01; ox=-W*res/2; oy=-H*res/2
def ray(px,py,a):
    step=res/2
    for i in range(int(2.0/step)):
        r=i*step; gx=int((px+r*math.cos(a)-ox)/res); gy=int((py+r*math.sin(a)-oy)/res)
        if gx<0 or gy<0 or gx>=W or gy>=H: return 0.0
        if occ[gy,gx]: return r
    return 2.0
ANG={'fc':0,'fl':math.radians(45),'fr':-math.radians(45),'sl':math.radians(90),'sr':-math.radians(90)}
def reward(o,steer):
    fc,fl,fr,sl,sr=o
    r=-abs((sl-0.25)/0.3)
    if sl<0.15:r-=2
    if sl>1.0:r-=0.5
    if min(fc,fl,fr)<0.15:r-=2
    if sr<0.15:r-=1
    r-=0.05*abs(steer); r+=0.5
    return r*0.2
def run(policy,yaw0=0.0,dt=0.02,max_steps=1000,noise=True,seed=0):
    random.seed(seed)
    x,y,yaw=-2.5,2.2,yaw0; v=0.0; t=0.0
    filt=None; queue=[]; obs=None; last_sonar=-1
    R=[];G=0;traj=[]
    for k in range(max_steps):
        # sonar 5Hz
        if t-last_sonar>=0.2-1e-9:
            last_sonar=t
            d=[ray(x,y,yaw+ANG[n]) for n in ['fc','fl','fr','sl','sr']]
            if noise: d=[max(0,min(2,v_+random.gauss(0,0.01+0.02*v_))) for v_ in d]
            filt=d if filt is None else [0.5*a+0.5*b for a,b in zip(d,filt)]
            queue.append((t+0.05+random.uniform(-.02,.02),list(filt)))
        while queue and queue[0][0]<=t: obs=queue.pop(0)[1]
        if obs is None: obs=[ray(x,y,yaw+ANG[n]) for n in ['fc','fl','fr','sl','sr']]
        thr,steer=policy(obs)
        steer_c=max(-1,min(1,steer)); thr=max(-1,min(1,thr))
        v+=(thr-v)*dt/0.15
        yaw+= thr/0.6*math.tan(steer_c)*dt
        x+=v*dt*math.cos(yaw); y+=v*dt*math.sin(yaw); t+=dt
        # observation after action: in env, obs is the latest delayed value
        while queue and queue[0][0]<=t: obs=queue.pop(0)[1]
        r=reward(obs,steer_c); R.append(r)
        traj.append((round(x,3),round(y,3)))
        if min(obs)<=0.05: return dict(steps=k+1,ret=sum(R),disc=sum(r*0.99**i for i,r in enumerate(R)),crash=True,yaw=yaw,traj=traj,R=R)
    return dict(steps=max_steps,ret=sum(R),disc=sum(r*0.99**i for i,r in enumerate(R)),crash=False,yaw=yaw,traj=traj,R=R)
class PD:
    def __init__(s,sign,thr=0.4): s.sign=sign;s.prev=0;s.thr=thr
    def __call__(s,o):
        e=o[3]-0.25; de=e-s.prev; s.prev=e
        return s.thr, s.sign*(2.0*e+0.5*de)
class Center:
    def __init__(s,thr=0.4): s.prev=0;s.thr=thr
    def __call__(s,o):
        e=(o[3]-o[4]); de=e-s.prev; s.prev=e
        e2=(o[1]-o[2])
        return s.thr, 1.0*e+0.5*e2+0.5*de
out={}
start=[ray(-2.5,2.2,ANG[n]) for n in ['fc','fl','fr','sl','sr']]
out['start_sonar']=start; out['start_reward']=reward(start,0)
pol={
 'crash_left':lambda o:(1.0,1.0),
 'crash_right':lambda o:(1.0,-1.0),
 'stop':lambda o:(0.0,0.0),
 'straight':lambda o:(0.4,0.0),
 'pd_wrong':PD(-1),
 'pd_fixed':PD(+1),
 'center':Center(),
}
for k,p in pol.items():
    r=run(p); out[k]={kk:r[kk] for kk in ['steps','ret','disc','crash']}
    if k in('pd_wrong','pd_fixed','center','crash_left'): out[k]['traj']=r['traj'][::5]
    print(k,out[k]['steps'],round(r['ret'],2),round(r['disc'],2),r['crash'])
# reward shape curve
out['curve']=[(round(s,3),reward([2,2,2,s,1.0],0)) for s in np.arange(0,2.001,0.01)]
# reset bug: start yaw vs steps to crash going straight at 0.4
yy=[]
for deg in range(-180,181,10):
    r=run(lambda o:(0.4,0.0),yaw0=math.radians(deg),noise=False)
    yy.append((deg,r['steps'],r['crash']))
out['yaw_scan']=yy
print(yy)
json.dump(out,open(sys.argv[2],'w'))
