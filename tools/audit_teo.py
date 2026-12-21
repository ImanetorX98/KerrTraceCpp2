"""Independent Teo checks. Requires NumPy and SciPy.
c++ -std=c++17 -O3 -pthread -I. tools/teo_probe.cpp -o /tmp/teo_probe
python3 tools/audit_teo.py /tmp/teo_probe
Optional: run /tmp/teo_probe EXISTING_EMPTY_DIRECTORY for 12 equatorial masks.
"""
import subprocess
import sys
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

scale = np.pi/6/1279
cx, cy = 639.5, 359.5


def coord(l):
    return brentq(lambda x: x*np.hypot(1,x)+np.arcsinh(x)-l, -400, 400)


def metric(x, t, j, sphere):
    # Signed x instead of proper distance; Teo (1998) eqs 26,28, rho=1.
    r = 1+x*x
    n = 1 if sphere else 1+(4*j*np.cos(t))**2/r
    w = 2*j/r**3
    g = (r*n*np.sin(t))**2
    return np.array([[g*w*w-n*n,0,0,-g*w], [0,4*r,0,0],
                     [0,0,(r*n)**2,0], [-g*w,0,0,g]])


def reference(sphere,j,px,py,obs,theta,sky):
    x,t = coord(obs),np.deg2rad(theta)
    g = metric(x,t,j,sphere)
    a,b = (px-cx)*scale,(cy-py)*scale
    # Unit normal to constant-time slices, past-directed.
    inv = np.linalg.inv(g)
    v = inv[:,0]/np.sqrt(-inv[0,0])
    v[1:] += np.array([-np.sign(obs)*np.cos(a)*np.cos(b), -np.sin(b),
                        -np.sin(a)*np.cos(b)])/np.sqrt(g.diagonal()[1:])
    p = g@v

    def rhs(_, state):
        u,h,_,pu,ph = state
        vel = np.linalg.solve(metric(u,h,j,sphere), [p[0],pu,ph,p[3]])
        # Complex-step derivatives of covariant metric at fixed velocity.
        du = metric(u+1e-20j,h,j,sphere).imag/1e-20
        dh = metric(u,h+1e-20j,j,sphere).imag/1e-20
        return np.r_[vel[1:],vel@du@vel/2,vel@dh@vel/2]

    initial = [x,t,0,p[1],p[2]]
    k = rhs(0,initial)
    q = 2*np.hypot(1,x)
    expected = [p[1]/q,p[2],-p[0],p[3],q*k[0],k[1],k[2],
                k[3]/q-p[1]*4*x*k[0]/q**3,k[4]]
    end = coord(sky)

    def escape(_, state):
        return abs(state[0])-end
    escape.terminal = True
    res = solve_ivp(rhs,(0,10*sky),initial,method='DOP853',rtol=1e-11,
                    atol=1e-13,events=escape)
    if res.status != 1:
        raise RuntimeError(res.message)
    u,h,f = res.y[:3,-1]
    return expected, int(u<0)*3, direction(h,f)


def direction(t,f):
    return np.array([np.sin(t)*np.cos(f),np.sin(t)*np.sin(f),np.cos(t)])


def audit(proc):
    def ray(s,j,x,y=cy,obs=15,t=90,tol=1e-11,sky=10000):
        print(int(s),j,x,y,obs,t,tol,sky,file=proc.stdin,flush=True)
        a = np.fromstring(proc.stdout.readline(), sep=' ')
        if len(a)!=12 or not np.isfinite(a).all() or a[9] not in (0,3):
            raise RuntimeError((s,j,x,y,a))
        return a

    errors = []
    for s in (True,False):
        for j in (0,.1,.3,.5,.7,.9):
            r = 1+coord(15)**2
            # Extremise 1/b = omega +/- 1/r including the throat.
            u = max(1,np.sqrt(6*j))
            bs = [1/(2*j/u**3-1/u),1/(2*j+1)]
            for sign,b in zip((-1,1),bs):
                target = cx+np.arcsin(b/(r*(1-2*j*b/r**3)))/scale
                lo,hi = cx, cx+sign*cx
                if sign*(hi-target)<0:
                    if ray(s,j,hi)[9]!=3:
                        raise ValueError('clipped edge')
                    continue
                for _ in range(18):
                    mid = (lo+hi)/2
                    if ray(s,j,mid)[9]==3:
                        lo = mid
                    else:
                        hi = mid
                errors.append(abs((lo+hi)/2-target))
            print('edges',s,j,'max cumulative px',max(errors),flush=True)

    # Ono et al. (2018), eqs 21-22: isolate the odd-in-spin term.
    for b in (20,50,100):
        obs = 50000
        r = 1+coord(obs)**2
        bending = []
        for sign in (1,-1):
            alpha = np.arcsin(sign*b/(r*(1-sign*b/r**3)))
            a = ray(False,.5,cx+alpha/scale,obs=obs,sky=obs+1,tol=1e-13)
            if a[9]!=0:
                raise ValueError('scattering ray did not return')
            bending.append(np.pi-(sign*a[11] % (2*np.pi))+2*abs(alpha))
        if not (abs(np.mean(bending)*b-1)<.05 and
                abs((bending[1]-bending[0])*b*b/4-1)<.12):
            raise AssertionError(('weak field',b,bending))
        print('b, pro, retro, scaled mean, scaled splitting',b,*bending,
              np.mean(bending)*b,(bending[1]-bending[0])*b*b/4,flush=True)
    # Vertical cut through the elongated region of the original profile.
    for y in (0,90,180,270,359.5,449,539,629,719):
        for angle in (80,90):
            _,out,n = reference(False,.5,450,y,15,angle,10000)
            a = ray(False,.5,450,y,t=angle)
            err = np.linalg.norm(direction(*a[10:])-n)/scale
            print('column 450',angle,y,'DOP853',out,'C++',a[9],'error px',err)
            if a[9]!=out or err>.01:
                raise AssertionError('vertical section mismatch')
    stats = []
    for s in (True,False):
        for j in (-.5,0,.1,.5,.9):
            for x,y,l,t in [(570,280,15,80),(850,465,15,80),(420,310,-6,57),
                            (690,390,1.5,64),(750,250,-.7,100)]:
                ref,out,n = reference(s,j,x,y,l,t,10000)
                row = []
                for tol in (2e-5,1e-11):
                    a = ray(s,j,x,y,l,t,tol)
                    row.extend([float(a[9]!=out),np.linalg.norm(direction(*a[10:])-n)/scale])
                stats.append([max(abs(a[:4]-ref[:4])),max(abs(a[4:9]-ref[4:])),*row])
        print('cumulative max: camera rhs side preview_px side strict_px',np.max(stats,axis=0),
              flush=True)
    if max(errors)>.01 or np.any(np.max(stats,axis=0)>[1e-10,1e-10,0,3,0,.01]):
        raise AssertionError('Teo reference mismatch')


def masks(proc, directory):
    from pathlib import Path
    from PIL import Image
    r = 1+coord(15)**2
    y,x = np.indices((720,1280))
    a,b = (x-cx)*scale,(cy-y)*scale
    for path in sorted(Path(directory).glob('*_[0-9].png')):
        sphere = path.stem.startswith('sphere')
        j = int(path.stem[-1])/10
        rgb = np.asarray(Image.open(path))
        failed = rgb[:,:,1]!=rgb[:,:,0]
        transmitted = rgb[:,:,0]>0
        # N=K=1: radial barrier is min_{R>=1} (R-2*j*xi/R^2).
        if sphere or j==0:
            L = -r*np.sin(a)*np.cos(b)
            E = 2*j*L/r**3-1
            xi = L/E
            q = np.hypot(L,r*np.sin(b))/abs(E)
            u = np.maximum(1,np.cbrt(-4*j*xi))
            expected = q < u-2*j*xi/u**2
            mismatch = (expected!=transmitted) & ~failed
        else:
            mismatch = np.zeros_like(failed)
        bad = 0
        retry = 0
        for py,px in zip(*np.where(mismatch|failed)):
            print(int(sphere),j,px,py,15,90,2e-5,10000,file=proc.stdin,flush=True)
            test = int(proc.stdout.readline().split()[9])
            retry += int(test not in (0,3) or ((sphere or j==0) and (test==3)!=expected[py,px]))
            print(int(sphere),j,px,py,15,90,1e-11,10000,file=proc.stdin,flush=True)
            out = int(proc.stdout.readline().split()[9])
            bad += int(out not in (0,3) or ((sphere or j==0) and (out==3)!=expected[py,px]))
        print(path.name,'failed',failed.sum(),'misclassified',mismatch.sum() if sphere or j==0 else 'n/a',
              'updated unresolved',retry,'strict unresolved',bad,flush=True)


if __name__ == '__main__':
    with subprocess.Popen([sys.argv[1]],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as proc:
        if len(sys.argv)>2:
            masks(proc,sys.argv[2])
        else:
            audit(proc)
