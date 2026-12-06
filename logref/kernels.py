"""Numerical kernels from the frozen mine heading and moderate-length replay."""


import numpy as np
from scipy.stats import rankdata

ZONES = [('inner', 0., .5), ('outer', .5, 1.12)]


def wrap(a):
    return np.arctan2(np.sin(a),np.cos(a))


def rot(yaw):
    c,s=np.cos(yaw),np.sin(yaw)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])


def geometry(points, b, sensor, score):
    p=np.einsum('ij,jk->ik',points-b[:3],rot(b[6]))
    half=b[3:6]/2
    p=p[(abs(p)<half+.45).all(1)]
    view=(sensor-b[:3])@rot(b[6]); dist=np.linalg.norm(view)
    feat=[*b[3:6],dist,*list(view/max(dist,.1)),score,np.log1p(len(p))]
    slope=[]; count=[]
    for axis in (1,0):
        tangent=1-axis
        visible=p[p[:,axis]*np.sign(view[axis])>half[axis]*.55]
        count.append(len(visible))
        for band in np.array_split(visible[np.argsort(visible[:,2])],3):
            x,y=band[:,tangent],band[:,axis]
            span=np.ptp(x) if len(x) else 0.
            ok=len(x)>=4 and span>.15*b[3+tangent]
            angle=np.arctan2(np.sum((x-x.mean())*(y-y.mean())),np.sum((x-x.mean())**2)) if ok else 0.
            slope.append(float(angle))
            feat.extend([np.log1p(len(x)),span,angle,float(y.mean()) if len(y) else 0.])
    # Signed longitudinal intensity-free occupancy along the height of the body.
    scaled=p/half.clip(.1)
    feat.extend(np.log1p(np.histogramdd(scaled,bins=(6,2,3),range=((-1.15,1.15),)*3)[0]).ravel())
    return feat,count


def describe(p, intensity, dims):
    q = p / (dims / 2)
    mask = (abs(q[:,:2]) <= 1.12).all(axis=1) & (q[:,2]>=-.90) & (q[:,2]<=1.12)
    q, intensity = q[mask], intensity[mask]
    rank = np.full(len(q),np.nan)
    valid = np.isfinite(intensity)
    if valid.sum() and np.ptp(intensity[valid])>0:
        rank[valid] = (rankdata(intensity[valid])-.5)/valid.sum()
    result = dict(points=len(q))
    for name, sign in [('plus',1),('minus',-1)]:
        x = sign*q[:,0]
        for zone, low, high in ZONES:
            use = (x>=low)&(x < high)
            part = q[use]
            n = len(part)
            tag = f'{name}_{zone}_'
            result[tag+'count'] = n
            result[tag+'roof'] = np.quantile(part[:,2],.90) if n>=5 else np.nan
            result[tag+'width'] = np.ptp(np.quantile(part[:,1],[.10,.90])) if n>=5 else np.nan
            values = rank[use]; values = values[np.isfinite(values)]
            result[tag+'intensity'] = np.median(values) if len(values)>=5 else np.nan
        bands = [(q[:,2]>=-.6)&(q[:,2]<0),q[:,2]>=.25]
        ends = [x[(x>=.1)&band] for band in bands]
        result[name+'_setback'] = (np.quantile(ends[0],.90)-np.quantile(ends[1],.90)
                                   if min(map(len,ends))>=5 else np.nan)
    return result


def consensus(headings):
    mean=np.angle(np.exp(1j*headings).mean())
    if abs(wrap(headings-mean)).max() <= np.deg2rad(15):
        return mean
    return np.nan


def dynamics(history, t, box):
    rotation = rot(box[6])
    result = []
    for window in (3, 8, 20):
        past = list(history)[-window:]
        velocity = np.zeros(3)
        offset = np.zeros(3)
        scatter = agreement = 0.
        if len(past) >= 2:
            times = np.array([p[0] for p in past]) - t
            positions = np.stack([p[1][:3] for p in past])
            dt = times - times.mean()
            centered = positions - positions.mean(0)
            velocity = ((dt[:,None]*centered).sum(0)/max(dt@dt,.001))@rotation
            velocity *= min(1.,30/max(.01,np.linalg.norm(velocity)))
            offset = np.clip((positions.mean(0)-box[:3])@rotation-times.mean()*velocity,-2,2)
            scatter = np.linalg.norm(centered@rotation-dt[:,None]*velocity,axis=1).mean()
            agreement = np.mean([np.cos(p[1][6]-box[6]) for p in past])
        result.extend([len(past),*velocity,*offset,scatter,agreement])
        if window == 8:
            speed,forward=np.linalg.norm(velocity[:2]),velocity[0]
    return result,speed,forward


def scan_features(scan,transform,b,score):
    origin=transform[:3,3];rotation=transform[:3,:3]
    center=(b[:3]-origin)@rotation
    radius=np.linalg.norm(b[3:6])/2+1.
    local=scan[(abs(scan[:,0]-center[0])<radius)&(abs(scan[:,1]-center[1])<radius)]
    points=np.einsum('ij,kj->ik',local[:,:3],rotation)+origin
    geom,_=geometry(points,b,origin,score)
    coords=np.einsum('ij,jk->ik',points-b[:3],rot(b[6]))
    keep=(abs(coords)<b[3:6]/2+.45).all(1)
    f=describe(coords[keep],local[keep,3],b[3:6])
    ends=[]
    for end in ('plus_','minus_'):
        values=[np.log1p(f[end+c]) for c in ('inner_count','outer_count')]
        values.extend(f[end+c] for c in ('inner_roof','outer_roof','inner_width','outer_width','setback','inner_intensity','outer_intensity'))
        ends.append(np.nan_to_num(values,nan=-5.))
    common=[*b[3:6],geom[3],abs(geom[4])]
    Xshape=np.stack([np.concatenate([common]+ends),np.concatenate([common]+ends[::-1])])
    eligible=(f['points']>=24 and max(f['plus_outer_count'],f['minus_outer_count'])>=12 and f['plus_inner_count']+f['minus_inner_count']>=8)
    return geom,Xshape,eligible


def direction(past,frame,time):
    recent=[]
    for i,t,b in reversed(past):
        if frame-i!=1 or not 1e-8<=time-t<=.75:break
        recent.append(b[:2]);frame,time=i,t
        if len(recent)==5:break
    if len(recent)<3:return np.nan
    steps=np.diff(recent[::-1],axis=0);lengths=np.linalg.norm(steps,axis=1)
    shift=steps.sum(0);net=np.linalg.norm(shift);good=steps[lengths>.01]
    if net<1 or net<.8*lengths.sum() or len(good)<2:return np.nan
    if not np.isfinite(consensus(np.arctan2(good[:,1],good[:,0]))):return np.nan
    return np.arctan2(shift[1],shift[0])


def decide(mem,t,yaw,p,axis,speed,fwd,threshold,heading,shape,veto_ok):
    v=p-.5;den=1.
    for old_t,old_y,old_p in mem:
        u=old_p-.5
        if t-old_t<=3. and abs(u)>=.25:
            w=np.exp(-(t-old_t)/1.5);v+=w*u*np.sign(np.cos(old_y-yaw));den+=w
    mem.append((t,yaw,p))
    score=.5+v/den
    flip=score*(.5 if speed>=1. and fwd>.65*speed else 1.)>threshold
    opp=np.cos(heading-yaw-axis)
    if abs(opp)>=np.cos(np.pi/4):flip=opp<0
    return axis+np.pi*bool(flip and not(veto_ok and shape>=.8))


def local_points(scan, center, yaw, width, height, reach, transform):
    rotation = transform[:3,:3]
    sensor_center = (center-transform[:3,3]) @ rotation
    radius = np.linalg.norm([reach, width / 2, height / 2]) + .5
    near = scan[(abs(scan[:,0]-sensor_center[0]) < radius) &
                (abs(scan[:,1]-sensor_center[1]) < radius), :3]
    near = near[np.isfinite(near).all(axis=1)]
    local = np.einsum("ij,jk->ik", near-sensor_center, rotation.T @ rot(yaw))
    # Use the vehicle interior in height and width to suppress ground and side clutter.
    return local[(abs(local[:,0]) <= reach) & (abs(local[:,1]) < width*.45) &
                 (local[:,2] > -height*.32) & (local[:,2] < height*.47)]


def observed_span(points,length):
    # Start within each original end. A run beyond an empty slab can belong to another object.
    if len(points)<16:
        return 0.
    ends=[]
    for sign in [-1,1]:
        x=points[:,0]*sign
        limit=length/2
        for start in np.arange(limit-.5,limit+2.5,.5):
            slab=points[(x>=start)&(x<start+.5)]
            if len(slab)<4 or np.ptp(slab[:,1])<.24 or np.ptp(slab[:,2])<.14:
                break
            limit=max(limit,start+.5)
        supported=x[(x>=0)&(x<=limit)]
        if len(supported)<8:
            return 0.
        # Repeated returns, rather than an isolated extreme point, establish the two ends.
        ends.append(np.quantile(supported,.96))
    return sum(ends)
