"""Contract monitor using WorldView geometry; never imported by control skills."""
import numpy as np
stable=0
failed=False
reason=''
last_positions=None
last_absolute=None
last_step=None

def rotation(q):
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def check(world):
    global stable,failed,reason,last_positions,last_absolute,last_step
    if last_step is not None and world.steps < last_step:
        stable=0;failed=False;reason='';last_positions=None;last_absolute=None
    last_step=world.steps
    names=['red','purple','teal']
    bp=np.asarray(world.body_pos('board')); br=rotation(world.body_quat('board'))
    absolute=np.array([world.body_pos(n) for n in names])
    pos=np.array([br.T@(p-bp) for p in absolute])
    for large in range(3):
        for small in range(large+1,3):
            d=pos[large]-pos[small]
            if np.linalg.norm(d[:2])<.020 and .006<d[2]<.015:
                failed=True;reason='larger piece above smaller'
    still=False
    if last_positions is not None:
        delta=pos-last_positions
        world_delta=absolute-last_absolute
        moving=(np.linalg.norm(world_delta,axis=1)>.0002)&(absolute[:,2]>.065)
        if np.sum(moving)>1:
            failed=True;reason='multiple pieces transported'
        still=bool(np.max(np.linalg.norm(delta,axis=1))<.0003)
    last_positions=pos.copy()
    last_absolute=absolute.copy()
    seated=all(np.linalg.norm(p[:2]-[0.,.105])<.005 and abs(p[2]-(.0105+j*.009))<.004 for j,p in enumerate(pos))
    level=all((br.T@rotation(world.body_quat(n)))[2,2]>.97 for n in names)
    clear=all(np.linalg.norm(np.asarray(world.tcp(a))-p)>.07 for a in ['left','right'] for p in absolute)
    stable=stable+1 if seated and level and still and clear and not failed else 0
    return stable>=20
