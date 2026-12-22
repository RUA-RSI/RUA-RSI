import numpy as np


def measure_pixel(robot, camera, uv, z):
    """Observe fresh frame then intersect supplied pixel with known height. UV must be selected in this unchanged camera pose. Returns xyz/calibration, no depth claim."""
    obs = robot.observe()
    xyz = robot.pixel_to_plane(camera, float(uv[0]), float(uv[1]), float(z))
    return {'xyz': list(xyz), 'uv': list(uv), 'z_assumed': z,
            'calib': obs['cameras'][camera]['calib'], 'state': obs['state']}


def locate_color(robot, camera, color, z, expected_xyz=None, radius_px=90):
    """Fresh RGB color centroid and ray-plane intersection. For practice/coarse real guidance only: asymmetric visibility biases centroid; inspect image and use hole center for peg work."""
    obs = robot.observe()
    rgb = np.asarray(obs['cameras'][camera]['rgb'], dtype=float)/255.0
    r,g,b = rgb[:,:,0],rgb[:,:,1],rgb[:,:,2]
    if color == 'teal': mask=(g>r*1.35)&(b>r*1.35)&(g>.16)&(b>.16)
    elif color == 'red': mask=(r>g*1.5)&(r>b*1.35)&(r>.20)
    elif color == 'purple': mask=(b>r*1.15)&(b>g*1.25)&(b>.15)
    else: return {'ok':False,'reason':'unknown color'}
    if expected_xyz is not None:
        u,v,d = robot.world_to_pixel(camera, expected_xyz)
        yy,xx=np.indices(mask.shape); mask &= ((xx-u)**2+(yy-v)**2 < radius_px**2)
    v,u = np.nonzero(mask)
    if len(u)<8: return {'ok':False,'reason':'color missing or occluded','pixels':int(len(u))}
    uv=[float(np.mean(u)),float(np.mean(v))]
    xyz=robot.pixel_to_plane(camera,uv[0],uv[1],z)
    return {'ok':True,'xyz':list(xyz),'uv':uv,'pixels':int(len(u)),
            'bbox':[int(u.min()),int(v.min()),int(u.max()),int(v.max())], 'calib':obs['cameras'][camera]['calib']}


def locate_hole_peg(robot, camera, color, piece_top_z, peg_top_z, expected_xyz=None):
    """Find a tan peg cap enclosed by a colored piece in fresh RGB. Returns its measured xyz at peg_top_z and component evidence; fails if occluded. Manual verification is mandatory."""
    coarse=locate_color(robot,camera,color,piece_top_z,expected_xyz)
    if not coarse['ok']: return coarse
    obs=robot.observe()
    rgb=np.asarray(obs['cameras'][camera]['rgb'],dtype=float)/255.
    r,g,b=rgb[:,:,0],rgb[:,:,1],rgb[:,:,2]
    mask=(r>1.2*g)&(g>1.2*b)&(r>.12)
    x0,y0,x1,y1=coarse['bbox']
    window=np.zeros(mask.shape,dtype=bool); window[y0:y1+1,x0:x1+1]=True; mask &= window
    seen=np.zeros(mask.shape,dtype=bool); comps=[]
    for y,x in zip(*np.nonzero(mask)):
        if seen[y,x]:continue
        todo=[(int(y),int(x))];seen[y,x]=True;points=[]
        while todo:
            yy,xx=todo.pop();points.append((yy,xx))
            for dy,dx in [(0,1),(0,-1),(1,0),(-1,0)]:
                ny,nx=yy+dy,xx+dx
                if 0<=ny<mask.shape[0] and 0<=nx<mask.shape[1] and mask[ny,nx] and not seen[ny,nx]:
                    seen[ny,nx]=True;todo.append((ny,nx))
        if len(points)>=3:
            arr=np.asarray(points); uv=arr.mean(axis=0)[::-1]
            touches=bool(np.any(arr[:,0]==y0)|np.any(arr[:,0]==y1)|np.any(arr[:,1]==x0)|np.any(arr[:,1]==x1))
            if not touches: comps.append((float(np.linalg.norm(uv-coarse['uv'])),uv,len(points),arr))
    if not comps: return {'ok':False,'reason':'no enclosed tan peg component','coarse':coarse}
    comps.sort(key=lambda c:c[0]);dist,uv,count,arr=comps[0]
    brightness = r[arr[:,0],arr[:,1]]
    cap = arr[brightness >= .85 * np.max(brightness)]
    raw_uv = list(uv)
    if len(cap)>=3:
        uv = cap.mean(axis=0)[::-1]
    xyz=robot.pixel_to_plane(camera,float(uv[0]),float(uv[1]),peg_top_z)
    return {'ok':True,'xyz':list(xyz),'uv':list(uv),'raw_component_uv':raw_uv,
            'pixels':count,'distance_to_color_centroid_px':dist,'coarse':coarse,
            'warning':'bright cap assumption: inspect UV; wood grain, shade or glare can bias it'}


def refine_peg_tip(robot, camera, expected_xyz, radius_px=8):
    """Suggest a tan peg-tip pixel in a fresh small ROI, then intersect its known height. Only refines an already close estimate; board/glare can fool it. Returns UV and evidence for human review."""
    obs=robot.observe()
    u,v,d=robot.world_to_pixel(camera,expected_xyz)
    rgb=np.asarray(obs['cameras'][camera]['rgb'],dtype=float)/255.
    yy,xx=np.indices(rgb.shape[:2]);r,g,b=rgb[:,:,0],rgb[:,:,1],rgb[:,:,2]
    mask=((xx-u)**2+(yy-v)**2<=radius_px**2)&(r>1.2*g)&(g>1.2*b)&(r>.12)
    if np.sum(mask)<4:
        return {'ok':False,'reason':'peg-tip ROI lacks tan pixels','expected_uv':[u,v]}
    mask &= r>=.97*np.max(r[mask])
    v1,u1=np.nonzero(mask)
    uv=[float(np.mean(u1)),float(np.mean(v1))]
    xyz=robot.pixel_to_plane(camera,uv[0],uv[1],expected_xyz[2])
    return {'ok':True,'xyz':list(xyz),'uv':uv,'expected_uv':[u,v],
            'pixels':int(len(u1)),'warning':'verify cap pixel visually; not an independent peg identity detector'}


def triangulate_from_view(robot, camera, uv, previous_calib, previous_uv):
    """Triangulate a manually matched feature between a saved live-view calibration and a fresh observation. Returns midpoint, ray separation and parallax; wrong correspondence or near-parallel rays can fail."""
    obs=robot.observe(); current=obs['cameras'][camera]['calib']
    rays=[]
    for c,pixel in [(previous_calib,previous_uv),(current,uv)]:
        direction=np.asarray(c['rot'])@np.array([(pixel[0]-c['cx'])/c['fx'],-(pixel[1]-c['cy'])/c['fy'],-1.])
        direction/=np.linalg.norm(direction)
        rays.append((np.asarray(c['pos']),direction))
    (p,d),(q,e)=rays
    t=np.linalg.lstsq(np.column_stack([d,-e]),q-p,rcond=None)[0]
    a=p+t[0]*d; b=q+t[1]*e
    gap=float(np.linalg.norm(a-b)); parallax=float(np.arccos(np.clip(np.dot(d,e),-1,1)))
    return {'ok':bool(gap<.005 and parallax>.06 and min(t)>0),
            'xyz':list((a+b)/2),'ray_gap_m':gap,'parallax_rad':parallax,
            'calib':current,'warning':'requires same physical feature in both live views'}
