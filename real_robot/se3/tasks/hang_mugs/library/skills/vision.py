"""RGB measurement aids. These propose features; a human must check their overlays/cross-view agreement."""
import numpy as np


def fit_round_rim(robot, camera, center_guess, radius, xy_range=.025, z_range=.012, spacing=.003):
    """Fit an approximately horizontal pale rim around a darker interior in a CURRENT RGB view.

    Return suggested rim center, projection, contrast and competing-fit spread. Uses no depth
    or object truth. Known radius and a close prior are required. Shadows, occlusion, tilt,
    wrong radius, or a same-colour interior can give false fits; never autonomously authorize
    grasp/release from this score. Verify the fitted circle in another view.
    """
    obs=robot.observe();frame=obs['cameras'][camera];c=frame['calib']
    rgb=np.asarray(frame['rgb'],dtype=float);gray=rgb.mean(axis=2)
    guess=np.asarray(center_guess,dtype=float)
    if not .02 <= radius <= .08 or not .001 <= spacing <= .01:
        raise ValueError('Need measured mug radius and millimetre-scale search spacing')
    offsets=np.array(np.meshgrid(np.arange(-xy_range,xy_range+spacing/2,spacing),
                                 np.arange(-xy_range,xy_range+spacing/2,spacing),
                                 np.arange(-z_range,z_range+spacing/2,spacing),indexing='ij')).reshape(3,-1).T
    candidates=guess+offsets
    angles=np.linspace(0,2*np.pi,72,endpoint=False)
    directions=np.column_stack([np.cos(angles),np.sin(angles),np.zeros(72)])
    R=np.asarray(c['rot']);origin=np.asarray(c['pos'])
    scores=[];counts=[]
    # Small batches bound memory on the station.
    for start in range(0,len(candidates),256):
        batch=candidates[start:start+256]
        samples=[];valids=[]
        for rad in [radius-.005,radius]:
            xyz=batch[:,None,:]+rad*directions[None,:,:]
            cam=(xyz-origin)@R
            depth=-cam[:,:,2]
            u=c['cx']+c['fx']*cam[:,:,0]/np.maximum(depth,1e-6)
            v=c['cy']-c['fy']*cam[:,:,1]/np.maximum(depth,1e-6)
            valid=(depth>.03)&(u>=1)&(u<gray.shape[1]-2)&(v>=1)&(v<gray.shape[0]-2)
            ui=np.clip(np.rint(u).astype(int),0,gray.shape[1]-1)
            vi=np.clip(np.rint(v).astype(int),0,gray.shape[0]-1)
            samples.append(gray[vi,ui]);valids.append(valid)
        valid=valids[0]&valids[1];count=valid.sum(axis=1)
        contrast=np.clip(samples[1]-samples[0],-60,120)
        score=(contrast*valid).sum(axis=1)/np.maximum(count,1)
        score+=15*((contrast>20)&valid).sum(axis=1)/np.maximum(count,1)
        score[count<30]=-1e6
        scores.extend(score.tolist());counts.extend(count.tolist())
    scores=np.asarray(scores);order=np.argsort(scores)[::-1]
    best=candidates[order[0]]
    alternatives=candidates[order[:10]]
    return {'rim_center':best.tolist(), 'pixel':robot.world_to_pixel(camera,best.tolist()),
            'contrast_score':float(scores[order[0]]),'visible_samples':int(counts[order[0]]),
            'top10_spread_m':np.ptp(alternatives,axis=0).tolist(),
            'at_search_boundary':bool(np.any(np.abs(best[:2]-guess[:2])>xy_range-spacing)),
            'requires_visual_confirmation':True,'state':obs['state']}
