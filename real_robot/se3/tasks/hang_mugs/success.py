"""Geometry + contact success check for this approximate world only.

Never supplies object truth to the robot policy. All transforms are used solely for evaluation.
"""
import numpy as np

stable_steps = 0
initial_joints = None
last_time = None
last_details = {}

def check(world):
    global stable_steps, initial_joints, last_time, last_details
    model, data = world.phys.model, world.phys.data
    if last_time is None or data.time < last_time:
        stable_steps = 0
        initial_joints = None
    last_time = data.time
    # Public robot state is used for start/final pose; body truth only for independent grading.
    state = world.phys.state()
    if initial_joints is None:
        initial_joints = {'left':np.array([-.00629,.00896,.01507,-.07916,-.00935,-.02575]),
                          'right':np.array([.00134,.00744,.00706,-.07687,.00591,-.02308])}
    arms_ok = all(np.max(np.abs(np.asarray(state[a]['joints']) - initial_joints[a])) < .08
                  and state[a]['gripper_opening'] > .085
                  and np.linalg.norm(np.asarray(state[a]['eef_pos'])-np.asarray(
                      [.2542,.00004,.15871] if a=='left' else [.25451,-.61077,.15566])) < .015
                  for a in ('left','right'))
    rack = data.body('scene_rack')
    rackR = np.asarray(rack.xmat).reshape(3,3)
    good = arms_ok and rackR[2,2] > .97
    used = set()
    last_details = {'arms_ok':bool(arms_ok), 'mugs':{}}
    for name, radius in [('left_mug',.037),('right_mug',.039)]:
        b = data.body('scene_'+name)
        R = np.asarray(b.xmat).reshape(3,3)
        c = np.asarray(b.xpos)
        contacts = []
        forbidden_support = False
        other_contacts = []
        for i in range(data.ncon):
            contact = data.contact[i]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            n1, n2 = (model.geom(g1).name or '').removeprefix('scene_'), (model.geom(g2).name or '').removeprefix('scene_')
            if n2.startswith(name): n1,n2=n2,n1
            if not n1.startswith(name): continue
            if n1.startswith(name+'_handle') and n2.startswith('peg_'):
                contacts.append(n2)
            elif not n2.startswith(name):
                forbidden_support = True
                other_contacts.append([n1,n2])
        matched = None
        # Peg centerline must actually pierce the handle aperture; contact alone can be a false hang.
        for peg, axis, h, length in [('left',[0,1,0],.218,.12),('right',[0,-1,0],.218,.12),
                                      ('front',[-1,0,0],.188,.12),('back',[1,0,0],.188,.12),
                                      ('low_left',[0,1,0],.108,.09),('low_right',[0,-1,0],.108,.09)]:
            if 'peg_'+peg not in contacts: continue
            origin = np.asarray(rack.xpos) + rackR @ np.array([0,0,h])
            direction = rackR @ np.asarray(axis)
            o = R.T @ (origin-c); d = R.T @ direction
            if abs(d[1]) < .2: continue
            t = -o[1]/d[1]
            p = o+t*d
            # Centerline must cross the inner aperture; a released mug may rotate on the peg.
            ex = (p[0]-(radius+.020))/.013
            ez = (p[2]-.002)/.023
            if .01 < t < length-.008 and ex*ex+ez*ez < 1.05:
                matched=peg; break
        vel = np.asarray(data.cvel[model.body('scene_'+name).id])
        good = good and matched is not None and matched not in used and not forbidden_support
        last_details['mugs'][name]={'peg':matched,'contacts':contacts,'forbidden_support':forbidden_support,'other_contacts':other_contacts,'height':float(c[2]),'speed':float(np.linalg.norm(vel))}
        used.add(matched)
    stable_steps = stable_steps+1 if good else 0
    return bool(stable_steps >= 30)
