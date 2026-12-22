"""Harness dry run with live rim clicks at known model height and nominal peg/held-feature priors.

This script is a simulation rehearsal, not a final policy. On hardware the operator supplies
actual current pixels and verifies grip, handle angle, peg entry and support between calls.
No simulator state is used. A live RGB rim fit emulates operator rim selection at the known
model height. Peg and held-handle coordinates remain nominal hypotheses: perturbation runs
expose the need for the hardware agent to measure those too, not just the original mug center.
"""
import math
import numpy as np
from library.skills.vision import fit_round_rim
from library.skills.mug import survey, measure, move, open_at_rest, close_at_rest, lift, plan_entry, settle, home, yaw_step


def run(robot):
    def phase(label, result):
        print(label, result)
        robot.observe()  # The hardware agent inspects this observation between calls.
        if 'motion' in result:
            m = result['motion']
            if m.get('blocked',False) or result['position_error'] > .008:
                raise RuntimeError('Inspection required after '+label)
            if m.get('planned') is False:
                print('WARNING: planned=False; real operator must inspect before continuation')
        return result
    start=robot.state()
    print('START',start)
    mugs=[dict(arm='left',xy=[.19,-.14],radius=.037,theta=0.,peg=[.268,-.156,.23],axis=[0,1,0]),
          dict(arm='right',xy=[.34,-.45],radius=.039,theta=-.9,peg=[.268,-.396,.23],axis=[0,-1,0])]
    for obj in mugs:
        arm=obj['arm']; xy=obj['xy']; yaw=obj['theta']+math.pi/2
        phase('survey '+arm,survey(robot,xy,.08,arm,.20,yaw))
        fit=fit_round_rim(robot,'wrist_'+arm,[*xy,.08],obj['radius'],xy_range=.035,z_range=0.,spacing=.002)
        print('LIVE RIM CANDIDATE',fit)
        if fit['contrast_score']<20 or fit['at_search_boundary']:
            raise RuntimeError('Rim measurement needs a different view or manual selection')
        uv=fit['pixel']
        if not (0 <= uv[0] < 640 and 0 <= uv[1] < 360 and uv[2] > 0):
            raise RuntimeError('Mug not visible in survey; choose another high viewpoint')
        measured=measure(robot,'wrist_'+arm,uv[:2],.08,'topdown')
        print('LIVE RIM measurement (human must verify on hardware)',measured)
        peg_uv=robot.world_to_pixel('wrist_'+arm,obj['peg'])
        print('NOMINAL peg click',measure(robot,'wrist_'+arm,peg_uv[:2],.23,'topdown'))
        obj['xy']=measured['xyz'][:2]
        print(home(robot,arm))

    for obj in mugs:
        arm=obj['arm']; xy=obj['xy']; yaw=obj['theta']+math.pi/2
        phase('pregrasp',move(robot,[*xy,.18],arm,yaw))
        print(open_at_rest(robot,arm))
        phase('descend',move(robot,[*xy,.06],arm,yaw))
        print(close_at_rest(robot,arm))
        phase('test lift',lift(robot,arm,.03))
        robot.observe()  # hardware: check actual object follows
        if arm=='right':
            phase('outside lift',move(robot,[xy[0],-.48,.18],arm,yaw))
            phase('closer to base',move(robot,[.215,-.48,.18],arm,yaw))
        carry_xy = xy if arm=='left' else [.215,-.48]
        phase('transport height',move(robot,[*carry_xy,.28],arm,yaw))
        for rotation_step in range(8):
            r=yaw_step(robot,arm,math.pi/2)
            phase('rotate '+str(rotation_step),r)
            if r.get('already_near',False) or abs(r.get('remaining_angle',0))<.03:
                break
        robot.observe()  # hardware: measure actual handle offset, never assume rotation
        # NOMINAL held features stand in for an operator measurement in this rehearsal.
        # Hardware must replace these with fresh stereo/verified wrist features after transport.
        tool=np.asarray(robot.state()[arm]['eef_pos'])
        hole=tool+np.array([obj['radius']+.020,0,-.017])
        top=tool+np.array([obj['radius']+.020,0,.006])
        targets=plan_entry(robot,arm,hole,top,[0,1,0],obj['peg'],obj['axis'],.0045,
                           beyond=.03,insertion=.035)
        phase('above entry',move(robot,[*targets['preinsert'][:2],.28],arm,math.pi/2))
        phase('preinsert',move(robot,targets['preinsert'],arm,math.pi/2))
        robot.observe()
        phase('insert',move(robot,targets['insert'],arm,math.pi/2,tol=.003))
        robot.observe()
        phase('seat',move(robot,targets['seat'],arm,math.pi/2,tol=.003))
        robot.observe()
        print(open_at_rest(robot,arm)); print(settle(robot,20))
        phase('release retreat',lift(robot,arm,.06))
        phase('outside rack',move(robot,[*xy,.28],arm,math.pi/2))
        print(home(robot,arm))
    print(settle(robot,30)); print(home(robot,'both',120)); print(settle(robot,35))
    print('FINAL',robot.state())
