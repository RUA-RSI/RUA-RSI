"""Rehearsal of harness phases. Real stage 2 uses manual camera checks instead of blind execution."""
import numpy as np
from library.skills.motion import hover, descend_open, close_on_piece, lift, lower, release, move
from library.skills.measure import locate_hole_peg, refine_peg_tip, measure_pixel, locate_color


def report(robot, label, result):
    summary={k:v for k,v in result.items() if k not in ['state','coarse','moves']}
    print(label,summary,flush=True)
    obs=robot.observe()
    np.save('last_topdown.npy',obs['cameras']['topdown']['rgb'])
    if 'motion' in result and (not result['motion']['planned'] or result.get('actual_error_m',0)>.012):
        raise RuntimeError(label+' requires camera inspection: incomplete move')
    if result.get('ok') is False: raise RuntimeError(label+' requires camera inspection')


def run(robot):
    arm='left'; yaw=1.57079632679; tilt=.26; clear=.10
    report(robot,'scout near',hover(robot,[.40,-.17],.23,arm,yaw,.70))
    report(robot,'scout above source',move(robot,[.49,-.281,.22],arm,yaw,.70))
    m=locate_hole_peg(robot,'wrist_left','teal',.039,.041,[.490,-.281,.039])
    report(robot,'measure S',m)
    if not m['ok']: return
    xy=m['xyz'][:2]
    # Coarse translated estimates define search ROIs only. Fresh cap pixels define actual targets.
    pegs={'S':xy}
    for name,dy,z in [('A',.056,.040),('D',.111,.029)]:
        m=refine_peg_tip(robot,'wrist_left',[xy[0],xy[1]+dy,z])
        report(robot,'measure '+name,m)
        pegs[name]=measure_pixel(robot,'wrist_left',m['uv'],z)['xyz'][:2]
    report(robot,'retreat from high view',move(robot,[.40,-.17,.23],arm,yaw,.70))
    report(robot,'restore transfer tilt',move(robot,[.40,-.17,.23],arm,yaw,tilt))
    report(robot,'lower at near vantage',hover(robot,[.40,-.17],clear,arm,yaw,tilt))
    stacks={'S':['red','purple','teal'],'A':[],'D':[]}
    widths={'red':.05,'purple':.043,'teal':.036}
    moves=[('teal','S','D'),('purple','S','A'),('teal','D','A'),('red','S','D'),('teal','A','S'),('purple','A','D'),('teal','S','D')]
    for index,(color,src,dst) in enumerate(moves):
        assert stacks[src][-1]==color
        assert not stacks[dst] or widths[stacks[dst][-1]]>widths[color]
        support=.012+(len(stacks[src])-1)*.009
        gz=support+.008
        pz=.012+len(stacks[dst])*.009+.008
        width=widths[color]+.012
        held_offset=np.zeros(2)
        phases=[
            ('approach',hover,(pegs[src],clear,arm,yaw,tilt)),
            ('descend open',descend_open,(pegs[src],gz,width,arm,yaw,tilt)),
            ('close',close_on_piece,(arm,support+.005,support+.012)),
            ('proof lift',lift,(gz+.010,arm,None,tilt)),
            ('extract',lift,(clear,arm,None,tilt)),
            ('carry',hover,(pegs[dst],clear,arm,None,tilt)),
            ('insert',lower,(pegs[dst],pz+.008,arm,None,tilt)),
            ('seat',lower,(pegs[dst],pz+.002,arm,None,tilt)),
            ('release',release,(width,arm)),
            ('retreat',lift,(clear,arm,None,tilt))]
        for label,fn,args in phases:
            if label=='close':
                for retry in range(2):
                    actual_z=robot.state()[arm]['eef_pos'][2]
                    if support+.005 <= actual_z <= support+.012: break
                    report(robot,'open-grasp height correction '+str(retry+1),move(robot,[pegs[src][0],pegs[src][1],gz],arm,yaw,tilt,tol=.001))
            if label=='proof lift':
                args=list(args);args[0]=min(clear,robot.state()[arm]['eef_pos'][2]+.010)
            if label in ['carry','insert','seat']:
                args=list(args); args[0]=list(np.asarray(pegs[dst])+held_offset)
            result=fn(robot,*args)
            if label=='close' and result.get('ok'):
                held_offset=np.asarray(robot.state()[arm]['eef_pos'][:2])-pegs[src]
            obs=robot.observe()
            np.save('phase_'+str(index+1)+'_'+label.replace(' ','_')+'.npy',obs['cameras']['topdown']['rgb'])
            report(robot,str(index+1)+' '+color+' '+label,result)
            if label in ['proof lift','extract'] and robot.state()[arm]['gripper_opening']<widths[color]*.60:
                raise RuntimeError('grip opening collapsed during lift: inspect slip before carry')
            if label=='retreat':
                top=.012+(len(stacks[dst])+1)*.009
                evidence=locate_color(robot,'topdown',color,top,[pegs[dst][0],pegs[dst][1],top])
                report(robot,'release image evidence',evidence)
                if np.linalg.norm(np.asarray(evidence['xyz'][:2])-pegs[dst])>.012:
                    raise RuntimeError('piece not visibly at destination: do not update ledger')
            if label=='close' and result.get('opening',0)<widths[color]*.60:
                raise RuntimeError('opening too small: inspect missed/edge grasp before extraction')
        stacks[src].pop();stacks[dst].append(color)
    report(robot,'final clear',hover(robot,[.35,-.12],.20,arm,None,tilt))
    robot.wait(steps=20);robot.observe()
