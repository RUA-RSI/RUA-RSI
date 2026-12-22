"""Short, inspectable manipulation phases using only the station's public API."""
import math
import numpy as np


def move(robot, xyz, arm, yaw=None, tilt=0.26, tol=0.006):
    """One bounded straight segment; return motion and state. Does not retry contact or IK failure."""
    target = np.asarray(xyz, dtype=float)
    before = robot.state()
    before_steps = int(before['steps_used'])
    if target.shape != (3,) or not np.all(np.isfinite(target)):
        raise ValueError('Need a finite world xyz target')
    if not (.05 <= target[0] <= .70 and -.95 <= target[1] <= .35 and .012 <= target[2] <= .45):
        raise ValueError('Target outside the documented tool workspace')
    start = np.asarray(before[arm]['eef_pos'])
    other = np.asarray(before['right' if arm=='left' else 'left']['eef_pos'])
    segment = target-start
    fraction = float(np.clip(np.dot(other-start,segment)/max(np.dot(segment,segment),1e-12),0,1))
    if np.linalg.norm(start+fraction*segment-other) < .10:
        raise ValueError('Straight segment violates 10 cm tool separation; move the other arm away first')
    distance = float(np.linalg.norm(target - np.asarray(before[arm]['eef_pos'])))
    result = robot.move_to(target.tolist(), yaw=yaw, arm=arm, tilt=tilt,
                           max_steps=max(15, int(math.ceil(2 * (8 + 100 * distance)))), tol=tol)
    state = robot.state()
    return {'motion': result, 'state': state, 'target': target.tolist(),
            'position_error': float(np.linalg.norm(target - np.asarray(state[arm]['eef_pos']))),
            'steps': state['steps_used'] - before_steps}


def survey(robot, center, surface_z, arm, clearance=0.20, yaw=None, tilt=0.26):
    """Move above a rough object location, ending at rest. View may miss object; inspect and reposition."""
    target = [center[0], center[1], surface_z + clearance]
    if not 0.15 <= clearance <= 0.25:
        raise ValueError('Survey clearance must be 15–25 cm above the measured surface')
    return move(robot, target, arm, yaw=yaw, tilt=tilt)


def measure(robot, camera, uv, z, other_camera=None):
    """Measure a freshly selected pixel at a supplied height, projecting into a second live view.

    Return xyz, image shape, measured pose, and cross-view pixel. Wrong height/pixel biases xyz;
    projected agreement must be checked visually. Select uv from an observation at this same pose.
    """
    obs = robot.observe()
    frame = obs['cameras'][camera]
    xyz = np.asarray(robot.pixel_to_plane(camera, float(uv[0]), float(uv[1]), float(z)))
    answer = {'xyz': xyz.tolist(), 'camera': camera, 'uv': list(uv), 'height': z,
              'image_shape': list(frame['rgb'].shape), 'calib': frame['calib'], 'state': obs['state']}
    if other_camera is not None:
        answer['cross_pixel'] = robot.world_to_pixel(other_camera, xyz.tolist())
    return answer


def triangulate(robot, camera, uv, camera2, uv2):
    """Triangulate same feature in two current RGB views; return xyz, ray mismatch and conditioning.

    Both frames/calibrations come from one observe. Mismatched features or biased overhead pose
    give misleading depth. Prefer two exact wrist views; reject parallel rays and large residuals.
    """
    obs = robot.observe()
    origins, rays = [], []
    for name, pixel in [(camera, uv), (camera2, uv2)]:
        frame = obs['cameras'][name]
        c = frame['calib']
        ray = np.asarray(c['rot']) @ np.array([(pixel[0]-c['cx'])/c['fx'],
                                              -(pixel[1]-c['cy'])/c['fy'], -1.])
        rays.append(ray / np.linalg.norm(ray)); origins.append(np.asarray(c['pos']))
    A = np.column_stack((rays[0], -rays[1]))
    t = np.linalg.lstsq(A, origins[1]-origins[0], rcond=None)[0]
    a, b = origins[0]+t[0]*rays[0], origins[1]+t[1]*rays[1]
    return {'xyz': ((a+b)/2).tolist(), 'ray_mismatch_m': float(np.linalg.norm(a-b)),
            'ray_sine': float(np.linalg.norm(np.cross(*rays))), 'in_front': bool(min(t)>0)}


def open_at_rest(robot, arm, width=None):
    """Open fingers at current pose. Return state; opening a held mug can drop it, so check support first."""
    robot.open_gripper(steps=12, arm=arm, width=width)
    return {'state': robot.state()}


def close_at_rest(robot, arm):
    """Close without moving; return opening, which is only a grasp hint, not proof of a held mug."""
    robot.close_gripper(steps=12, arm=arm)
    s = robot.state()
    return {'opening': s[arm]['gripper_opening'], 'state': s}


def lift(robot, arm, distance=0.03):
    """One vertical lift, ending at rest for slip check. Can fail if mug or gripper catches an obstacle."""
    p = np.asarray(robot.state()[arm]['eef_pos'], dtype=float)
    p[2] += distance
    return move(robot, p, arm)


def hanging_target(robot, peg_tip, peg_axis, handle_offset, handle_inner_top_from_tool,
                   beyond=0.025, insertion=0.035, clearance=0.012):
    """Calculate preinsert, insert and seat tool points; does not move.

    peg_axis points OUTWARD from post to tip. Handle offset is handle-hole xy relative to tool,
    after any carried yaw change. Vertical handle opening and peg diameter must be measured.
    Assumes a horizontal peg and upright mug; reject other geometry before use.
    """
    tip = np.asarray(peg_tip, dtype=float)
    axis = np.asarray(peg_axis, dtype=float)
    if abs(axis[2]) > 0.15 or np.linalg.norm(axis[:2]) < 0.5:
        raise ValueError('Need an approximately horizontal peg with outward unit axis')
    axis[2] = 0.; axis /= np.linalg.norm(axis)
    offset = np.asarray([handle_offset[0], handle_offset[1], 0.])
    seat_z = tip[2] - handle_inner_top_from_tool
    pre = tip + beyond*axis - offset
    pre[2] = seat_z + clearance
    inserted = pre - (beyond + insertion)*axis
    seated = inserted.copy(); seated[2] = seat_z
    return {'preinsert': pre.tolist(), 'insert': inserted.tolist(), 'seat': seated.tolist()}


def settle(robot, steps=20):
    """Hold at rest for a bounded interval; return state. Camera inspection must establish stable support."""
    if not 0 <= steps <= 60:
        raise ValueError('Use at most 60 steps per settling check')
    robot.wait(steps=steps)
    return {'state': robot.state()}


def home(robot, arm='both', max_steps=120):
    """Return unladen arms from a previously cleared waypoint to start; check joints against saved start."""
    result = robot.go_home(arm=arm, max_steps=max_steps)
    return {'result': result, 'state': robot.state()}


def capture_rays(robot, camera, pixels):
    """Capture rays for manually identified features in one fresh live image.

    Returns origins/directions and camera pose for a later exact-wrist stereo measurement.
    Pixel identities/order must be maintained between views; moving objects invalidate stereo.
    """
    obs = robot.observe()
    frame = obs['cameras'][camera]
    c = frame['calib']
    rays=[]
    for u,v in pixels:
        d=np.asarray(c['rot']) @ np.array([(u-c['cx'])/c['fx'],-(v-c['cy'])/c['fy'],-1.])
        rays.append((d/np.linalg.norm(d)).tolist())
    return {'camera':camera,'pixels':[list(p) for p in pixels], 'origin':list(c['pos']),
            'rays':rays,'calib':c,'state':obs['state'],'image_shape':list(frame['rgb'].shape)}


def triangulate_captures(robot, first, second):
    """Triangulate stationary features in two captured exact-pose wrist views.

    Returns per-feature xyz/residual/conditioning. Require feature identity and no object motion
    between snapshots; reject ray_sine<0.15, negative depths, or mismatch>0.005 m.
    """
    now=robot.observe()
    if len(first['rays']) != len(second['rays']):
        raise ValueError('Need matching feature lists')
    o1,o2=np.asarray(first['origin']),np.asarray(second['origin'])
    points=[]
    for r1,r2 in zip(first['rays'],second['rays']):
        r1,r2=np.asarray(r1),np.asarray(r2)
        A=np.column_stack((r1,-r2));t=np.linalg.lstsq(A,o2-o1,rcond=None)[0]
        a,b=o1+t[0]*r1,o2+t[1]*r2
        points.append({'xyz':((a+b)/2).tolist(),'ray_mismatch_m':float(np.linalg.norm(a-b)),
                       'ray_sine':float(np.linalg.norm(np.cross(r1,r2))),'in_front':bool(min(t)>0)})
    return {'features':points,'state':now['state']}


def plan_entry(robot, arm, hole_center, inner_top, handle_normal, peg_tip, peg_axis,
               peg_radius, beyond=0.03, insertion=0.03):
    """Plan translation from a CURRENT measured held handle pose through a horizontal peg.

    No movement. Return preinsert, insert, seat, support descent and alignment checks.
    Hole center and inner top are world 3D features measured while grasped, with normal to
    the loop plane. Axis points outward post→tip. Stop and remeasure after any orientation
    change, slip or rack motion. Unsupported sloped pegs and misaligned handle planes raise.
    """
    state=robot.state();tool=np.asarray(state[arm]['eef_pos'])
    hole=np.asarray(hole_center,dtype=float);top=np.asarray(inner_top,dtype=float)
    tip=np.asarray(peg_tip,dtype=float);axis=np.asarray(peg_axis,dtype=float)
    normal=np.asarray(handle_normal,dtype=float)
    axis=axis/np.linalg.norm(axis);normal=normal/np.linalg.norm(normal)
    alignment=abs(float(normal@axis))
    if abs(axis[2]) > .15 or alignment < .94:
        raise ValueError('Reorient or explicitly plan sloped geometry before entry')
    descent=float(top[2]-hole[2]-peg_radius)
    if not .004 < descent < .05 or beyond < .015 or not .015 <= insertion <= .08:
        raise ValueError('Implausible hole height or inadequate tip/seat margin')
    pre=tool+(tip+beyond*axis-hole)
    ins=pre-(beyond+insertion)*axis
    seat=ins-np.array([0,0,descent])
    return {'preinsert':pre.tolist(),'insert':ins.tolist(),'seat':seat.tolist(),
            'support_descent':descent,'axis_alignment':alignment,
            'measured_handle_offset':(hole-tool).tolist(),'measurement_tool':tool.tolist()}


def held_motion_check(robot, before_features, after_features, expected_delta, tolerance=0.008):
    """Compare observed mug feature translations with a commanded lift or translation.

    Return residuals and pass flag; inputs must be live measured world points for matching
    mug features. Cannot prove a grip from gripper opening alone; rotations require new features.
    """
    obs=robot.observe()
    a,b=np.asarray(before_features),np.asarray(after_features)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3:
        raise ValueError('Need corresponding Nx3 feature points')
    errors=np.linalg.norm((b-a)-np.asarray(expected_delta),axis=1)
    return {'residuals':errors.tolist(),'consistent':bool(np.all(errors<tolerance)),
            'state':obs['state']}


def yaw_step(robot, arm, target_yaw, max_delta=0.15, tilt=0.26):
    """At most one small wrist rotation, ending at rest for grip/handle inspection.

    Uses the gripper's pi symmetry for the shortest step. This does not guarantee mug handle
    orientation: observe the handle after every step. Return commanded increment and motion.
    """
    s=robot.state();current=float(s[arm]['yaw'])
    delta=(float(target_yaw)-current+math.pi/2)%math.pi-math.pi/2
    if not 0 < max_delta <= .25:
        raise ValueError('Use a small rotation and inspect before the next')
    step=float(np.clip(delta,-max_delta,max_delta))
    if abs(delta) < .03:
        return {'state':s,'commanded_delta':0.,'already_near':True}
    answer=move(robot,s[arm]['eef_pos'],arm,yaw=current+step,tilt=tilt)
    answer['commanded_delta']=step
    answer['remaining_angle']=delta-step
    return answer


def loop_geometry(robot, top, bottom, side1, side2):
    """Derive a planar handle aperture from four live triangulated inner-edge points.

    Returns hole_center, inner_top, handle_normal, chord lengths and nonplanarity. Top/bottom
    must be opposite aperture edges, and side1/side2 the other pair. Wrong correspondences,
    occlusion or nonplanarity >5 mm require remeasurement; this does not authorize insertion.
    """
    points=np.asarray([top,bottom,side1,side2],dtype=float)
    vertical=points[0]-points[1];across=points[2]-points[3]
    normal=np.cross(vertical,across)
    if np.linalg.norm(normal)<1e-5:
        raise ValueError('Aperture chords are degenerate or nearly parallel')
    normal/=np.linalg.norm(normal)
    center=points.mean(axis=0)
    nonplanarity=float(np.max(np.abs((points-center)@normal)))
    return {'hole_center':center.tolist(),'inner_top':points[np.argmax(points[:,2])].tolist(),
            'handle_normal':normal.tolist(),'chord_lengths':[float(np.linalg.norm(vertical)),float(np.linalg.norm(across))],
            'nonplanarity_m':nonplanarity,'requires_remeasurement':bool(nonplanarity>.005),
            'state':robot.state()}
