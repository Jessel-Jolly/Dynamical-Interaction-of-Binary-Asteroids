import traceback

import numpy as np

G_CGS = 6.674e-8

def collision_velocities(m):
    """Returns the velocities of the body and head at collision (cm/s)
    
    Args:
        m (multistar): Multistar object to find velocities.

    Returns:
        vbody: Velocity of the body at collision (cm/s)
        vhead: Velocity of the head at collision (cm/s)
    """
    vbody = m.v[0,-1,:]
    vhead = m.v[1,-1,:]
    return vbody, vhead

def impact_velocities(m):
    """Returns the relative velocities of the body and head at collision (cm/s)

    Args:
        m (multistar): Multistar object to find velocities.

    Returns:
        ur: Impact velocity (cm/s)
        ut: Tangential velocity (cm/s)
        uroll: Rolling velocity (cm/s)
        wr: Impact torsion (rad/s)
        w1: Body angular velocity (rad/s)
        w2: Head angular velocity (rad/s)
    """
    coll = m.collision
    coll.verbose = False
    ur, ut, uroll, wr = coll.impact()
    w1 = coll.w1
    w2 = coll.w2
    return ur, ut, uroll, wr, w1, w2

def impact_energy(m):
    """Returns the kinetic energy of the impact, split into normal and tangential parts (erg).

    Args:
        m (multistar): Multistar object to find the impact energy of.

    Returns:
        ke_normal: Energy in the normal (head-on) direction (erg).
        ke_tangential: Energy in the tangential (shear) direction (erg).
        ke_relative: Relative kinetic energy (erg).
    """
    coll = m.collision
    coll.verbose = False
    ur, ut, uroll, wr = coll.impact()
    m1 = coll.e1.m
    m2 = coll.e2.m
    mu = m1 * m2 / (m1 + m2)
    ke_normal = 0.5 * mu * np.dot(ur, ur)
    ke_tangential = 0.5 * mu * np.dot(ut, ut)
    ke_relative = 0.5 * mu * np.dot(ur + ut, ur + ut)
    return ke_normal, ke_tangential, ke_relative

def escape_speed(m):
    """Returns the mutual escape speed at the moment of collision and the ratio of impact speed to it.

    Args:
        m (multistar): Multistar object to find the escape speed of the asteroids.

    Returns:
        v_esc: Mutual escape speed at the separation of the collision (cm/s)
        v_ratio: |relative velocity| / v_esc. Above 1 means the bodies are unbound.
    """
    coll = m.collision
    coll.verbose = False
    m_total = coll.e1.m + coll.e2.m
    d = np.linalg.norm(coll.r)
    v_esc = np.sqrt(2 * G_CGS * m_total / d)
    v_ratio = np.linalg.norm(coll.v) / v_esc
    return v_esc, v_ratio

def if_collide(m):
    """Returns wether the asteroids ended up colliding or not.

    Args:
        m (multistar): Multistar object to find the escape speed of the asteroids.

    Returns:
        int: 1 if the asteroids collided, 0 otherwise.
    """
    return m.status

def parameteroutput(m):
    """Outputs relevant parameters for collision.

    Args:
        m (multistar): Multistar object to find the escape speed of the asteroids.
    """
    try:
        status = if_collide(m)
        vbody, vhead = collision_velocities(m)
        ur, ut, uroll, wr, w1, w2 = impact_velocities(m)
        ke_normal, ke_tangential, ke_relative = impact_energy(m)
        vesc, v_ratio = escape_speed(m)
        return {
            "status": status,
            "vbody": vbody,
            "vhead": vhead,
            "ur": ur,
            "ut": ut,
            "uroll": uroll,
            "wr": wr,
            "w1": w1,
            "w2": w2,
            "ke_normal": ke_normal,
            "ke_tangential": ke_tangential,
            "ke_relative": ke_relative,
            "vesc": vesc,
            "v_ratio": v_ratio
        }
    except Exception as e:
        tb = traceback.extract_tb(e.__traceback__)
        failed_func = tb[1].name if len(tb) > 1 else tb[-1].name
        local_frames = [frame for frame in tb if frame.filename == __file__]
        call_frame = local_frames[0] if local_frames else tb[-1]
        deepest_local = local_frames[-1] if local_frames else tb[-1]
        return {"error": repr(e), "type": type(e).__name__, "message": str(e), "called_at_line": call_frame.lineno,"code_line": call_frame.line,"failed_in_func": deepest_local.name,"failed_at_line": deepest_local.lineno,"library_crash": f"{tb[-1].filename}:{tb[-1].lineno}"}

if __name__ == "__main__":
    from parallel import load_multi_objects
    M, updates= load_multi_objects("121_runs", load_updates=True)
    m = M[1500]
    status = if_collide(m)
    vbody, vhead = collision_velocities(m)
    ur, ut, uroll, wr, w1, w2 = impact_velocities(m)
    ke_normal, ke_tangential, ke_relative = impact_energy(m)
    vesc, v_ratio = escape_speed(m)

    print(status)
    print(vbody)
    print(vhead)
    print(ur)
    print(ut)
    print(uroll)
    print(wr)
    print(w1)
    print(w2)
    print(ke_normal)
    print(ke_tangential)
    print(ke_relative)
    print(vesc)
    print(v_ratio)