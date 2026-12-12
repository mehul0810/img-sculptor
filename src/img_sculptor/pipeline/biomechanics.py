"""Low-order balance and contact-load estimates for the native walk.

The periodic linear inverted pendulum represents the body with one point mass
at a fixed height. The contact schedule and its centres of pressure are inputs,
not measurements of a person. This model is not an articulated force solver.
"""
from __future__ import annotations

import numpy as np


GRAVITY = 9.81
STANCE = .56
HEEL_DOWN = .12
HEEL_RISE = .37


def support_fraction(count):
    """Share of vertical load on the left foot during a periodic stride."""
    if type(count) is not int or count < 8 or count % 2:
        raise ValueError("The periodic stride needs an even count of at least eight.")
    phase = np.arange(count) / count

    def smooth(value):
        t = np.clip(value, 0, 1)
        return t*t*(3-2*t)

    # Transfer only while both shoes touch the belt. Each foot is in
    # swing for the entire interval (STANCE, 1) of its own cycle.
    overlap = STANCE-.5
    return smooth(phase/overlap) - smooth((phase-.5)/overlap)


def forefoot_share(phase):
    """Move pressure from heel to toe during the flat part of stance."""
    t = np.clip((phase-HEEL_DOWN)/(HEEL_RISE-HEEL_DOWN), 0, 1)
    return t*t*(3-2*t)


def periodic_derivative(values, dt, order=1):
    """Central differences with the closing sample connected to the first."""
    values = np.asarray(values, float)
    if values.ndim != 1 or len(values) < 3 or not np.isfinite(values).all() or not 0 < dt <= .1:
        raise ValueError("A finite periodic signal and valid time step are required.")
    if order == 1:
        return (np.roll(values, -1)-np.roll(values, 1))/(2*dt)
    if order == 2:
        return (np.roll(values, -1)-2*values+np.roll(values, 1))/(dt*dt)
    raise ValueError("Only first and second derivatives are supported.")


def balance(foot_centres, centre_height, count, dt):
    """Solve the periodic lateral inverted-pendulum equilibrium.

    The horizontal centre of pressure blends between two fixed lateral shoe
    centres over double support. A Fourier solution of the discrete equation
    x''=g/h*(x-cop) gives
    a bounded periodic orbit, whose acceleration generates a horizontal force.
    This is a prescribed orbit, without recovery from disturbances or a
    multi-segment centre of mass.
    """
    feet = np.asarray(foot_centres, float)
    if (feet.shape != (2,) or not np.isfinite(feet).all() or feet[0] <= feet[1]
            or not np.isfinite(centre_height) or not .1 < centre_height < 3
            or not np.isfinite(dt) or not 0 < dt <= .1):
        raise ValueError("Invalid support centres, mass height or time step.")
    left = support_fraction(count)
    cop = left*feet[0]+(1-left)*feet[1]
    # Eigenvalues of the same central difference used for the exported keys.
    frequency2 = (2*np.sin(np.pi*np.fft.rfftfreq(count)) / dt)**2
    omega2 = GRAVITY/centre_height
    position = np.fft.irfft(np.fft.rfft(cop)*omega2/(omega2+frequency2), n=count)
    acceleration = omega2*(position-cop)
    return position, acceleration, cop, left


def respond_to_lateral_force(sole_points, centre_height, mass, force, dt,
                             *, count=72, feedback=True):
    """Integrate a perturbed lateral inverted pendulum over a walking cycle.

    Each force sample acts for one timestep. The controller shifts the centre
    of pressure within the *currently contacting* sole footprints. The nominal
    stride timing stays fixed. During swing, the next landing tracks a
    bounded estimate of the lateral capture point. This is an offline, fixed-height
    point-mass approximation, not a full-body simulation.

    Positions and velocities are deviations from the periodic reference.
    An excessive force may exceed the support area and grow without recovery.
    """
    sole = np.asarray(sole_points, dtype=float)
    load = np.asarray(force, dtype=float)
    if (sole.ndim != 2 or sole.shape[1] != 3 or len(sole) < 4
            or not np.isfinite(sole).all() or load.ndim != 1 or not len(load)
            or not np.isfinite(load).all() or not np.isfinite(mass) or mass <= 0
            or type(feedback) is not bool):
        raise ValueError("Invalid sole geometry, disturbance or mass.")
    feet = [sole[sole[:, 0]*sign > 0, 0] for sign in (1, -1)]
    if any(len(foot) < 2 or np.ptp(foot) <= 1e-6 for foot in feet):
        raise ValueError("Each contacting foot needs a nonzero-width sole.")
    bounds = np.array([[foot.min(), foot.max()] for foot in feet])
    centres = [np.median(foot) for foot in feet]
    reference, _, nominal_cop, left = balance(centres, centre_height, count, dt)
    phase = np.arange(count) / count
    # Both feet touch during the transitions. At all other times the active
    # interval is the lateral projection of the support foot alone.
    active = np.column_stack((phase <= STANCE,
                              (phase + .5) % 1 <= STANCE))
    if not active.any(axis=1).all():
        raise ValueError("The stride must have support at every sample.")
    lower = np.array([bounds[row, 0].min() for row in active])
    upper = np.array([bounds[row, 1].max() for row in active])
    if np.any((nominal_cop < lower-1e-10) | (nominal_cop > upper+1e-10)):
        raise ValueError("Nominal pressure is outside the supporting feet.")
    omega2 = GRAVITY/centre_height
    offset = np.zeros(len(load)+1)
    velocity = np.zeros(len(load)+1)
    pressure = np.zeros(len(load))
    intervals = np.zeros((len(load), 2))
    saturated = np.zeros(len(load), dtype=bool)
    # Foot offsets are relative to the belt paths. Only the airborne foot
    # may move laterally. Ease into a new placement, then lock through
    # heel strike, flat support and toe off. Limit medial travel so the
    # two projected shoe intervals cannot cross.
    margin = max(0., (bounds[0, 0]-bounds[1, 1])*.45)
    travel = min(.038, margin)
    feet_x = np.zeros((len(load), 2))
    initial_capture = np.zeros(2)
    swing = np.maximum(phase-STANCE, 0)/(1-STANCE)
    blend = swing**3*(10-15*swing+6*swing**2)
    for i, f in enumerate(load):
        phase_index = i % count
        if feedback and i:
            feet_x[i] = feet_x[i-1]
            for side in range(2):
                k = (phase_index+side*(count//2)) % count
                if swing[k] > 0:
                    # Retarget while airborne, easing in and out with the
                    # slope of a quintic. A late push has less time to act.
                    capture = offset[i] + velocity[i]/np.sqrt(omega2)
                    # Retain part of the toe-off plan as pressure feedback
                    # damps the initial disturbance.
                    if swing[k-1] == 0:
                        initial_capture[side] = capture
                    target = np.clip(.4*initial_capture[side]+.6*capture, -travel, travel)
                    gain = min(1., 3*(blend[k]-blend[k-1]))
                    feet_x[i, side] += gain*(target-feet_x[i, side])
        # Given the specified fraction of load on each foot, the combined
        # pressure must be a weighted average of two feasible sole pressures.
        share = left[phase_index]
        lo, hi = (share*(bounds[0]+feet_x[i, 0])
                  + (1-share)*(bounds[1]+feet_x[i, 1]))
        requested = nominal_cop[phase_index]
        if feedback:
            # Pressure displacement creates the restoring acceleration.
            requested += 2.4*offset[i] + .9*velocity[i]
        pressure[i] = np.clip(requested, lo, hi)
        intervals[i] = lo, hi
        saturated[i] = abs(pressure[i]-requested) > 1e-12
        acceleration = (omega2*(offset[i] - (pressure[i]-nominal_cop[phase_index]))
                        + f/mass)
        velocity[i+1] = velocity[i] + dt*acceleration
        offset[i+1] = offset[i] + dt*velocity[i+1]
    if not np.isfinite(offset).all() or not np.isfinite(velocity).all():
        raise ValueError("Disturbance caused nonfinite simulated motion.")
    return {"reference_m": np.resize(reference, len(load)),
            "nominal_pressure_m": np.resize(nominal_cop, len(load)),
            "foot_offset_m": feet_x, "pressure_m": pressure, "support_interval_m": intervals,
            "left_support_fraction": np.resize(left, len(load)),
            "offset_m": offset, "velocity_m_s": velocity,
            "force_n": load.copy(), "saturated": saturated,
            "mass_kg": float(mass), "centre_height_m": float(centre_height),
            "dt_s": float(dt)}


def muscle_activation(required_force, reference_force, dt, *, tau=.05):
    """Periodic first-order muscle excitation response, normalized to [0, 1]."""
    force = np.asarray(required_force, float)
    if (force.ndim != 1 or len(force) < 3 or not np.isfinite(force).all()
            or not np.isfinite(reference_force) or reference_force <= 0
            or not np.isfinite(dt) or not 0 < dt <= .1 or not np.isfinite(tau) or tau <= 0):
        raise ValueError("Invalid muscle force, reference force or time constant.")
    excitation = np.clip(force/reference_force, 0, 1)
    alpha = 1-np.exp(-dt/tau)
    # Closed form of the periodic recurrence avoids an arbitrary warm-up.
    residual = 1-alpha
    state = alpha*np.dot(excitation, residual**np.arange(len(force)-1, -1, -1))/(1-residual**len(force))
    result = np.empty_like(excitation)
    for i, value in enumerate(excitation):
        state += alpha*(value-state)
        result[i] = state
    return result


def segment_centers(bones, transforms):
    """Return posed segment centres and mass fractions for the whole stride.

    Winter table 4.1 supplies the fractions and long-bone centre ratios.
    Endpoints on the rig and the trunk, head and shoe centres are proxies.
    """
    p = {b["name"]: np.asarray(b["position"]) for b in bones}
    ids = {b["name"]: i for i, b in enumerate(bones)}
    segments = {}

    def add(joint, fraction, point):
        mat = transforms[:, ids[joint]]
        segments[joint] = (fraction, mat[:, :3, :3] @ point + mat[:, :3, 3])

    add("head", .081, p["head"])
    add("pelvis", .142, p["pelvis"])
    add("spine_lumbar", .139, .65*p["spine_lumbar"]+.35*p["spine_thoracic"])
    add("spine_thoracic", .216, .62*p["spine_thoracic"]+.38*p["neck"])
    for side in ("_L", "_R"):
        for a, b, mass, t in (("shoulder", "elbow", .028, .436),
                              ("elbow", "wrist", .022, .682),
                              ("hip", "knee", .1, .433),
                              ("knee", "ankle", .0465, .433)):
            add(a+side, mass, p[a+side]*(1-t)+p[b+side]*t)
        ankle = p["ankle"+side]
        add("ankle"+side, .0145, ankle + ankle[1]*np.array([0., -.55, .8]))
    return segments


def reaction_loads(segments, mass, left, dt):
    """Estimate net joint reactions by summing distal point-mass forces.

    Split total ground reaction between the two feet on the prescribed
    support schedule. Ignore segment spin inertia and internal co-contraction.
    """
    required = {}
    for name, (share, points) in segments.items():
        accel = (np.roll(points, -1, 0)-2*points+np.roll(points, 1, 0))/dt**2
        required[name] = mass*share*(accel+[0., GRAVITY, 0.])
    ground = sum(required.values())
    loads = {}
    for side, share in (("_L", left), ("_R", 1-left)):
        force = -ground*share[:, None]
        for name in ("ankle", "knee", "hip"):
            force = force + required[name+side]
            loads[name+side] = force
        loads["elbow"+side] = required["elbow"+side]
        loads["shoulder"+side] = required["shoulder"+side]+required["elbow"+side]
    return ground, loads
