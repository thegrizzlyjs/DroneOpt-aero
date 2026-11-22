"""Faux 'aerosandbox' analytique, uniquement pour tester la plomberie sans la bibliothèque réelle.
NE PAS utiliser pour des résultats : les coefficients sont des formules simplistes."""
import sys
import types

import numpy as np


def install():
    """Install a minimal fake Aerosandbox package for offline pipeline tests.

    The fake is analytical and must not be used for engineering results.
    """
    m = types.ModuleType("aerosandbox")

    class Airfoil:
        """Minimal airfoil type with coordinates."""
        def __init__(self, name=None, coordinates=None):
            """Initialize the coordinate and ignore the name."""
            self.coordinates = coordinates

    class WingXSec:
        """Minimal wing cross-section type."""
        def __init__(self, xyz_le, chord, twist, airfoil):
            """Initialize leading-edge, chord, twist, and airfoil values."""
            self.xyz_le, self.chord, self.twist = np.array(xyz_le), chord, twist

    class Wing:
        """Minimal wing type containing cross-sections."""
        def __init__(self, name, symmetric, xsecs):
            """Initialize the cross-section list."""
            self.xsecs = xsecs

    class Airplane:
        """Minimal airplane type with reference geometry."""
        def __init__(self, name, wings, xyz_ref):
            """Initialize reference area and aerodynamic reference values."""
            self.wings, self.xyz_ref = wings, np.array(xyz_ref)
            xs = wings[0].xsecs
            y = np.array([x.xyz_le[1] for x in xs]); c = np.array([x.chord for x in xs])
            self.s_ref = 2 * np.trapezoid(c, y)
            self.b_ref = 2 * y[-1]
            self.c_ref = 2 / self.s_ref * np.trapezoid(c**2, y)
            self.xle = np.array([x.xyz_le[0] for x in xs]); self.tw = np.array([x.twist for x in xs])
            self.c = c; self.y = y

    class Atmosphere:
        """Minimal atmosphere type."""
        def __init__(self, altitude):
            """Initialize the atmosphere with a requested altitude."""
            self.altitude = altitude

    class OperatingPoint:
        """Minimal operating-point type."""
        def __init__(self, atmosphere, velocity, alpha, beta):
            """Initialize alpha and beta operating angles."""
            self.alpha, self.beta = alpha, beta

    class VortexLatticeMethod:
        """Minimal VLM type with deterministic analytical coefficients."""
        def __init__(self, airplane, op_point, spanwise_resolution, chordwise_resolution):
            """Initialize the fake airplane and operating point."""
            self.a, self.op = airplane, op_point

        def run(self):
            """Calculate deterministic CL, Cm, CD, and Cn values."""
            a, al = self.a, self.op.alpha
            AR = a.b_ref**2 / a.s_ref
            CLa = 2 * np.pi * AR / (AR + 2.0)
            tw = np.average(a.tw, weights=a.c)
            CL = CLa * (np.radians(al + tw) + 0.03)
            x_np = a.xyz_ref[0] + 0.15 * a.c_ref + 0.002 * np.sum(a.xle * a.c) / a.c.sum()
            Cma = -CLa * (x_np - a.xyz_ref[0]) / a.c_ref
            Cm = Cma * np.radians(al) + 0.02
            CD = CL**2 / (np.pi * AR * 0.9)
            return dict(CL=CL, Cm=Cm, CD=CD, Cn=0.02 * np.radians(self.op.beta))

    for cls in (Airfoil, WingXSec, Wing, Airplane, Atmosphere, OperatingPoint, VortexLatticeMethod):
        setattr(m, cls.__name__, cls)
    sys.modules["aerosandbox"] = m
