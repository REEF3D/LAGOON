# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""REEF3D::CORAL models made in LAGOON (no Qt).

CORAL, REEF3D's structural solver, reads a case's ``coral.txt``: sections,
members, bodies, wave loads and how it couples to the fluid (Z 40 1 in ctrl.txt).
Written by hand that file is long and easy to get wrong (a turbine on a monopile
is some 300 lines). The builder describes a structure by what an engineer knows
about it and writes the file from that:

- :mod:`.monopile`: a wind turbine on a monopile (pile and soil, tower, the
  rotor-nacelle assembly, wave loads, damping) as :class:`~.monopile.Monopile`;
  its ``text()`` is the coral.txt, which keeps the description in its header so
  LAGOON can read it back.
- :mod:`.estimate`: masses and the first bending frequencies at once, from a
  beam model of the same structure (no CORAL needed).
- :mod:`.importers`: a monopile from the OpenFAST files of a turbine (ElastoDyn,
  SubDyn) or from its windIO description (the IEA reference turbines).
- :mod:`.floating`, :mod:`.jacket`, :mod:`.wec`, :mod:`.boats`: a floating turbine
  (hull from a hydrodynamic database, mooring lines), a turbine on a jacket, a wave
  energy converter with its power take-off, boats moored in their berths.
- :mod:`.run`: CORAL itself on the model (static equilibrium and the modes), the
  check before a coupled run.

:func:`load` reads any of them back from a coral.txt the builder wrote; ``KINDS``
lists them by kind, ``TITLES`` says what each is.
"""

from lagoonviz.core.coral import boats, floating, jacket, monopile, wec  # noqa: F401 - register
from lagoonviz.core.coral.base import KINDS, TITLES, from_dict, load

__all__ = ["KINDS", "TITLES", "from_dict", "load"]
