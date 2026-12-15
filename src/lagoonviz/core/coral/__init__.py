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
- :mod:`.parts`: any coral.txt, also one written by hand, part by part (bodies,
  joints, members, databases, mooring lines, rotors, ...) through the catalog of
  CORAL's keywords (:mod:`.keywords`, :mod:`.statements`); a template's model
  becomes one with "Edit as parts".
- :mod:`.run`: CORAL itself on the model (static equilibrium and the modes), the
  check before a coupled run.

:func:`load` reads any of them back from a coral.txt the builder wrote, :func:`read`
any coral.txt (a template's model, else its parts); ``KINDS`` lists them by kind,
``TITLES`` says what each is.
"""

from lagoonviz.core.coral import boats, floating, jacket, monopile, parts, wec  # noqa: F401
from lagoonviz.core.coral.base import KINDS, TITLES, from_dict, load


def read(text: str):
    """The model of any coral.txt: the template's when the builder wrote it, else
    its parts (:class:`~.parts.Parts`)."""
    model = load(text)
    return model if model is not None else parts.Parts.from_text(text)


__all__ = ["KINDS", "TITLES", "from_dict", "load", "read"]
