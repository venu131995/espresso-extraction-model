"""Physics-based espresso extraction model.

Darcy flow through a packed coffee bed coupled to advection-dispersion of dissolved
solids in the inter-granular liquid and resolved radial diffusion inside two grain
populations (fines and boulders), following the multiscale model of Cameron et al.
(2020, Matter, doi:10.1016/j.matt.2019.12.019), extended with N parallel flow paths
and a dissolution-permeability feedback (after Lee, Smith & Arshad 2023, Phys.
Fluids, doi:10.1063/5.0138998).
"""

from .bed import BedConfig, GrainClass, simulate
from . import data, properties, grain, flow, cases

__all__ = ["BedConfig", "GrainClass", "simulate", "data", "properties", "grain", "flow", "cases"]
