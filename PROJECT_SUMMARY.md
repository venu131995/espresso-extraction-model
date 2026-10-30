# Project summary

**Suggested GitHub repo:** `espresso-extraction-model`

**One-line description:** A physics-based espresso extraction model: Darcy flow through the coffee bed, coupled to
diffusion out of fines and boulders, with parallel flow paths and pore opening as coffee dissolves. It is verified against
exact solutions and checked against published espresso data.

## CV bullets (≤ 25 words each, numbers from results/summary.json)

- Built an espresso extraction simulator (flow plus diffusion in two grain sizes). It matches exact solutions, conserves mass to 5e-13 and reproduces a published model within 0.5 points.
- Fitted to published espresso data within 0.17 extraction points, and showed that the standard permeability formula overestimates measured flow 121–201 times.
- Showed that uneven flow does not explain the drop in extraction at fine grinds (0 of 21 cases). The data need 7–25 % of the coffee bed to receive no water.

## Cover-letter sentences

To prepare for physics-based modelling of capsule and machine systems, I built an espresso extraction model that couples
Darcy flow through the coffee bed with diffusion inside fine and coarse grains. I verified it against exact solutions
and a published model, then used it to separate what grind, flow rate, dose and bed shape each control in a fixed-flow,
capsule-like bed. The most useful result was negative: none of the 21 uneven-flow cases I tested explained why very
fine grinds extract less. Matching the data required a growing region of the puck that receives no water, so in this
system I would treat the way water is distributed through the puck as a design variable to measure, not one to assume.
