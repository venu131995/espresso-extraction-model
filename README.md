# Espresso extraction: a physics-based model of flow and mass transfer in a coffee bed

## In short

| Question | Answer (all numbers from [`results/summary.json`](results/summary.json)) |
|---|---|
| What is modelled? | Water pushed through a packed bed of ground coffee (Darcy's law). Dissolved solids are carried along the bed and diffuse out of two grain sizes, fines and boulders, with the diffusion inside each grain solved in full. The bed can be split into 1 to 5 parallel flow paths, and dissolving coffee can open the pores. |
| Does the solver work? | Grain diffusion matches the exact textbook solution with a clean 2nd-order error decrease (orders 2.06, 2.01, 2.00, 2.00). Dissolved mass is conserved to 5e-13 (relative) in every run. Time and grid convergence are 2nd order. |
| Does it reproduce the published model? | Yes, up to a constant offset. With the published parameters of Cameron et al. (2020) and negligible dispersion, it sits 0.33–0.47 EY points above the authors' digitised curve, and the shape agrees within 0.08 points. |
| What did checking the paper reveal? | (1) In the authors' formulation EY is divided by 13.67 g of coffee, not the 20 g dose (ratio 0.684). (2) The tabulated fines surface area implies a 49.7 µm radius, not the stated 12 µm. (3) Fig. 4B and Fig. 5 differ by 0.41 and 0.33 points at grind settings 1.3 and 1.5. |
| Calibrated against the dose | Fitting on the four "uniform-flow" grind settings gives D_s = 5.6e-10 m²/s (paper: 6.25e-10), RMS error 0.17 EY points. This is a calibration on 4 points, not a validation: at the three finer grinds (GS 1.1, 1.3, 1.5) the uniform-flow model over-predicts EY by 3.6, 1.81 and 0.84 points. It also needs a soluble fraction EY_max = 36.7 %, above the ~30 % literature limit. With EY_max fixed at 30 %, the slope with grind is 0.95 instead of 2.38 points. |
| Flow | Kozeny–Carman, applied to the measured particle sizes, predicts 121–201× more permeability than the measured shot times imply. To match, the bed would need an effective flow porosity of 0.033–0.039 instead of the 0.17 packing porosity. |
| The headline puzzle: EY peaks at a medium grind | **Not reproduced from first principles (negative result).** I tested 21 model curves: uniform, two static paths, two paths with dissolution feedback at fixed pressure or fixed flow (including the Lee et al. 2023 closure), and five log-normal paths. Every one of them gives the highest EY at the finest grind. Matching the data needs a no-flow ("bypassed") region that grows as the grind gets finer: 7.2 %, 14.1 % and 24.9 % of the puck at grind settings 1.5, 1.3 and 1.1. |
| Design levers (espresso, fixed 6 bar pressure) | Baseline 20 g in → 40 g out at grind 1.7: EY 22.89 %, TDS 11.45 %, 30.5 s. Across the tested ranges: pressure 3 → 9 bar takes EY from 25.11 to 21.38 % (the shot gets shorter). Beverage mass 30 → 60 g takes EY from 18.68 to 28.51 %. Dose 16 → 24 g takes TDS from 9.59 to 12.76 %. Water temperature 86 → 95 °C moves EY only 22.83 → 22.92 % (solubility is held fixed). |
| Capsule-like fixed-flow bed (assumed 5.5 g, 30 mm, 1.5 mL/s) | Flow rate is the main strength lever: 3 → 0.75 mL/s gives TDS 3.41 → 4.6 %. Grind 2.3 → 1.1 gives TDS 3.76 → 4.36 % but needs 21.3 → 33.3 bar. Bed diameter 20 → 50 mm cuts the required pressure from 136.8 to 3.5 bar while EY stays 29.5–29.3 %. |
| Runtime | `python scripts/run_all.py` takes 286 s on an 8-core laptop. |

![heterogeneous flow](figures/fig3_heterogeneous_flow.png)

## Contents

1. [Method](#method)
2. [Parameters and sources](#parameters-and-sources)
3. [Verification](#verification)
4. [Results](#results)
5. [Limitations](#limitations)
6. [How to run](#how-to-run)

## Method

**Bed scale.** This is the 1-D model in depth z ∈ [0, L], one per flow path p. Dissolved solids c in the pore liquid obey

 ∂(ε c)/∂t + ∂(q c)/∂z = ∂/∂z(D_ax ∂c/∂z) + Σ_i b_i G_i,

with Danckwerts inlet and outlet conditions (fresh water in, no diffusive flux out). The Darcy flux q is uniform along each path. Axial dispersion is D_ax = D_m/τ + ½ d₃₂ q/ε, i.e. a particle Péclet number near 2 (Delgado 2006). The scheme is finite volume with second-order linear-upwind advection.

**Grain scale.** Each bed cell carries a fines grain and a boulder grain. Inside each grain, ∂c_s/∂t = D_s r⁻² ∂_r(r² ∂_r c_s), discretised with vertex-centred finite volumes. A half-volume node sits on the surface, so the surface concentration is exact and mass is conserved by construction (the same idea as Zeng et al. 2013, used by Cameron et al.). The interface flux is Cameron et al.'s law, G = k c_s (c_s − c)(c_sat − c). Here b_i = 3φ_i/a_i is the grain surface area per unit bed volume. This is the double-porosity, two-population structure of Moroney et al. (2015) and Cameron et al. (2020).

**Lumped versus resolved.** A Glueckauf linear-driving-force (LDF) version, rate 15 D_s/a², is included for comparison.

**Flow paths and feedback.**
- *Flux split.* The bed can be split into parallel paths with area weights w_p. Each path's porosity ε_p0 = ε₀ ± δ, or its permeability multiplier, can be set separately. The paths share either the pump pressure ("fixed P") or a fixed total flux ("fixed flow"). In both cases the flux in each path follows from its Kozeny–Carman resistance ∫dz/k_p.
- *Dissolution feedback.* With feedback switched on, local porosity grows as solids dissolve: ε = ε_p0 + θ (m₀ − m)/ρ_true. Two closures are tested. θ = 1 with ρ_true = 1400 kg/m³ removes only the true solid volume (Moroney et al. 2019). θ = 2.90 matches the Lee et al. (2023) assumption that every kg dissolved frees the apparent grain volume.

**Time integration.** BDF2 (backward Euler for the first step), with Newton's method on an analytic sparse Jacobian. A damped line search handles the stiff start-up. The path fluxes are converged inside each step, so coupling is fully implicit. The solute that leaves the bed is accumulated with the same BDF2 weights, so the discrete budget (grains + pore liquid + cup = initial) closes to round-off.

**Shot metrics.** These follow the coffee-industry definitions.
- EY = mass of solids in the cup / dry dose.
- TDS = mass of solids in the cup / beverage mass.
- Brew ratio = beverage mass / dose.

For beverage mass I use the authors' convention: the volume of water out × 997 kg/m³. With these definitions EY = TDS × brew ratio holds to 1e-12 (tested). The solver also stores local extraction along depth and across paths, which gives a measure of uniformity.

**Two parameter sets** (see `src/espresso_model/cases.py`):
- *Authors' set.* Cameron et al.'s published values, including their EY normalisation. It is used only to reproduce their model curve.
- *Dose-consistent set.* Same physics, but EY is divided by the real dose, the bed depth comes from their Table S4, and the soluble inventory is EY_max × dose. Here D_s and EY_max are refitted on the grind settings where the authors say flow is uniform (GS ≥ 1.7), and nowhere else. Everything downstream uses this set.

## Parameters and sources

| Symbol | Value | Source |
|---|---|---|
| Bed radius R₀ | 29.2 mm | Cameron et al. 2020, Table S1, doi:10.1016/j.matt.2019.12.019 |
| Dose / beverage | 20 g / 40 g | Cameron et al. 2020, main text and Table S1 |
| Bed depth L | 18.7 mm at 20 g, ∝ dose | Cameron et al. 2020, Table S4 |
| Grain volume fraction φ_s (ε₀ = 1 − φ_s) | 0.8272 | Cameron Table S1, from Moroney's PhD thesis (Univ. Limerick 2016; no DOI) |
| c_sat | 212.4 kg/m³ | Cameron Table S1 (Moroney thesis) |
| c_s0 (authors' set) | 118 kg/m³ | Cameron Table S1 (Moroney thesis) |
| ρ_grounds (authors' EY denominator) | 330 kg/m³ | Cameron Table S1, from Franca et al. 2005, doi:10.1016/j.foodchem.2004.03.028 |
| Fines/boulder volume fractions, boulder radius vs grind | Table S2 (interpolated linearly, as the authors did) | Cameron et al. 2020, Table S2 (EK43 laser-diffraction PSD) |
| Fines radius a₁ | 12 µm | Cameron Table S2 caption (the tabulated BET area implies 49.7 µm instead; see results) |
| Shot time / Darcy flux vs grind | 24.0–37.6 s | Cameron Table S3 (measured means, Fig. 4A) |
| D_s, k (authors' set) | 6.25e-10 m²/s, 6e-7 m⁷ kg⁻² s⁻¹ | Cameron et al. 2020, Eq. 28 (fitted by the authors) |
| D_s, EY_max (dose-consistent set) | 5.626e-10 m²/s, 36.7 % | **fitted here** to Cameron Fig. 5 EY at GS 1.7–2.3 |
| EY_max literature | about 30 %; 28–32 % at 90 °C | Cameron et al. 2020 (text); Moroney et al. 2016, doi:10.1186/s13362-016-0024-6 |
| True solid density ρ_true | 1400 kg/m³ | Moroney et al. 2019, PLoS ONE, doi:10.1371/journal.pone.0219906 |
| Water viscosity μ(T) | Vogel fit; 1.17 % below the Kestin value at 90 °C | Kestin et al. 1978, doi:10.1063/1.555581 (value quoted in Cameron Table S1) |
| D_s(T) | Stokes–Einstein, D ∝ T/μ | Einstein 1905, doi:10.1002/andp.19053220806 |
| Kozeny–Carman | k = ε³/(5S²(1−ε)²) | Carman 1937 (no DOI); used for coffee by Corrochano et al. 2015, doi:10.1016/j.jfoodeng.2014.11.006 |
| Axial dispersion | Pe_p ≈ 2 | Delgado 2006, doi:10.1007/s00231-005-0019-0 |
| Exact sphere solutions | Crank Eqs. 6.20 and 6.30 | Crank, *The Mathematics of Diffusion*, 2nd ed. 1975 (book) |
| LDF | 15 D/a² | Glueckauf 1955, doi:10.1039/TF9555101540 |
| Two-path feedback model | ε₁,₂ = ε₀ ± δ | Lee, Smith & Arshad 2023, Phys. Fluids 35:054110, doi:10.1063/5.0138998 |
| Pump pressure | 6 bar (the SI table says 5 bar) | Cameron et al. 2020 main text |
| Capsule geometry, flows | 5.5 g, 30 mm, 0.75–3 mL/s | **assumed for illustration**, not product data |

**Experimental data used.** These are the 7 EY and shot-time points vs grind setting of Cameron et al. (2020). The tables (S1–S5) were typed from their Supplemental Information. The EY means were digitised from the publisher's Fig. 4 and Fig. 5 images: a pixel-centroid script found the markers and was calibrated on the axis tick marks. The resolution is 0.014 EY points per pixel. As a check, the digitised Fig. 4A shot times match Table S3 within 0.21 s. The digitised Fig. 5 also reproduces the deficits quoted in the text (13.1, 6.2, 2.6 % vs the paper's 13.1, 6.1, 2.6 %). Pixel coordinates and the method are in [`data/`](data/). I also read Foster's public MATLAB code (github.com/jamiemfoster/Espresso) to identify how EY is normalised; none of it is reused.

## Verification

![verification](figures/fig1_verification.png)

| Check | Result |
|---|---|
| Sphere, surface held at zero, vs Crank Eq. 6.20 | error 3.2e-3 at 16 radial intervals; observed orders 2.06, 2.01, 2.00, 2.00 |
| Spheres in a limited well-stirred bath (full solver: one cell, no flow) vs Crank Eq. 6.30 | error 1.7e-3 at Nr = 16; orders 0.61, 1.93, 2.00, 1.97 (the coarsest grid is pre-asymptotic) |
| Global solute balance (grains + pore liquid + cup = initial), all runs in the project | max relative error 5.0e-13 |
| Time-step convergence (BDF2), EY of a full shot | orders 1.99, 1.91, then 1.25 once the error reaches about 2e-5 points (the initial jump at the grain surface limits it); error at the production Δt = 0.1 s is 8e-5 points |
| Grid convergence (Nz and Nr refined together) | orders 1.93, 1.91. Grain-only refinement gives 2.06, 2.01. Bed-only refinement gives 1.38, 1.49 (the first-face inlet treatment limits it). Error of the production grid (40 × 16) is 0.034 points; the scan grid (24 × 10) used for the heterogeneity study is 0.085 points. |
| Darcy, layered bed in series vs analytic | relative error 0; flux continuity 3.7e-15 |
| Two paths at fixed pump pressure (solver) | each path's Darcy pressure drop equals the pump pressure to 6.4e-12; the shot stops at the target beverage volume exactly |
| Water balance | incompressible flow: area-weighted path fluxes equal the imposed total (tested to 1e-12) |
| EY = TDS × brew ratio | holds to 1e-12 (tested) |
| Lumped (LDF) vs resolved grain diffusion | LDF under-predicts EY by 0.33 points (GS 1.1) and 1.12 points (GS 2.3), and by up to 1.37 points during the shot. For the large boulders a lumped rate is not good enough. |

All 20 unit tests pass (`pytest -q tests`).

## Results

### 1. Reproducing the published model, and what the paper's parameters imply

![reproduction](figures/fig2_reproduction_calibration.png)

- **Reproduction.** With the authors' parameters and negligible dispersion (as their text states), this independent solver lies 0.33–0.47 EY points above their published homogeneous-flow curve at every grind. After removing that constant offset, the shape agrees within 0.08 points. With the D_eff = 1e-6 m²/s found in their public code, the offset becomes −1.95 to −0.85 points: at that value dispersion is not negligible.
- **Normalisation.** The authors' EY divides the extracted mass by ρ_grounds φ_s π R₀² L = 13.67 g instead of the 20 g dose, a factor of 0.684. Only this convention reproduces their curve: deriving L from their Eq. 25 instead does not. On the real dose, their soluble inventory caps EY at 24.4 %; in their normalisation the cap is 35.8 %.
- **Dose-consistent refit.** Fitting EY_max and D_s on GS 1.7–2.3 gives D_s = 5.626e-10 m²/s (close to their 6.25e-10) and RMS error 0.17 points on those 4 calibration points. The model's drop in EY from GS 1.7 to 2.3 is 2.35 points against 2.38 measured. However, it needs EY_max = 36.7 %, above the roughly 30 % reported in the literature. If EY_max is fixed at 30 %, the best fit has RMS 0.56 points and the drop is only 0.95 points. **So, inside this model, the grind trend demands more soluble material than coffee is known to hold.** One likely missing piece is the fast-releasing layer of broken cells on grain surfaces (Moroney et al. 2015), which scales with surface area.
- **The fine-grind shortfall.** The uniform-flow model is monotonic: the finer the grind, the higher the EY. At GS 1.1, 1.3 and 1.5 it over-predicts the measured EY by 3.6, 1.81 and 0.84 points.
- **Permeability.** Darcy inversion of the measured shot times at 6 bar gives bed permeabilities of 3.775e-15 to 5.919e-15 m². Kozeny–Carman with the measured particle sizes predicts 121–201× more, or 971–1311× more with the tabulated BET areas. Measured permeability changes only 1.57× from the finest to the coarsest grind, against 2.59× in Kozeny–Carman. A packed-sphere law cannot predict espresso flow from the particle-size distribution. The bed behaves as if its flow porosity were 0.033–0.039 rather than 0.17, which is consistent with fines blocking pore throats or with compaction. The model therefore takes flow resistance from measured shot times.

### 2. Can uneven flow explain the EY peak? (negative result)

I tested 21 model curves over the 7 grind settings:
- (A) Static two-path beds, δ = 0–0.03.
- (B) Two paths with dissolution feedback at fixed pump pressure, each grind's permeability re-calibrated so that the shot lasts the measured time. Both feedback closures, δ = 0–0.02.
- (C) As B, but at fixed total flow, which is Lee et al.'s setting.
- (D) Five paths with log-normal permeability, coefficient of variation 0.1–1.0.

**None has an interior maximum.** In all 21 the highest EY is at the finest grind (GS 1.1), whereas the data peak at GS 1.7.

- **Effect of heterogeneity on level.** Heterogeneity lowers EY at every grind by a similar amount. For δ = 0.02: uniform bed 24.97 / 22.95 / 20.63 % at GS 1.1 / 1.7 / 2.3; static two paths 22.98 / 21.26 / 19.25 %; feedback with ρ_true = 1400 at fixed P 21.69 / 20.31 / 18.63 %; Lee closure at fixed P 19.67 / 18.6 / 17.36 %.
- **Feedback strength.**
  - With ρ_true = 1400, dissolution speeds the flow up 3.42× during the shot.
  - With the Lee closure the speed-up is 17.2×, which seems physically implausible.
  - In the Lee closure at GS 1.1 the flux ratio between the two paths grows from 2.21 to 6.92. Even so, the more porous path reaches only 29.5 % EY (below EY_max 36.7 %). It never runs out of solubles, which is the condition Lee et al. found necessary for the downturn.
- **Relation to Lee et al.** Their lumped model needed a grain density twice the physical value to produce the peak. With resolved bimodal grains and depth, which they list as missing physics, the downturn does not appear in this model.
- **What would explain the data.** The inverse problem asks what fraction of the puck must receive no flow (Cameron et al.'s "partially clogged" limit) for the model to hit the measured EY. The answer is 7.2 %, 14.1 % and 24.9 % at GS 1.5, 1.3 and 1.1 (9.6 % and 16.7 % at GS 1.5 and 1.3 against the Fig. 4B values). Meanwhile the region that does receive flow is extracted to 25.5, 27.1 and 29.3 %. A fine-grind espresso can therefore taste over-extracted while the cup EY reads low.
- **Cost of non-uniform packing.** At GS 1.7, a local-permeability coefficient of variation of 0.1, 0.25, 0.5 or 1.0 costs 0.11, 0.64, 2.04 or 4.94 EY points.

Conclusion: a bypass that grows as the grind gets finer (clogging by fines or channelling) is consistent with the data, but it has to be imposed. Neither Darcy/Kozeny–Carman nor dissolution feedback produces it from the measured particle sizes.

![shot](figures/shot_two_path.gif)

*Fine grind (GS 1.1), two paths with dissolution feedback (ρ_true = 1400, δ = 0.02) at 6 bar ([MP4](figures/shot_two_path.mp4)). The more porous path ends at 29.8 % local extraction and the tighter path at 18.2 %; the cup EY is 21.68 %.*

### 3. Design levers, espresso (fixed 6 bar)

![levers](figures/fig4_design_levers.png)

These are one-at-a-time sweeps around 20 g → 40 g, GS 1.7, 6 bar, 92 °C (baseline EY 22.89 %, TDS 11.45 %, 30.5 s). The flow resistance of each grind comes from its measured shot time.

| Lever (range) | EY (%) | TDS (%) | Shot time (s) |
|---|---|---|---|
| Grind 1.1 → 2.3 | 24.94 → 20.55 | 12.47 → 10.27 | 37.6 → 24.0 |
| Pressure 3 → 9 bar | 25.11 → 21.38 | 12.56 → 10.69 | 61.0 → 20.3 |
| Temperature 86 → 95 °C | 22.83 → 22.92 | 11.42 → 11.46 | 32.7 → 29.5 |
| Dose 16 → 24 g | 23.98 → 21.27 | 9.59 → 12.76 | 24.4 → 36.6 |
| Beverage 30 → 60 g | 18.68 → 28.51 | 12.45 → 9.5 | 22.9 → 45.8 |

What the sweeps show:
- Beverage mass (water per coffee) and dose are the strongest independent levers on EY and TDS.
- Pressure works only through contact time; Darcy flow without compaction is assumed.
- Temperature acts here only through viscosity and diffusivity, and is nearly neutral (22.83 → 22.92 % from 86 to 95 °C), because hotter water also shortens the shot. Solubility and the soluble limit do depend on temperature in reality, but are held fixed here.
- Even in a uniform bed, the inlet layer reaches 32.0 % extraction and the outlet layer 16.0 % (depth s.d. 4.91 points). Depth non-uniformity is intrinsic to percolation.

![control chart](figures/fig5_control_chart.png)

### 4. Capsule-like variant: small bed, fixed-flow pump

![capsule](figures/fig6_capsule_levers.png)

The bed is assumed to be 5.5 g of coffee in a 30 mm-diameter bed (19.49 mm deep at the espresso packing density), making a 40 g cup at 1.5 mL/s. At grind 1.7 this gives EY 29.45 %, TDS 4.05 %, 26.75 s, and needs 27.02 bar. With a pump that fixes the flow, the contact time no longer depends on grind, and the levers separate:
- **Strength (TDS) is set by flow rate and dose.** Flow 3 → 0.75 mL/s gives TDS 3.41 → 4.6 % and EY 24.83 → 33.46 %. Dose 4.5 → 7.5 g gives TDS 3.36 → 5.37 %.
- **Grind mainly sets the required pressure.** Grind 2.3 → 1.1 raises TDS only 3.76 → 4.36 %, while the required pressure rises from 21.3 to 33.3 bar. GS 1.7 and 2.0 almost coincide because Table S2 lists the same boulder radius at GS 1.5 and 2.0.
- **Bed shape is a pressure lever, not an extraction lever.** Going from 20 to 50 mm diameter at fixed dose leaves EY at 29.5–29.3 % and the inlet-to-outlet spread at 3.5–3.4 points, but the required pressure falls from 136.8 to 3.5 bar.
- **Uneven water distribution or packing** (permeability coefficient of variation 0.5) takes EY from 29.45 to 28.74 %.

## Limitations

- **One dataset.** The model is calibrated and compared on one dataset: 7 grind settings, one coffee, one grinder (Cameron et al. 2020). D_s and EY_max are fitted on 4 of these points, so their agreement is not independent validation. The fitted EY_max (36.7 %) lies above literature values.
- **Digitised data.** EY points are digitised from figures: about 0.014 points per pixel, and the shot-time check agrees within 0.21 s. Fig. 4B and Fig. 5 of the paper disagree at GS 1.3 and 1.5; both are reported.
- **Single lumped solute.** Coffee solids are treated as one species. There is no surface layer of broken cells, no temperature dependence of solubility, no wetting or pre-infusion stage, and no bed compaction or swelling. The flow is isothermal Darcy flow.
- **Permeability is measured, not predicted.** It is taken from measured shot times because Kozeny–Carman fails by two to three orders of magnitude. Pressure sweeps assume this permeability does not change with pressure, whereas Cameron et al. report clogging at 9 bar.
- **Simplified heterogeneity.** It is represented by parallel 1-D paths with no cross-flow between them. A 2-D/3-D Darcy model with a spatially random permeability field would be the next step.
- **Capsule case.** Geometry, dose and flows are assumptions, not product data. Grind data come from an EK43 espresso grinder.
- **Grid precision.** The heterogeneity scans use the coarser scan grid (0.085-point error); production runs use the 0.034-point grid.

## How to run

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python scripts/run_all.py      # all studies, figures, results/*.json and results/summary.json (~5 min, 8 cores)
pytest -q tests                # 20 tests
```

Layout:
- `src/espresso_model/`: solver (`bed.py`), grain diffusion and exact solutions (`grain.py`), Darcy (`flow.py`), properties, data loading, cases, study helpers, verification problems.
- `scripts/s01…s06`: the studies; `build_summary.py` collects the headline numbers.
- `data/`: typed tables and digitised figure coordinates, with provenance.

## References

- Cameron M.I., Morisco D., Hofstetter D., Uman E., Wilkinson J., Kennedy Z.C., Fontenot S.A., Lee W.T., Hendon C.H., Foster J.M. (2020). Systematically improving espresso: insights from mathematical modeling and experiment. *Matter* 2:631–648. doi:10.1016/j.matt.2019.12.019
- Moroney K.M., Lee W.T., O'Brien S.B.G., Suijver F., Marra J. (2015). Modelling of coffee extraction during brewing using multiscale methods. *Chem. Eng. Sci.* 137:216–234. doi:10.1016/j.ces.2015.06.003
- Moroney K.M., Lee W.T., O'Brien S.B.G., Suijver F., Marra J. (2016). Coffee extraction kinetics in a well mixed system. *J. Math. Ind.* 7:3. doi:10.1186/s13362-016-0024-6
- Moroney K.M., O'Connell K., Meikle-Janney P., O'Brien S.B.G., Walker G.M., Lee W.T. (2019). Analysing extraction uniformity from porous coffee beds using mathematical modelling and computational fluid dynamics approaches. *PLoS ONE* 14:e0219906. doi:10.1371/journal.pone.0219906
- Lee W.T., Smith A., Arshad A. (2023). Uneven extraction in coffee brewing. *Phys. Fluids* 35:054110. doi:10.1063/5.0138998
- Corrochano B.R., Melrose J.R., Bentley A.C., Fryer P.J., Bakalis S. (2015). A new methodology to estimate the steady-state permeability of roast and ground coffee in packed beds. *J. Food Eng.* 150:106–116. doi:10.1016/j.jfoodeng.2014.11.006
- Delgado J.M.P.Q. (2006). A critical review of dispersion in packed beds. *Heat Mass Transfer* 42:279–310. doi:10.1007/s00231-005-0019-0
- Crank J. (1975). *The Mathematics of Diffusion*, 2nd ed. Oxford University Press.
