# double-THGEM — developer & physics manual

A code-and-physics walkthrough of `dthgem_sim` and its GUI: what each Garfield++ class is doing, why the
pipeline is shaped the way it is, and which numerical details will bite you if you change something.
It assumes you have read the [README](../README.md) for what the detector *is*; this document is
about how it is computed.

**Contents**

1. [The device](#1-the-device)
2. [Coordinates, the cell, and why periodicity is the hard part](#2-coordinates-the-cell-and-why-periodicity-is-the-hard-part)
3. [Garfield++ classes used, and why](#3-garfield-classes-used-and-why)
4. [Code map](#4-code-map)
5. [The field: neBEM → ComponentGrid](#5-the-field-nebem--componentgrid)
6. [Validation: the three things every run checks](#6-validation-the-three-things-every-run-checks)
7. [The event loop](#7-the-event-loop)
8. [Signals and the front end](#8-signals-and-the-front-end)
9. [ROOT output schema](#9-root-output-schema)
10. [The GUI](#10-the-gui)
11. [Numerical subtleties](#11-numerical-subtleties)
12. [Extending it](#12-extending-it)

---

## 1. The device

Two THGEM plates in series under a plane of cathode wires, with an optional anode pad below:

```
   z                ○   ○   ○   ○   ○      wire cathode     V_wire
   ↑                      drift gap
   │        ▓▓▓▓░░▓▓▓▓▓▓░░▓▓▓▓            THGEM 1   V_1top / V_1bot
   │                     transfer gap
   │        ▓▓▓▓░░▓▓▓▓▓▓░░▓▓▓▓            THGEM 2   V_2top / V_2bot
   │                    induction gap
   │        ═══════════════════            anode pad  0 V   (optional)
```

The physics question a cascade exists to answer is: *can two moderate stages beat one aggressive
one?* A single THGEM at very high ΔV discharges; two at moderate ΔV multiply in series, and the
transfer gap between them is where the charge is either delivered or lost. So the quantities that
matter are not just the total gain but its factorisation — `G₁ · ε_transfer · G₂` — which is why the
simulation reports all three per event (§7).

The wire cathode is not decoration. A solid drift cathode gives a uniform drift field; a wire plane
does not, and the difference dominates the drift-gap transit time and the collection efficiency
(§6, §11).

## 2. Coordinates, the cell, and why periodicity is the hard part

**Coordinates.** z is the drift axis; electrons drift **−z**. The plates lie in x–y. The wires run
along **y**, spaced along **x**. (The sibling `tgc` project uses the opposite convention — wires
along z, drift along y — which is one reason none of its geometry code is reusable here.)

**The cell.** A boundary-element solve of a real detector is impossible; you solve one periodic cell
and tile it. The cell must contain a whole number of *everything*:

```
cellX = holes_per_wire × hole_pitch      one wire, N holes per plate
cellY = hole_pitch                       one hole row
```

This is the single strongest constraint in the project, and it is why both plates share one hole
pitch: a cell cannot hold two incommensurate lattices. The plates differ in every other dimension,
and in a free x/y offset.

**Translation, not mirror periodicity.** The single-plate sibling tiles its transport grid with
`EnableMirrorPeriodicityX/Y`, which is valid only because its cell has a mirror plane through the
hole. Here a staggered second plate, or a wire sitting between hole columns, destroys that symmetry —
mirroring would fabricate a geometry neBEM never solved. So this project uses `SetPeriodicityX/Y`
on neBEM and
`EnablePeriodicityX/Y` on the grid, and the grid must span **exactly one full period**.

**The lattice and the wire.** The wire sits at `x = 0`; hole *m* of a plate sits at

```
x_m = (m − (N−1)/2)·p + latShift + offset_x
```

The canonical term already places a hole at `x = 0` for odd N and at `±p/2` for even N — so whether
the wire ends up over a hole or between two depends on the parity of N. `latShift` therefore has to
follow that parity, or the `wire_between_holes` flag means its opposite for even N. That is exactly
the bug the parity term in `DthgemDetector::ComputeGeom` exists to prevent.

## 3. Garfield++ classes used, and why

| Class | Role | Why this one |
|---|---|---|
| `MediumMagboltz` | gas, transport tables | Magboltz is the only credible source for Ar:CO₂ transport and Townsend coefficients |
| `GeometrySimple` + `SolidWire` / `SolidHole` / `SolidBox` | the cell's solids | `SolidWire` is meshed by neBEM as a **line-charge primitive**, not panels — this is what makes a 50 µm conductor affordable next to millimetre plates |
| `ComponentNeBem3d` | the field solve | A hole array has no closed-form field, and no external FEM tool (gmsh/Elmer/ANSYS) is needed: neBEM is native and handles periodicity |
| `ComponentGrid` | the transport field | Direct neBEM lookups are ~10³× too slow to drive an avalanche; sample once, interpolate forever |
| `Sensor` | field + electrodes + time binning | Holds one transport component and one weighting component per electrode |
| `AvalancheMicroscopic` | electron transport | Microscopic tracking is required: the avalanche happens over a few hundred µm at ~24 kV/cm, where macroscopic drift parameters are meaningless |
| `AvalancheMC` | ion transport | **Not** `DriftLineRKF`: the RKF integrator has no step-count or time bound, so one ion near a field stagnation point loops forever with unbounded path storage. `AvalancheMC` steps by a fixed distance and honours a time window |
| `Garfield::Random` / `RandomEngineRoot` | reproducibility | Garfield's avalanche does **not** draw from ROOT's `gRandom`; both engines must be seeded |

There is no `TrackHeed`. Primaries are `N = E / W` and **one representative electron** is transported,
with results scaled by N. The mean per-electrode charge is exactly linear in the number of primaries,
so tracking all ~227 of them would cost that factor in runtime for nothing. (Fluctuations are *not*
scaled correctly by this trick — the event-to-event spread you see is that of a single electron.)

## 4. Code map

`src/dthgem_sim.cc` is one translation unit, in pipeline order:

| Region | What it does |
|---|---|
| `PlateConfig` / `GeometryConfig` / `FieldConfig` / `ReadoutConfig` / … | the JSON schema as structs, every field with a default |
| `FormatNumber`, `Mean`, `Rms`, `Sem`, JSON readers | utilities |
| `ParseCli` | `--config`, `--out`, `--run-name`, `--distance`, `--field-only` (`simulation.n_events: 0` is the config-side equivalent; `main` ORs the two into one `fieldOnly`) |
| `ReadPlate`, `LoadConfig` | parse + validate; resolve `thgem2` defaults from `thgem1` and the readout list |
| `SetupGas`, `ExportGasProps` | Magboltz table (cached by derived filename) + the `_props.csv` sidecar the GUI plots |
| `PlateGeom`, `DthgemGeom`, `DthgemDetector` | the geometry: z stack, derived potentials, solids, neBEM setup, the analytic `InGas` test |
| `ReferenceHoleAxis`, `PlateHoleAxis`, `DumpFieldMap` | the x–z and y–z map slices and on-axis profiles |
| `WireSurfaceFieldVcm`, `ValidateField`, `EstimateTransitTimeNs` | the pre-flight checks (§6) |
| `DumpWeightingMap` | per-electrode weighting maps for the GUI |
| `SampleFieldToFile`, `ScrubNonFinite`, `CountFileLines`, `GeometryKey`, `Derive*CacheName` | the neBEM → grid pipeline and its disk cache |
| `SetupSensor` | electrodes, time binning, drift-area bounds |
| `ApplyOnePoleLowPass`, `ApplyBoxcarAverage`, `AmplifierOutputMv` | the front end |
| `ElectrodeChannel`, `RunDistancePoint` | the event loop |
| `WriteSummaryGraphs`, `WriteSummaryCsv`, `ConfigToJson` | outputs |
| `main` | wiring, caching decisions, the height/x scan |

## 5. The field: neBEM → ComponentGrid

```
DthgemDetector ctor        solids + SetPeriodicityX/Y + SetPrimAfter(1) + UseLUInversion()
        │
        ├── cache hit ──────────────────────────────► ComponentGrid::LoadElectricField
        │
        └── miss → Initialise()   (the BEM solve; O(n³) in element count)
                     │
                     ├── ValidateField(neBEM)          the solve itself
                     ├── SampleFieldToFile             nx·ny·nz nodes → "xyz" text + flag
                     └── SaveWeightingField per electrode → ScrubNonFinite → Load
```

Three details are load-bearing:

- **`SetPrimAfter(1)` / `SetWtFldPrimAfter(1)`.** By default neBEM evaluates *every* boundary element
  for *every* field call, including all periodic copies. These restrict full-element evaluation to
  the central cell and the first ring, using cheap primitive-averaged properties beyond. Without
  them the sampling pass is intractable. The near field — inside the holes, where the avalanche
  lives — is unaffected.
- **The in-solid flag.** `ComponentGrid` carries no material information, so charges would drift
  straight through copper. The sampler writes a flag per node. The test is **analytic** (wrap to the
  nearest lattice point and compare against the hole radius) rather than a
  `GeometrySimple::GetMedium` lookup, because the field is periodic while the solids exist only at
  their literal positions: a staggered plate puts material across the cell edge where no solid sits,
  and the lookup would confidently report gas inside copper. It is also far cheaper over the millions
  of nodes a sampling pass visits.
- **Cache keys.** The transport field is keyed on geometry **and** fields; a weighting field on
  geometry **only**, because a Shockley–Ramo field does not depend on the applied voltages. A whole
  ΔV scan therefore reuses one weighting solve. Since a cache hit means neBEM is never initialised,
  each weighting field needs its own cache — a run that finds the transport field but not a weighting
  field will solve once to build it.

## 6. Validation: the three things every run checks

Three failures produce a run that looks *plausible* and is wrong. All three are checked before any
charge moves.

**1. Reversed field.** The bottom electrode is the 0 V reference and the wire is the most negative,
so the potential falls with z and `E_z = −dV/dz` is positive everywhere in the gas. The dominant
failure of a periodic neBEM solve is the truncated periodic sum flipping that sign mid-gap: the tiled
wire and anode patches only approximate infinite structures, and too few `periodic_copies` leaves a
pocket that traps every drifting charge. `ValidateField` walks each gap and flags it `<-- REVERSED`.

Nothing here *fails* a run: `ValidateField` returns a warning count, `main` turns a non-zero count
into exit 2 ("completed, output written, something flagged"), and the GUI loads the results anyway.
The check also distinguishes the two causes, because they need opposite responses: a gap whose own
applied field is ~0 is reversed *by construction* (the neighbouring hole fields are all that acts
there) and wants that field raised, while a reversal in a gap that does have a field applied points
at `periodic_copies`. Blaming the latter for the former sends you off raising the solve cost for no
reason.

It runs twice — on the raw neBEM solution and on the interpolated grid the avalanche actually sees —
because a solve that was fine can still be degraded by too coarse a mesh.

Each plate's hole zone is sampled on **that plate's own** axis. With a staggered second plate, the
first plate's axis runs through its dielectric; sampling the "hole field" there measures the field
*inside a foil*, which is weak and can point either way, and reports a spurious reversal.

**2. Field beyond the gas table.** The peak |E| in each hole and at the wire surface (a Sauli
capacitance estimate) are compared against `gas.e_field_max_vcm`. Beyond the table, transport is
extrapolated.

All three run before transport, which is the point of a **field-only** run — `--field-only`, or
`simulation.n_events: 0` in the config. Both stop after the maps are dumped, so you can iterate on a
geometry against these three checks without paying for a single avalanche.

**3. Too short a time window.** `EstimateTransitTimeNs` integrates `dz / v_drift(|E|)` down the
stack. If `simulation.time_window_ns` is shorter, every primary released high in the drift gap ends
as `StatusOutsideTimeWindow` before reaching THGEM 1 and the run reports **no avalanche at all** —
which reads like a broken field rather than a too-short window.

A wire cathode makes this easy to underestimate twice over. `e_drift_kvcm` is the gap *average*,
while most of the potential drop happens close to the wires, leaving the bulk of the gap weaker; and
the field is strongly non-uniform *across* the cell — at the corners, far from both a wire and a
hole, it can be several times weaker than on the hole axis. So the drift gap is scanned at several
lateral positions and the slowest is taken. It is still a lower bound: it ignores diffusion and the
sideways trip into a hole.

## 7. The event loop

`RunDistancePoint` (one source height, optionally one fixed x):

```
for each event:
    sensor.ClearSignal()
    (x₀, y₀)  fixed, or uniform over the cell
    z₀ = THGEM1 top copper + height
    aval.AvalancheElectron(x₀, y₀, z₀, t=0, E=0.1 eV)      ≈ thermal
    → endpoints: fate, cascade counters, drift lines, avalanche cloud
    → optional AvalancheMC ion back-drift
    → per electrode: bin the induced current, integrate, amplify
```

**Cascade counters.** Every secondary's *birth* z says which stage multiplied it; a track that starts
above THGEM 2 and ends at or below its top copper is charge *transferred* into the second stage.
From those three counts:

```
G₁          = 1 + n_born(THGEM 1)
ε_transfer  = n_entered(THGEM 2) / G₁
G₂          = (n_entered + n_born(THGEM 2)) / n_entered
```

This is what turns "the gain is disappointing" into either "stage 1 is weak" or "the transfer gap
loses the charge", which are fixed by different knobs (ΔV₁ vs `e_transfer_kvcm` and the stagger).

**The fate tally** classifies each primary's endpoint by Garfield status *and* by stack zone
(`drift`, `thgem1-hole`, `thgem1-plate`, `transfer`, `thgem2-hole`, `thgem2-plate`, `induction`), so
a run showing no avalanche can be read as collection loss on a plate, attachment in a hole (CO₂), or
something anomalous like an exhausted time window.

**Why runs terminate.** Two bounds, both necessary:

- The `Sensor` drift area is inset **one transport-grid cell** in z. An electron reaching the bottom
  electrode steps outside and ends as `StatusLeftDriftArea`. The inset matters: with `zmin` exactly
  at the anode, the trilinear field in the final cell is too weak to push the electron across, so it
  hovers a cell above and diffuses sideways for the whole window — the "anode-slide" artifact.
  The same inset at the top is what keeps charge off the wires, which are thinner than a grid cell
  (§11).
- `AvalancheMicroscopic::SetTimeWindow` bounds transport *in time*. `Sensor::SetTimeWindow` only bins
  the induced signal — it does **not** stop transport.

## 8. Signals and the front end

Each electrode's induced current comes from its **weighting potential**, not its weighting field:
`aval.UseWeightingPotential(true)` makes Garfield accumulate `Q = q·ΔW` per step. The potential is
smooth on a sampled grid where the field is not, so both the waveforms and their integrals stay
accurate at realistic grid resolutions.

The front end is a CIVIDEC C2-TCT broadband transimpedance model, applied as a post-filter on the
binned current (no per-step cost): a one-pole low-pass at the upper −3 dB edge, a `gain·R_in` I→V
scale, and an optional boxcar for the acquisition aperture. There is no differentiation and no
AC-coupling high-pass — the amplifier follows the input current within its band.

Sign convention: the bottom-most read-out electrode *collects* the avalanche, so its raw integral is
negated to give a conventionally positive charge. Every other electrode sees a bipolar induced signal
whose net charge is ~0 and is kept as-is.

## 9. ROOT output schema

`dthgem_sim.root`:

```
field/     h_field_mag, h_potential, h_field_ez, h_field_ex        x–z slice
           h_field_mag_yz, h_potential_yz                          y–z slice (along a wire)
           g_axis_field, g_axis_ez, g_axis_potential               THGEM 1 hole axis
           g_axis_field_p2, g_axis_ez_p2, g_axis_potential_p2      THGEM 2 hole axis
           h_wpot_<id>, h_wfield_mag_<id>, g_axis_wpot_<id>        per readout electrode
summary/   g_<id>_charge, g_avalanche_size, g_gain_thgem1,
           g_gain_thgem2, g_transfer_efficiency
dist_<h>mm[_x<x>mm]/
           h_<id>_charge, h_avalanche_size, h_n_primary_electrons,
           h_gain_thgem1, h_gain_thgem2, h_transfer_efficiency
           p_<id>_signal, p_<id>_electron, p_<id>_ion, p_<id>_amp, p_<id>_amp_int
           t_signals
```

`t_signals`, one entry per event:

| Branch | Meaning |
|---|---|
| `<id>`, `<id>_e`, `<id>_i` | induced current [fC/ns], total / electron / ion |
| `<id>_amp`, `<id>_amp_int` | amplifier output [mV] and its running integral [mV·ns] |
| `<id>_charge_fC` | integrated charge |
| `gain_thgem1`, `gain_thgem2`, `transfer_eff` | cascade diagnostics |
| `n_born_thgem1`, `n_born_thgem2`, `n_entered_thgem2` | their raw counts |
| `primary_*`, `cloud_*`, `aval_*` + `aval_npts`, `ion_*` + `ion_npts` | 3D display |

`signalTree.SetBasketSize("*", 24 MB)` is deliberate: the avalanche drift-line branches reach
hundreds of kB per event, and with the default 32 kB basket they spill into several baskets, which
**uproot** (used by the GUI) mis-parses.

`run_config.json` echoes the resolved configuration plus a `derived` block: all six potentials, every
z plane, `cellX`/`cellY`, both hole lattices, and the resolved electrode list. The GUI reads geometry
from there — never from its own config panel, which may have been edited since the run.

## 10. The GUI

PyQt5, one file (`gui/app.py`). matplotlib for the Plots tab; native ROOT `TCanvas` windows for
everything else, kept responsive by a 100 ms `QTimer` calling `gSystem.ProcessEvents()`.

The organising idea is that **the electrode set is data**. `ELECTRODE_IDS`, `ELECTRODE_LABELS` and
`electrode_color()` are one vocabulary shared with the C++ labels and the ROOT branch names, and the
Plots, Waveforms, Integrals and Weighting Field tabs all lay themselves out from the run's own
electrode list rather than from a fixed set of three.

The **Geometry** and **3D Tracks** tabs share one drawing kit, `_GeoView`: the wireframe drawers
(`draw_plate`, `draw_wire_y`, `draw_cylinder`, `draw_plane_z`, `draw_cell_box`,
`draw_copy_footprints`), the cut-plane logic (truncate / arc-restrict / cull), the track clipper and
a primitive budget. It was ported from the sibling `THGEM_mesh` project. Making the view cube an
object rather than a set of closures also removed a real bug: the closures read the view centre from
locals named `px/py/pz`, which `_update_track_plot` rebinds further down to the primary track's
coordinate arrays.

`_GeoView.estimate_objects` projects a draw's primitive count *before* drawing, so
`_geo_pick_detail` can walk `_GEO_REDUCTION_LADDER` and pick a detail rung that fits
`_GEO_OBJECT_BUDGET`. The reduction is always reported — in the Qt status label, the canvas
annotation and the log — because silently drawing something other than what was configured is worse
than drawing less.

Two canvas rules, both learned the hard way in the sibling projects:

- `_ensure_canvas` connects `Closed()` to a `TPyDispatcher` that nulls the attribute.
  `GetListOfCanvases()` is unreliable (closed canvases linger), and drawing into a closed canvas on
  macOS writes to a freed Cocoa drawable and hard-crashes.
- Every drawn ROOT object must be appended to a `self._*_objects` list, or Python's GC destroys it
  while the canvas still references it.

`main()` ends with `os._exit(code)` to bypass Python/ROOT atexit destructors that segfault on macOS.

## 11. Numerical subtleties

A consolidated list of the things that are not obvious from the code:

1. **Two RNGs.** `AvalancheMicroscopic` and `AvalancheMC` draw from Garfield's own engine, not ROOT's
   `gRandom`. Seed both. `Random::SetEngine` copies by value, so seed the engine *first*.
2. **`SetMedium` after `SetMesh`.** `ComponentGrid::SetMesh` calls `Reset()`, which clears the medium.
3. **Re-apply `SetMaxElectronEnergy` after `LoadGasFile`.** `AvalancheMicroscopic` samples every step
   against the *maximum* collision rate over the whole energy grid, so a ceiling far above the
   energies electrons actually reach costs a proportional number of wasted null collisions.
   `LoadGasFile` restores the file's EFINAL.
4. **The wire is thinner than a grid cell.** At typical resolution no node falls inside a 50 µm wire,
   so the in-solid flag cannot stop a charge there, and trilinear interpolation smears the near-wire
   1/r field. The one-cell z-inset at the top handles it: charges terminate a cell below the wire
   plane. Exact for electrons, which drift away from the cathode; approximate for back-drifting ions.
5. **Conductor singularities produce `nan`.** A node landing exactly on the wire axis sits on the 1/r
   singularity of neBEM's line-charge primitive. Such a node is inside the conductor, so it is zeroed
   and marked absorbing. A bare `nan` would make `ComponentGrid::LoadData` reject the **whole** file.
   The transport sampler guards this inline; the files `SaveWeightingField` writes are scrubbed
   afterwards, because Garfield writes them itself.
6. **`nan` does not round-trip through `operator>>`.** libc++'s numeric extraction *rejects*
   `"nan"`/`"inf"` rather than parsing them, so a parse-then-`isfinite` test silently passes them
   through. `ScrubNonFinite` matches the literal spelling instead.
7. **Trailing-zero trimming needs a decimal point.** At precision 0 the fixed form has none, and an
   unguarded trim eats the number's own zeros — 600 prints as "6". (Both sibling projects still have
   this bug.)
8. **A truncated cache is not rejected.** `ComponentGrid::LoadElectricField` silently leaves missing
   nodes at zero, which would run the avalanche in a bogus ~zero field. The node count is validated
   against the grid, and the sampler writes atomically via `.part` + rename.
9. **`wire_between_holes` and parity.** See §2 — the canonical lattice already puts a hole under the
   wire for odd N and between wires for even N, so the half-pitch shift must follow the parity.
10. **neBEM's z-periodicity message is noise.** `UpdatePeriodicity: Periodic length is not set.
    Reset.` is neBEM deactivating periodicity along z, which this geometry never requests.
11. **`transport_max_energy_eV` self-extends, expensively.** If an electron exceeds it,
    `MediumMagboltz::GetElectronCollisionRate` calls `SetMaxElectronEnergy(1.05 * e)` and rebuilds
    the rate table, printing a warning. So the 200 eV default is never a correctness risk — but in a
    high-field regime (a transfer gap run at 100+ kV/cm) it ratchets up 5 % per step, and the repeated
    rebuilds cost far more than simply setting a large enough ceiling up front. See also §6: nothing
    warns about this, because nothing is wrong.

## 12. Extending it

**Add a config knob**: struct field + default → `LoadConfig` read + validation → `ConfigToJson` echo
→ GUI widget + `to_config_dict` + `load_from_dict` → **and add it to `GeometryKey`** if it changes
the geometry, or to `DeriveFieldCacheName` if it changes only the applied fields. Forgetting the
cache key is the classic mistake: the run silently reuses a cache for a different detector.

**Add a readout electrode**: give the solid a `SetLabel`, add the id to `kAllElectrodeIds` and to
`ELECTRODE_IDS` / `ELECTRODE_LABELS` / `ELECTRODE_COLOR_OFFSETS` in the GUI. Everything else — the
weighting solve, the cache, the branches, the profiles, the plots — is generated from the list.

**Change the stack** (a third plate, a different cathode): `DthgemGeom` gains its z planes and
potentials, `DthgemDetector::AddPlate` is already generic, `InGas` gains a term, `ValidateField` gains a
zone, and the GUI's `derived` block grows. The plate code is deliberately one code path used twice.

**Speed**: the neBEM solve is O(n³) in element count and the sampling pass is O(nodes × elements).
Coarsen `target_element_size_um`, `min/max_elements` and `hole_sectors` first; drop `periodic_copies`
only as far as the field validation still passes.
