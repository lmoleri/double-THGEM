# double-THGEM — a two-stage THGEM cascade with a wire cathode

A [Garfield++](https://garfieldpp.web.cern.ch/) simulation of a **two-stage THGEM cascade** read out
through an optional anode pad, with a **plane of wires as the drift cathode**. Primary electrons
released in the drift gap are funnelled into the first plate's holes, multiplied there, transferred
across a gap into the second plate, multiplied again, and collected on the readout electrode.

The project ships a C++ simulation binary and a PyQt5 desktop GUI that share one JSON configuration
schema.

It is the third in a family: [tgc-garfield](https://github.com/lmoleri/tgc-garfield) (a wire chamber,
analytic field) and [THGEM-garfield](https://github.com/lmoleri/THGEM-garfield) (one hole plate,
neBEM). This project takes the THGEM project's field engine, gas, avalanche, signal and I/O
machinery, and
puts a wire cathode above two plates instead of a solid one above a single plate.

> **Status:** the field solve and the transport chain are verified end to end — the neBEM solve, the
> field validation, the geometry-keyed caches, a multiplying two-stage avalanche with per-stage gain
> diagnostics, and every GUI tab against real output.

---

## Detector model

```
   z                ○   ○   ○   ○   ○      wire cathode  V_wire   (wires ∥ y)
   ↑                      drift gap
   │        ▓▓▓▓░░▓▓▓▓▓▓░░▓▓▓▓            THGEM 1   V_1top / V_1bot
   │                     transfer gap
   │        ▓▓▓▓░░▓▓▓▓▓▓░░▓▓▓▓            THGEM 2   V_2top / V_2bot
   │                    induction gap
   │        ═══════════════════            anode pad  0 V   (optional)
            |←── hole pitch p ──→|
```

Electrons drift **−z**, toward the most-positive bottom electrode. The configuration is given in
physics terms and the six electrode potentials are derived with the bottom electrode as the 0 V
reference:

```
anode on:   V_anode = 0 ;  V_2bot = −E_ind · d_ind
anode off:                 V_2bot = 0            (THGEM 2 bottom Cu is the reference)
V_2top = V_2bot − ΔV_THGEM2
V_1bot = V_2top − E_transfer · d_transfer
V_1top = V_1bot − ΔV_THGEM1
V_wire = V_1top − E_drift · d_drift
```

`e_drift_kvcm` is the drift-gap **average** (ΔV / gap). Under a wire cathode the local field is not
uniform: it is strong near a wire, sags to roughly half the average midway down the gap, and rises
again as the field funnels into the first plate's holes. That slow mid-gap region dominates the
transit time — see [Time window](#time-window-why-a-run-can-show-no-avalanche).

## The periodic cell

The neBEM solve is one periodic cell, tiled with **translation** periodicity in x and y:

- x-period `cellX = holes_per_wire × hole_pitch` — one wire, `holes_per_wire` holes per plate.
- y-period `cellY = hole_pitch`.
- The wire sits at `x = 0`, running along **y**, with a half-length of `cellY/2` so the periodic
  copies concatenate into a continuous wire. `wire_between_holes` shifts the hole lattice by half a
  pitch so the wires run between hole columns instead of above one.
- THGEM 2's hole lattice may be staggered freely (`thgem2.offset_x_um` / `offset_y_um`); a half-pitch
  offset is the usual way to break the line of sight between stages.

Both plates therefore share one hole **pitch** — a single periodic cell cannot hold two
incommensurate lattices — but differ in every other dimension and in their offset.

Translation rather than mirror periodicity (the single-plate sibling uses mirror on its transport
grid) because a staggered second plate, or a wire sitting between holes, leaves the cell without a
mirror plane; mirroring it would fabricate a geometry that is not the one neBEM solved.

## How the field is computed

1. **`ComponentNeBem3d`** — Garfield's native boundary-element solver — solves the cell: a
   `SolidWire` cathode, two plates of `SolidHole` top-Cu / dielectric / bottom-Cu, and an optional
   `SolidBox` anode, in a `GeometrySimple`. neBEM meshes a `SolidWire` as a line-charge primitive,
   which is what makes a 50 µm conductor affordable next to millimetre plates.
2. Direct neBEM lookups are far too slow to drive an avalanche, so the solved field is **sampled once
   onto a `ComponentGrid`** (fast trilinear interpolation) and **cached to disk, keyed by the
   geometry and field settings** (`field_cache/dthgem_field_*.txt`). Re-running an unchanged geometry
   reloads the field in a fraction of a second instead of re-solving.
3. The sampler writes an **in-solid flag** per node, so charges are absorbed on contact with copper
   or dielectric. That test is analytic (wrap to the nearest lattice point) rather than a
   `GeometrySimple::GetMedium` lookup, because the field is periodic while the solids exist only at
   their literal positions — a staggered plate puts material across the cell edge where no solid
   sits, and the lookup would report gas inside copper.
4. The **signal** on each read-out electrode comes from that electrode's **true Shockley–Ramo
   weighting field and potential**, solved by neBEM (1 V on it, 0 V on all others) and sampled onto
   the same grid. Weighting caches are keyed on the **geometry only** — a weighting field does not
   depend on the applied voltages — so a whole ΔV scan reuses one solve.

### Field validation

Every run walks the hole axes and checks the field before any charge is transported, printing e.g.

```
  Field validation on the THGEM 1 hole axis (x = 0 cm, y = 0 cm):
    induction     Ez     2.029 ..     6.174 kV/cm   peak |E|     6.17 kV/cm   dV    -335.4 V
    THGEM2 hole   Ez     7.553 ..    14.503 kV/cm   peak |E|     14.5 kV/cm   dV    -552.2 V
    transfer      Ez     1.089 ..     5.645 kV/cm   peak |E|     5.64 kV/cm   dV    -244.5 V
    THGEM1 hole   Ez     7.085 ..    14.394 kV/cm   peak |E|    14.39 kV/cm   dV    -542.5 V
    drift         Ez     0.242 ..     6.488 kV/cm   peak |E|     6.49 kV/cm   dV    -139.7 V
    wire surface (estimate)  |E| ~ 4.22 kV/cm
  Field validation passed: E_z > 0 in every gap, potential falls monotonically toward the wire.
```

`E_z` must be positive everywhere in the gas: the bottom electrode is the reference and the wire is
the most negative, so the potential falls with z. The dominant failure mode of a periodic neBEM solve
is a **reversed** on-axis field in one gap — the tiled wire and anode patches only approximate
infinite structures, and a truncated periodic sum flips the sign mid-gap, trapping every drifting
charge. It is silent and expensive to diagnose downstream, so it is checked explicitly.

A flagged gap is a **warning, never a failure** — the run still completes and writes everything. The
message names the likely cause, because there are two:

- **The gap has no field applied to it.** With `e_drift_kvcm: 0` (or the transfer/induction
  equivalent) there is no potential across that gap, so the neighbouring hole fields are the only
  thing acting there and they reverse it near the boundary. That is the configuration doing exactly
  what it was told; raise the named key. This is common when exploring, and has nothing to do with
  the solve.
- **Anything else.** With a field applied across the gap, a reversal really is almost always too few
  `periodic_copies` — raise it and re-run.

The check runs twice: once on the raw neBEM solution, once on the interpolated grid the avalanche
actually sees. Each plate's hole zone is sampled on **that plate's own** axis — with a staggered
second plate the first plate's axis runs through its dielectric, and sampling the hole field there
would report a meaningless (and spuriously "reversed") result.

Peak fields are also compared against the Magboltz table ceiling, with a warning when the table falls
short of the largest field in the detector.

## Time window: why a run can show "no avalanche"

The run also estimates how long an electron needs to cross the whole stack:

```
    full-stack electron transit time ~ 277 ns (wire plane -> bottom electrode);
    simulation.time_window_ns = 600 ns
```

`simulation.time_window_ns` bounds the *transport*, not just the signal binning. If it is shorter
than the transit time, primaries released high in the drift gap end as `outside time window` before
reaching THGEM 1 and the run reports no avalanche at all — which reads like a broken field rather
than a too-short window. A wire cathode makes this easy to underestimate, because the mid-gap field
is about half the configured average. The run warns when the window is too short.

## Readout electrodes

Up to six, selected per run in `readout.electrodes`:

| id | electrode |
|---|---|
| `wire_cathode` | the wire plane |
| `thgem1_top` / `thgem1_bottom` | THGEM 1's two copper faces |
| `thgem2_top` / `thgem2_bottom` | THGEM 2's two copper faces |
| `anode` | the anode pad (only when `anode_enabled`) |

Each costs one neBEM weighting solve, one sampling pass and one cached grid (tens of MB), so the
default is a single electrode: `anode`, or `thgem2_bottom` when the anode is disabled. That
electrode *collects* the avalanche, so its integrated charge is negated for a conventionally positive
value; the others carry bipolar induced signals whose net charge is ~0.

## Cascade diagnostics

A two-stage stack fails in more ways than a single plate, so each run reports where the charge went:

```
  [fate] multiplied 11/25 events; primary endpoint: {attached @ thgem1-hole: 7}
         {attached @ thgem2-hole: 3} {left drift area @ induction: 11} {outside time window @ drift: 3}
  [cascade] <G1> = 1.16, <transfer> = 0.56, <G2> = 2.39, <total e-> = 326.9
```

`G1` is `1 + ` the electrons born in THGEM 1; `transfer` is the fraction of that charge that reaches
THGEM 2; `G2` is the multiplication seen by the charge that got there. Together they separate a poor
total gain into "stage 1 is weak" and "the transfer gap loses the charge". Per-event values are in
the `gain_thgem1`, `gain_thgem2`, `transfer_eff`, `n_born_thgem1`, `n_born_thgem2` and
`n_entered_thgem2` tree branches; per-point means are in `summary.csv` and the Plots tab.

### A multiplying transfer gap

`e_transfer_kvcm` accepts up to 200 kV/cm, which is well past the point where the transfer gap stops
being a passive coupling region. Above roughly 20–30 kV/cm it multiplies in its own right, like a
parallel-plate stage — a deliberate multi-step design, and the reason the ceiling is that high.

**The per-stage diagnostics do not account for it.** Births are counted only inside the two plates'
z-bands, so an electron born in the transfer gap lands in neither `G1` nor `G2`, and `transfer_eff`
(defined as `n_entered_thgem2 / G1`) rises above 1. The *total* avalanche size, the collected charge
and the waveforms all stay correct — it is only the factorisation into stages that goes blind. Read
`h_avalanche_size` and the collected charge, not `G1`/`G2`, when running the transfer gap hot.

Note also that `e_transfer_kvcm` sets the *copper-face to copper-face average*, which is realised
between the holes — not on the hole axis, where the two plates' hole fields pull the potential and
the local field is markedly lower. Measured mid-gap on a 240 µm transfer gap at a nominal
150 kV/cm: **144 kV/cm between the holes, 94 kV/cm on the axis**. The transferred charge travels
near the axis, so the field it actually sees is the lower number.

Two practical points for that regime:

- **No gas regeneration is needed.** The shipped table is tabulated to `e_field_max_vcm` = 400 kV/cm
  (α = 3498 /cm at 159 kV/cm), so 150 kV/cm is interpolated, not extrapolated, and the run's
  peak-field check stays quiet.
- **Raise `gas.transport_max_energy_eV`.** The 200 eV default is a performance choice tuned for a
  ~24 kV/cm hole. It is not a correctness risk — Garfield extends the table when an electron exceeds
  it — but at 150 kV/cm it does so 5 % at a time, rebuilding the collision-rate table and printing a
  warning on each step. Set it high enough up front instead.

## GUI

`python3 gui/app.py` opens a PyQt5 window: a config panel on the left, and result tabs on the right —
Log, Summary, Plots, Waveforms, Integrals, 3D Tracks, E-Field, Weighting Field, Magboltz. It runs the
same binary against the same JSON schema.

- **Plots / Waveforms / Integrals** lay out one panel per read-out electrode, following the run's own
  electrode list rather than a fixed set.
- **Geometry** draws the resolved stack as a 3D wireframe, read from a run's `run_config.json`
  alone — no transported events and no ROOT file, so any earlier run is inspectable without
  re-solving. *Load run …* opens any results directory. The **one cell that was actually solved** is
  drawn heavy and magenta; the rest are the tiling neBEM applies, dotted and grey, so you can see how
  the two plates' lattices line up. Holes are drawn as the polygon `hole_sectors` meshes, not as
  smooth circles. A cut plane (x/y/z, with *Flip side*) slices the wireframe, and an annotation
  column lists every z plane, every potential, each gap's field recomputed as |ΔV|/Δz, both hole
  lattices and the transport-grid node budget. Raising **Cells** past what the primitive budget
  allows degrades the drawing one documented rung at a time and says so rather than hanging.
- **E-Field** draws the x–z slice (across the wires) *and* the y–z slice (along one). Unlike a
  single-plate cell the two are not equivalent — the wires break the x/y symmetry. Both plates'
  copper and hole walls, the cathode wires and the anode are overlaid, and a **Cells** spinbox tiles
  the one simulated cell across x (exact, since the field is periodic).
- **Weighting Field** has an electrode selector plus an **all electrodes** overlay of the on-axis
  `W(z)`: each should peak at its own place in the stack, the direct check that the signals are not
  swapped.
- **3D Tracks** renders both plates' hole blocks (in distinct colours, so a stagger is visible), the
  cathode wires, the primary and avalanche trajectories and — with ion drift on — the ion paths
  colour-coded by destination.

All overlays read the run's resolved geometry from `run_config.json`'s `derived` block, not from the
config panel, so they always describe the run on screen even after the panel has been edited.

## Layout

```
├── src/dthgem_sim.cc          simulation binary (C++20)
├── gui/app.py              PyQt5 desktop GUI
├── config/
│   ├── default_dthgem.json    baseline configuration
│   └── smoke_dthgem.json      fast, coarse-mesh smoke test (used by CTest)
├── gas/                    Magboltz gas table (*.gas) + *_props.csv sidecar
├── field_cache/            neBEM field/weighting caches (generated; gitignored)
├── third_party/nlohmann/   vendored single-header JSON library
└── CMakeLists.txt
```

`gas/*.gas` is a cached Magboltz transport table (a function of the gas and field grid only, not the
geometry); one is committed so a fresh clone can run without an hours-long regeneration. The neBEM
caches are **not** committed: a double-THGEM cell spans a much taller z range than a single plate and
needs one map per readout electrode on top of the transport field, so they run to tens of MB each.
They regenerate automatically when missing.

## Build

ROOT's `FindVdt.cmake` does not locate Vdt automatically here, and sourcing `setupGarfield.sh` does
not propagate into CMake, so both paths are passed explicitly:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DVDT_INCLUDE_DIR=/path/to/miniforge3/include \
  -DVDT_LIBRARY=/path/to/miniforge3/lib/libvdt.dylib \
  -DCMAKE_PREFIX_PATH="/path/to/Garfield++/local/garfield;/path/to/miniforge3"
cmake --build build -j4
```

## Run

Ion mobility tables and the Heed database are found through the environment:

```bash
export GARFIELD_INSTALL=/path/to/Garfield++/local/garfield
export HEED_DATABASE=$GARFIELD_INSTALL/share/Heed/database

./build/dthgem_sim --config config/default_dthgem.json --out results
python3 gui/app.py
```

`dthgem_sim` writes `dthgem_sim.root`, `summary.csv` and a resolved `run_config.json` into a timestamped
subdirectory of `--out`. Run it from the project root so the relative `gas/` and `field_cache/` paths
resolve (the GUI does this for you).

CLI: `--config <path>`, `--out <dir>`, `--run-name <name>`, `--distance <mm>`, `--field-only`,
`--help`.

Exit codes:

| | |
|---|---|
| `0` | clean — the field validation raised nothing |
| `2` | the run **completed and wrote its output**, but the field validation flagged something |
| `1` | a genuine error; nothing usable was produced |

`2` is a status, not a failure: it exists so a sweep or a CI job can tell a clean solve from a
flagged one without parsing stdout. The GUI loads such a run normally and says so in the status bar.

### Field-only runs

**`--field-only`** solves the field, samples it, dumps the field and weighting maps, and exits before
any transport. It is the cheap way to validate a new geometry — the field solve is the expensive part
and a bad one is the failure that costs the most time to diagnose downstream.

Setting **`simulation.n_events: 0`** in the config does exactly the same thing, which is how the GUI
asks for it: set Events to 0 (the spinbox shows `0  (field only)`) and press Run. Either way the
field *and* every read-out electrode's weighting map are produced, so the E-Field and Weighting Field
tabs are populated; only the transport is skipped. The run directory then holds `dthgem_sim.root` and
`run_config.json` but no `summary.csv` and no `dist_*` directories, and the auto-generated folder
name ends in `__field` rather than `__n<N>`. The GUI notices and opens the E-Field tab.

Use the flag to field-check a config without editing it, and the config key when field-only *is* the
run you mean.

```bash
ctest --test-dir build          # smoke_dthgem_sim, runs from the project root
```

## Configuration

| Section | Keys |
|---|---|
| `geometry` | `hole_pitch_um`, `wire_diameter_um`, `holes_per_wire`, `wire_between_holes`, `drift_gap_mm`, `transfer_gap_mm`, `induction_gap_mm`, `anode_enabled`, `thgem1` / `thgem2` sub-objects (`hole_diameter_um`, `plate_thickness_um`, `copper_thickness_um`, `rim_um`, `dielectric_material`, and for `thgem2` also `offset_x_um` / `offset_y_um`), plus neBEM mesh and transport-grid controls (`target_element_size_um`, `min_elements`, `max_elements`, `periodic_copies`, `hole_sectors`, `grid_nx`, `grid_ny`, `grid_nz`) |
| `fields` | `e_drift_kvcm`, `delta_v_thgem1_V`, `e_transfer_kvcm`, `delta_v_thgem2_V`, `e_induction_kvcm` |
| `readout` | `electrodes` (list of ids; `null` → the collecting electrode alone) |
| `source` | `energy_keV`, `source_distances_mm` (height above THGEM 1's top copper; `null` = random over the drift gap), `x_positions_cm` (`null` = random over the cell; a fixed `x` pins `y` to THGEM 1's hole row) |
| `gas` | Magboltz mixture, temperature, pressure, Penning, field grid |
| `simulation` | `n_events` (**0 = field only**, see above), `max_avalanche_size`, `time_window_ns`, `time_step_ns`, `enable_ion_drift` (default off), `store_drift_lines`, `ion_max_step_um`, `ion_time_window_ns`, `max_ions_drifted`, `random_seed` |
| `amplifier` | `enable`, `gain_db`, `input_impedance_ohm`, `bandwidth_high_hz`, `output_sample_ns` |

Every `thgem2` key defaults to the corresponding `thgem1` value, so an omitted or partial `thgem2`
section is an exact copy of the first plate — except the offsets, which must be asked for explicitly.

## Transport bounds and known limitations

- **Electrode collection** — the `Sensor` drift area is inset one transport-grid cell in z, so a
  charge reaching the bottom electrode steps outside the area and terminates as
  `StatusLeftDriftArea`. The inset matters: with `zmin` exactly at the anode the interpolated field
  in the last cell is too weak to push the electron across, so it hovers a cell above and diffuses
  sideways for the whole time window.
- **The wire is thinner than a grid cell.** At a typical resolution no grid node ever falls inside a
  50 µm wire, so the in-solid flag cannot stop a charge there, and trilinear interpolation smears the
  near-wire 1/r field. The same one-cell z-inset at the top handles it: charges terminate a cell
  below the wire plane. That is exact for electrons, which drift away from the cathode, and
  approximate for back-drifting ions. Raising `grid_nx` improves the near-wire field.
- **Conductor singularities.** A grid node landing exactly on the wire axis sits on the 1/r
  singularity of neBEM's line-charge primitive and samples as `nan`. Such nodes are inside the
  conductor, so they are zeroed and marked absorbing — a bare `nan` would otherwise make
  `ComponentGrid` reject the whole cached file.
- **Ion drift** uses `AvalancheMC` (distance-stepped, time-bounded), not `DriftLineRKF`, which has no
  step-count or time bound and loops forever on a field stagnation point. It is off by default: ions
  induce ~nothing on the readout and are ~1000× slower than electrons.
- **Console noise.** neBEM prints `UpdatePeriodicity: Periodic length is not set. Reset.`
  during setup. It is deactivating periodicity along **z**, which this geometry never asks for (only
  x and y are periodic); the message is Garfield's, and harmless.
- **neBEM cost** is the practical limit. The element count scales with `holes_per_wire` and with the
  two plates, and the LU inversion is O(n³). Start coarse (as `smoke_dthgem.json` does), measure, then
  refine.
