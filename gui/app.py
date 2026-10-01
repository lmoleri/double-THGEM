#!/usr/bin/env python3
"""
Double-THGEM Simulation GUI

A PyQt5 desktop application for configuring, running and displaying results from
the dthgem_sim Garfield++ binary: a two-stage THGEM cascade under a wire cathode,
read out through an optional anode pad.

Launch from anywhere:
    python3 projects/double_THGEM/gui/app.py
"""

import json
import math
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QFont, QFontDatabase
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

# ROOT colour palettes offered by the E-Field / Weighting Field tabs.  The maps are
# drawn in an interactive ROOT canvas (right-click to zoom), so these are ROOT's own
# palettes (TColor::EColorPalette) rather than matplotlib names.
_ROOT_PALETTE = {
    "Viridis":     112,
    "Bird":         57,
    "Cividis":     113,
    "Thermometer": 105,
    "Dark body":    53,
}

# ---------------------------------------------------------------------------
# Readout electrodes
# ---------------------------------------------------------------------------

# The six electrodes dthgem_sim can read out, in physical stack order (top → bottom).
# These strings are the C++ Solid labels, the Sensor electrode names and the ROOT
# branch prefixes, so the same vocabulary runs from the config panel to the plots.
ELECTRODE_IDS = [
    "wire_cathode",
    "thgem1_top",
    "thgem1_bottom",
    "thgem2_top",
    "thgem2_bottom",
    "anode",
]

ELECTRODE_LABELS = {
    "wire_cathode":  "Wire cathode",
    "thgem1_top":    "THGEM 1 top Cu",
    "thgem1_bottom": "THGEM 1 bottom Cu",
    "thgem2_top":    "THGEM 2 top Cu",
    "thgem2_bottom": "THGEM 2 bottom Cu",
    "anode":         "Anode pad",
}

# Distinct ROOT colours, one per electrode, so a given electrode keeps its colour
# across the Waveforms, Integrals and Weighting Field tabs.
ELECTRODE_COLOR_OFFSETS = {
    "wire_cathode":  ("kGreen",  2),
    "thgem1_top":    ("kOrange", 7),
    "thgem1_bottom": ("kRed",    1),
    "thgem2_top":    ("kMagenta", 2),
    "thgem2_bottom": ("kViolet", 1),
    "anode":         ("kBlue",   1),
}


# Geometry-tab wireframe styling: (ROOT colour base, offset, line style).
# The electrode rows mirror ELECTRODE_COLOR_OFFSETS so a conductor keeps one
# colour across Waveforms, Integrals, Weighting Field and Geometry.  The two
# dielectric rows are not electrodes — they are the foils, greyed so the copper
# faces read as the conductors they are.
_GEO_STYLE = {
    "wire_cathode":  ("kCyan",    2, 1),
    "thgem1_top":    ("kOrange",  7, 1),
    "thgem1_bottom": ("kRed",     1, 1),
    "thgem1_diel":   ("kGray",    2, 1),
    "thgem2_top":    ("kMagenta", 2, 1),
    "thgem2_bottom": ("kViolet",  1, 1),
    "thgem2_diel":   ("kGray",    3, 1),
    "anode":         ("kBlue",    1, 1),
    "cell":          ("kMagenta", 1, 1),   # the neBEM cell that was solved
    "copies":        ("kGray",    1, 3),   # tiled display copies
    "cut":           ("kRed",     1, 7),
}


def geo_color(key):
    """ROOT colour index for one _GEO_STYLE key (needs PyROOT imported)."""
    import ROOT  # noqa: PLC0415
    base, off, _ = _GEO_STYLE.get(key, ("kBlack", 0, 1))
    return getattr(ROOT, base) + off


def geo_style(key):
    """ROOT line style for one _GEO_STYLE key."""
    return _GEO_STYLE.get(key, ("kBlack", 0, 1))[2]


def electrode_color(eid):
    """ROOT colour index for one electrode id (lazy: needs PyROOT imported)."""
    import ROOT
    base, off = ELECTRODE_COLOR_OFFSETS.get(eid, ("kBlack", 0))
    return getattr(ROOT, base) + off


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

SCRIPT_DIR       = Path(__file__).parent.resolve()               # …/projects/double_THGEM/gui/
DTHGEM_DIR          = (SCRIPT_DIR / "..").resolve()                 # …/projects/double_THGEM/
BINARY           = DTHGEM_DIR / "build" / "dthgem_sim"
GARFIELD_INSTALL = (DTHGEM_DIR / "../../local/garfield").resolve()  # …/local/garfield/
GAS_DIR          = DTHGEM_DIR / "gas"                               # gas tables + _props.csv sidecars


# ---------------------------------------------------------------------------
# Gas filename derivation
# ---------------------------------------------------------------------------

def derive_gas_filename(gas: dict) -> str:
    """Return a deterministic .gas filename from gas config parameters."""
    g1  = gas.get("gas1", "ar")
    f1  = round(gas.get("gas1_fraction_pct", 70.0))
    g2  = gas.get("gas2", "co2")
    f2  = 100 - f1
    T   = round(gas.get("temperature_K", 293.15))
    P   = round(gas.get("pressure_Torr", 760.0))
    Ee  = round(gas.get("max_electron_energy_eV", 2000.0))
    Ef    = round(gas.get("e_field_max_vcm", 400000.0) / 1000)
    EfMin = round(gas.get("e_field_min_vcm", 100.0))
    n   = gas.get("n_field_points", 10)
    c   = gas.get("n_magboltz_collisions", 2)
    pen = "pen" if gas.get("enable_penning", True) else "nopen"
    return f"{g1}{f1}_{g2}_{f2}_T{T}_P{P}_Ee{Ee}_Ef{EfMin}v-{Ef}k_n{n}_c{c}_{pen}.gas"


def derive_gas_props_filename(gas: dict) -> str:
    """Return the sidecar CSV filename for Magboltz transport properties."""
    return derive_gas_filename(gas).replace(".gas", "_props.csv")


# ---------------------------------------------------------------------------
# Background simulation runner
# ---------------------------------------------------------------------------

class SimRunner(QThread):
    """Runs dthgem_sim in a background thread and emits stdout line-by-line."""

    log_line = pyqtSignal(str)   # one stdout line
    finished = pyqtSignal(str)   # emits the run output directory on success
    failed   = pyqtSignal(str)   # emits an error message on failure
    stopped  = pyqtSignal()      # user asked to stop (not an error)

    # dthgem_sim exit codes: 0 = clean, 2 = the run completed and wrote its output
    # but the field validation flagged something, anything else = a real error.
    EXIT_OK       = 0
    EXIT_WARNINGS = 2

    def __init__(self, config_dict: dict, out_dir: str,
                 run_name: str = "", parent=None):
        super().__init__(parent)
        self._config    = config_dict
        self._out_dir   = out_dir
        self._run_name  = run_name          # passed as --run-name to binary
        self._proc: subprocess.Popen | None = None
        self._stopped   = False             # set when stop() is requested
        self.exit_code  = None              # read by MainWindow after finished

    # ── public ──────────────────────────────────────────────────────────

    def stop(self):
        """Ask the subprocess to terminate (called from the main thread)."""
        self._stopped = True
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()

    # ── private ─────────────────────────────────────────────────────────

    def run(self):  # noqa: PLR0912 — runs in the worker thread
        # Write a temporary config file
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".json", delete=False
            ) as tf:
                json.dump(self._config, tf, indent=2)
                tmp_cfg = tf.name
        except OSError as exc:
            self.failed.emit(f"Could not write temporary config: {exc}")
            return

        cmd = [str(BINARY), "--config", tmp_cfg, "--out", self._out_dir]
        if self._run_name:
            cmd += ["--run-name", self._run_name]

        env = os.environ.copy()
        env["GARFIELD_INSTALL"] = str(GARFIELD_INSTALL)
        env["HEED_DATABASE"] = str(GARFIELD_INSTALL / "share" / "Heed" / "database")

        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                cwd=str(DTHGEM_DIR),   # relative gas-file paths resolve from here
                env=env,
            )
            for line in self._proc.stdout:
                self.log_line.emit(line.rstrip())
            self._proc.wait()
            ret = self._proc.returncode
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))
            return
        finally:
            try:
                os.unlink(tmp_cfg)
            except OSError:
                pass

        if self._stopped:
            self.stopped.emit()          # user-initiated stop — not an error
            return
        self.exit_code = ret
        if ret not in (self.EXIT_OK, self.EXIT_WARNINGS):
            self.failed.emit(f"Binary exited with code {ret}")
            return
        if ret == self.EXIT_WARNINGS:
            # The run finished and wrote everything; only the field validation
            # flagged something.  Say so and carry on loading the results —
            # treating this as a crash used to throw away a completed run.
            self.log_line.emit(
                "\n[GUI] The run completed and wrote its output, but the field "
                "validation flagged something — see the WARNING above.")

        # Locate the sub-directory the binary created.
        # If we passed --run-name we already know the exact path; otherwise
        # glob for any folder matching the naming pattern (supports both the
        # new date-prefixed names and old-style V<V>V__n<N> directories).
        out_path = Path(self._out_dir)
        if self._run_name:
            run_dir = str(out_path / self._run_name)
        else:
            # Matches both "__n<N>" runs and the "__field" name a field-only
            # run gets; the date prefix is what makes "*__*" specific enough.
            subdirs = sorted((p for p in out_path.glob("*__*") if p.is_dir()),
                             key=lambda p: p.stat().st_mtime)
            run_dir = str(subdirs[-1]) if subdirs else self._out_dir
        self.finished.emit(run_dir)


# ---------------------------------------------------------------------------
# Config panel (left side)
# ---------------------------------------------------------------------------

class PlateWidgets:
    """The five spinboxes/combo describing one THGEM plate, plus its stagger.

    Both plates use the same widget set, so the two group boxes are one code
    path and the "same as THGEM 1" mirroring is a single loop.
    """

    def __init__(self, form, mk_dspin, defaults, with_offset):
        self.hole_diameter = mk_dspin(50.0, 2000.0, 10.0, 1, defaults["hole"])
        self.hole_diameter.setToolTip("Hole diameter [μm]")
        self.plate_thickness = mk_dspin(50.0, 3000.0, 10.0, 1, defaults["thick"])
        self.plate_thickness.setToolTip("Dielectric foil thickness [μm]")
        self.copper_thickness = mk_dspin(0.0, 200.0, 5.0, 1, defaults["cu"])
        self.copper_thickness.setToolTip("Copper cladding thickness per face [μm]")
        self.rim_um = mk_dspin(0.0, 500.0, 5.0, 1, defaults["rim"])
        self.rim_um.setToolTip(
            "Etched rim [μm]: the copper is etched back from the hole edge, so the copper "
            "openings are wider than the dielectric hole by this amount (0 = straight hole).")
        self.dielectric = QComboBox()
        self.dielectric.addItems(["FR4", "Kapton"])

        form.addRow("Hole diameter [μm]",    self.hole_diameter)
        form.addRow("Plate thickness [μm]",  self.plate_thickness)
        form.addRow("Copper thickness [μm]", self.copper_thickness)
        form.addRow("Rim [μm]",              self.rim_um)
        form.addRow("Dielectric",            self.dielectric)

        self.offset_x = None
        self.offset_y = None
        if with_offset:
            self.offset_x = mk_dspin(-5000.0, 5000.0, 50.0, 1, 0.0)
            self.offset_x.setToolTip(
                "Hole-lattice stagger in x relative to THGEM 1 [μm].\n"
                "Half a pitch offsets this plate's holes midway between the first "
                "plate's — the usual way to break the line of sight between stages.")
            self.offset_y = mk_dspin(-5000.0, 5000.0, 50.0, 1, 0.0)
            self.offset_y.setToolTip("Hole-lattice stagger in y relative to THGEM 1 [μm].")
            form.addRow("Offset x [μm]", self.offset_x)
            form.addRow("Offset y [μm]", self.offset_y)

    def spinboxes(self):
        w = [self.hole_diameter, self.plate_thickness, self.copper_thickness, self.rim_um]
        if self.offset_x is not None:
            w += [self.offset_x, self.offset_y]
        return w

    def to_dict(self) -> dict:
        d = {
            "hole_diameter_um":    self.hole_diameter.value(),
            "plate_thickness_um":  self.plate_thickness.value(),
            "copper_thickness_um": self.copper_thickness.value(),
            "rim_um":              self.rim_um.value(),
            "dielectric_material": self.dielectric.currentText().lower(),
        }
        if self.offset_x is not None:
            d["offset_x_um"] = self.offset_x.value()
            d["offset_y_um"] = self.offset_y.value()
        return d

    def load(self, d: dict, fallback: dict):
        def get(key, default):
            return d.get(key, fallback.get(key, default))
        self.hole_diameter.setValue(   get("hole_diameter_um", 400.0))
        self.plate_thickness.setValue( get("plate_thickness_um", 400.0))
        self.copper_thickness.setValue(get("copper_thickness_um", 35.0))
        self.rim_um.setValue(          get("rim_um", 0.0))
        diel = str(get("dielectric_material", "fr4")).lower()
        self.dielectric.setCurrentText("Kapton" if diel == "kapton" else "FR4")
        if self.offset_x is not None:
            self.offset_x.setValue(d.get("offset_x_um", 0.0))
            self.offset_y.setValue(d.get("offset_y_um", 0.0))

    def copy_from(self, other):
        """Mirror the other plate's shape (not its stagger)."""
        self.hole_diameter.setValue(other.hole_diameter.value())
        self.plate_thickness.setValue(other.plate_thickness.value())
        self.copper_thickness.setValue(other.copper_thickness.value())
        self.rim_um.setValue(other.rim_um.value())
        self.dielectric.setCurrentText(other.dielectric.currentText())


class ConfigPanel(QScrollArea):
    """Scrollable panel with one QGroupBox per config section."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setMinimumWidth(360)

        container = QWidget()
        root_layout = QVBoxLayout(container)
        root_layout.setSpacing(8)

        # ── Cell & wire cathode ───────────────────────────────────────────
        cell_box  = QGroupBox("Cell && wire cathode")
        cell_form = self._left_form_layout(cell_box)

        self.hole_pitch = self._dspin(100.0, 5000.0, 10.0, 1, 800.0)
        self.hole_pitch.setToolTip(
            "Hole lattice pitch [μm], square, shared by both plates.\n"
            "One periodic cell cannot hold two incommensurate lattices, so the\n"
            "plates differ by an offset rather than by pitch.")
        self.wire_diameter = self._dspin(5.0, 500.0, 5.0, 1, 50.0)
        self.wire_diameter.setToolTip("Cathode wire diameter [μm]")
        self.holes_per_wire = self._spin(1, 8, 1)
        self.holes_per_wire.setToolTip(
            "Holes per wire: the wire pitch is this many hole pitches, and the\n"
            "periodic cell holds one wire and this many holes per plate.\n"
            "The neBEM solve cost grows with it — start at 1.")
        self.wire_between_holes = QCheckBox("Wire sits between holes")
        self.wire_between_holes.setToolTip(
            "Shift the hole lattice by half a pitch so the wires run between hole\n"
            "columns instead of directly above one.")
        self.wire_pitch_label = QLabel("—")
        self.wire_pitch_label.setStyleSheet("font-size: 10px; color: grey;")

        cell_form.addRow("Hole pitch [μm]",     self.hole_pitch)
        cell_form.addRow("Wire diameter [μm]",  self.wire_diameter)
        cell_form.addRow("Holes per wire",      self.holes_per_wire)
        cell_form.addRow("",                    self.wire_between_holes)
        cell_form.addRow("Wire pitch (derived)", self.wire_pitch_label)
        root_layout.addWidget(cell_box)

        # ── THGEM 1 / THGEM 2 ─────────────────────────────────────────────
        p1_box  = QGroupBox("THGEM 1 (upper)")
        p1_form = self._left_form_layout(p1_box)
        self.plate1 = PlateWidgets(
            p1_form, self._dspin,
            {"hole": 400.0, "thick": 400.0, "cu": 35.0, "rim": 0.0},
            with_offset=False)
        root_layout.addWidget(p1_box)

        p2_box  = QGroupBox("THGEM 2 (lower)")
        p2_form = self._left_form_layout(p2_box)
        self.plate2_same = QCheckBox("Same shape as THGEM 1")
        self.plate2_same.setChecked(True)
        self.plate2_same.setToolTip(
            "Mirror THGEM 1's hole diameter, thickness, copper, rim and dielectric.\n"
            "The stagger and the two ΔV values stay independent either way.")
        p2_form.addRow("", self.plate2_same)
        self.plate2 = PlateWidgets(
            p2_form, self._dspin,
            {"hole": 400.0, "thick": 400.0, "cu": 35.0, "rim": 0.0},
            with_offset=True)
        root_layout.addWidget(p2_box)

        self.plate2_same.toggled.connect(self._on_plate2_same_toggled)
        for w in self.plate1.spinboxes():
            w.valueChanged.connect(self._sync_plate2)
        self.plate1.dielectric.currentIndexChanged.connect(self._sync_plate2)

        # ── Gaps & anode ──────────────────────────────────────────────────
        gap_box  = QGroupBox("Gaps && anode")
        gap_form = self._left_form_layout(gap_box)

        self.drift_gap = self._dspin(0.2, 20.0, 0.5, 2, 3.0)
        self.drift_gap.setToolTip("Wire plane → THGEM 1 top copper [mm]")
        self.transfer_gap = self._dspin(0.1, 20.0, 0.5, 2, 2.0)
        self.transfer_gap.setToolTip("THGEM 1 bottom copper → THGEM 2 top copper [mm]")
        self.anode_enabled = QCheckBox("Anode pad present")
        self.anode_enabled.setChecked(True)
        self.anode_enabled.setToolTip(
            "With the anode off there is no induction gap: THGEM 2's bottom copper\n"
            "becomes the 0 V reference and the readout electrode, and the gas volume\n"
            "ends at its surface.")
        self.induction_gap = self._dspin(0.1, 20.0, 0.1, 2, 2.0)
        self.induction_gap.setToolTip("THGEM 2 bottom copper → anode pad [mm]")

        gap_form.addRow("Drift gap [mm]",     self.drift_gap)
        gap_form.addRow("Transfer gap [mm]",  self.transfer_gap)
        gap_form.addRow("",                   self.anode_enabled)
        gap_form.addRow("Induction gap [mm]", self.induction_gap)
        root_layout.addWidget(gap_box)

        # ── Fields (physics inputs → derived electrode potentials) ────────
        fld_box  = QGroupBox("Fields")
        fld_form = self._left_form_layout(fld_box)

        self.e_drift = self._dspin(0.0, 10.0, 0.1, 3, 0.5)
        self.e_drift.setToolTip(
            "Drift-gap field [kV/cm].\n"
            "This is the gap AVERAGE (ΔV / gap). Under a wire cathode the local\n"
            "field sags to roughly half of it midway down the gap, which is what\n"
            "sets the transit time.")
        self.delta_v1 = self._dspin(100.0, 3000.0, 25.0, 1, 1200.0)
        self.delta_v1.setToolTip("Voltage across THGEM 1, top → bottom copper [V]")
        self.e_transfer = self._dspin(0.0, 200.0, 0.5, 3, 1.0)
        self.e_transfer.setToolTip(
            "Transfer-gap field [kV/cm].\n"
            "Above roughly 20-30 kV/cm the transfer gap stops being a passive coupling\n"
            "region and multiplies in its own right, like a parallel-plate stage. That\n"
            "gain is real and shows up in the total avalanche size and the collected\n"
            "charge, but the per-stage readouts do not attribute it: electrons born in\n"
            "the gap are counted in neither G1 nor G2, so transfer_eff can exceed 1.\n"
            "The shipped Magboltz table already reaches 400 kV/cm, so no gas\n"
            "regeneration is needed; raise gas.transport_max_energy_eV for high-field\n"
            "runs to stop the collision-rate table ratcheting up during transport."
        )
        self.delta_v2 = self._dspin(100.0, 3000.0, 25.0, 1, 1200.0)
        self.delta_v2.setToolTip("Voltage across THGEM 2, top → bottom copper [V]")
        self.e_induction = self._dspin(0.0, 20.0, 0.5, 3, 2.0)
        self.e_induction.setToolTip("Induction-gap field [kV/cm] (anode only)")

        fld_form.addRow("E_drift [kV/cm]",     self.e_drift)
        fld_form.addRow("ΔV_THGEM1 [V]",       self.delta_v1)
        fld_form.addRow("E_transfer [kV/cm]",  self.e_transfer)
        fld_form.addRow("ΔV_THGEM2 [V]",       self.delta_v2)
        fld_form.addRow("E_induction [kV/cm]", self.e_induction)

        self.derived_v_label = QLabel("—")
        self.derived_v_label.setWordWrap(True)
        self.derived_v_label.setStyleSheet("font-size: 10px; color: grey;")
        fld_form.addRow("Electrode V (derived)", self.derived_v_label)
        root_layout.addWidget(fld_box)

        # ── Readout electrodes ────────────────────────────────────────────
        ro_box  = QGroupBox("Readout electrodes")
        ro_lay  = QVBoxLayout(ro_box)
        ro_hint = QLabel(
            "Each electrode costs one neBEM weighting-field solve and one cached "
            "grid (tens of MB), so keep this to what you actually plot.")
        ro_hint.setWordWrap(True)
        ro_hint.setStyleSheet("font-size: 10px; color: grey;")
        ro_lay.addWidget(ro_hint)
        self.readout_checks = {}
        for eid in ELECTRODE_IDS:
            cb = QCheckBox(ELECTRODE_LABELS[eid])
            cb.setChecked(eid == "anode")
            self.readout_checks[eid] = cb
            ro_lay.addWidget(cb)
        root_layout.addWidget(ro_box)

        # ── Advanced (neBEM mesh / transport grid) ────────────────────────
        adv_box  = QGroupBox("Advanced (neBEM mesh)")
        adv_box.setCheckable(True)
        adv_box.setChecked(False)
        adv_form = self._left_form_layout(adv_box)

        self.target_element = self._dspin(20.0, 1000.0, 10.0, 0, 120.0)
        self.target_element.setToolTip("neBEM target boundary-element size [μm]")
        self.grid_nx = self._spin(10, 401, 41)
        self.grid_nx.setToolTip(
            "Transport-grid nodes across the cell in x.\n"
            "The cell is holes_per_wire pitches wide, so raise this with that number\n"
            "to keep the resolution.")
        self.grid_ny = self._spin(10, 401, 41)
        self.grid_ny.setToolTip("Transport-grid nodes across the cell in y (one pitch)")
        self.grid_nz = self._spin(10, 801, 221)
        self.grid_nz.setToolTip("Transport-grid nodes along z (the whole stack)")
        self.periodic_copies = self._spin(0, 16, 9)
        self.periodic_copies.setToolTip(
            "neBEM periodic copies (uses 2n+1).\n"
            "Too few leaves the on-axis field REVERSED in a gap, which traps every\n"
            "drifting charge — the run's field validation is what catches it.")
        self.hole_sectors = self._spin(2, 16, 4)
        self.hole_sectors.setToolTip("Hole polygon sectors (2=square, 3=octagon, …)")
        self.min_elements = self._spin(1, 20, 2)
        self.max_elements = self._spin(1, 40, 4)

        adv_form.addRow("Target element [μm]", self.target_element)
        adv_form.addRow("Grid nx",             self.grid_nx)
        adv_form.addRow("Grid ny",             self.grid_ny)
        adv_form.addRow("Grid nz",             self.grid_nz)
        adv_form.addRow("Periodic copies",     self.periodic_copies)
        adv_form.addRow("Hole sectors",        self.hole_sectors)
        adv_form.addRow("Min elements",        self.min_elements)
        adv_form.addRow("Max elements",        self.max_elements)
        root_layout.addWidget(adv_box)

        # ── Source ────────────────────────────────────────────────────────
        src_box  = QGroupBox("Source")
        src_form = self._left_form_layout(src_box)

        self.energy_kev = self._dspin(0.1, 100.0, 0.1, 2, 5.9)

        self.dist_random = QCheckBox("Random (uniform over drift gap)")
        self.dist_random.setChecked(False)
        self.distances  = QLineEdit("1.0")
        self.distances.setToolTip(
            "Comma-separated primary-electron heights above THGEM 1's top surface, "
            "in the drift gap [mm] (0 = at the top copper).")
        self.dist_random.toggled.connect(lambda on: self.distances.setEnabled(not on))

        self.x_random = QCheckBox("Random (uniform over cell)")
        self.x_random.setChecked(True)
        self.x_positions = QLineEdit("0.0")
        self.x_positions.setEnabled(False)
        self.x_positions.setToolTip(
            "Comma-separated fixed x-positions in the cell [cm]; a fixed x pins y to "
            "THGEM 1's hole row, so a scan in x crosses both the hole and the wire. "
            "Random samples both x and y over the cell.")
        self.x_random.toggled.connect(lambda on: self.x_positions.setEnabled(not on))

        src_form.addRow("Energy [keV]",        self.energy_kev)
        src_form.addRow("Drift-gap height",    self.dist_random)
        src_form.addRow("  fixed height [mm]", self.distances)
        src_form.addRow("Cell position",       self.x_random)
        src_form.addRow("  fixed x [cm]",      self.x_positions)
        root_layout.addWidget(src_box)
        # ── Gas ───────────────────────────────────────────────────────────
        gas_box  = QGroupBox("Gas")
        gas_form = self._left_form_layout(gas_box)

        # — Composition rows —
        _GAS_LIST = ["ar", "co2", "cf4", "ch4", "c2h6", "n2", "he", "ne"]
        _ION_LIST  = ["ar", "co2", "cf4", "he", "ne"]  # species with IonMobility files

        self.gas1_combo = QComboBox()
        self.gas1_combo.addItems(_GAS_LIST)
        self.gas1_combo.setEditable(True)
        self.gas1_combo.setCurrentText("ar")
        self.gas1_combo.setToolTip("First gas component (Magboltz species name, lowercase)")

        self.frac1_spin = QDoubleSpinBox()
        self.frac1_spin.setRange(1.0, 99.0)
        self.frac1_spin.setSingleStep(1.0)
        self.frac1_spin.setDecimals(1)
        self.frac1_spin.setValue(70.0)
        self.frac1_spin.setSuffix(" %")

        gas1_row = QWidget()
        gas1_h   = self._left_row_layout(gas1_row)
        gas1_h.addWidget(self.gas1_combo)
        gas1_h.addWidget(self.frac1_spin)
        gas_form.addRow("Gas 1 [%]", gas1_row)

        self.gas2_combo = QComboBox()
        self.gas2_combo.addItems(_GAS_LIST)
        self.gas2_combo.setEditable(True)
        self.gas2_combo.setCurrentText("co2")
        self.gas2_combo.setToolTip("Second gas component (Magboltz species name, lowercase)")

        self.gas2_frac_lbl = QLabel("30.0 %")
        self.gas2_frac_lbl.setToolTip("Fraction of gas 2 = 100% − gas 1 fraction (auto-computed)")

        gas2_row = QWidget()
        gas2_h   = self._left_row_layout(gas2_row)
        gas2_h.addWidget(self.gas2_combo)
        gas2_h.addWidget(self.gas2_frac_lbl)
        gas_form.addRow("Gas 2 [%]", gas2_row)

        self.ion_combo = QComboBox()
        self.ion_combo.addItems(_ION_LIST)
        self.ion_combo.setCurrentText("co2")
        self.ion_combo.setToolTip(
            "Ion species for the mobility table (IonMobility_X+_X.txt).\n"
            "Available: ar, co2, cf4, he, ne.\n"
            "Should match the dominant drifting ion in the mixture."
        )
        gas_form.addRow("Ion species", self.ion_combo)

        self.temperature = self._dspin(200.0, 500.0, 1.0, 2, 293.15)
        self.pressure    = self._dspin(100.0, 3000.0, 10.0, 1, 760.0)

        self.penning = QCheckBox()
        self.penning.setChecked(True)
        self.ncoll = self._spin(1, 100, 2)
        self.ncoll.setToolTip("Magboltz collision cycles per field point (higher = more accurate)")
        self.w_value = self._dspin(10.0, 100.0, 0.5, 1, 26.0)
        self.w_value.setToolTip("Effective ionisation energy W [eV per ion pair] for primary electron count")

        self.max_electron_energy = self._dspin(100.0, 100_000.0, 100.0, 0, 2000.0)
        self.max_electron_energy.setToolTip(
            "EFINAL of the Magboltz transport table [eV].\n"
            "Also keys the cached .gas filename."
        )
        self.transport_max_energy = self._dspin(10.0, 100_000.0, 50.0, 0, 200.0)
        self.transport_max_energy.setToolTip(
            "Ceiling of the microscopic collision-rate table [eV].\n"
            "Applied after the gas table is loaded, so it does not change the\n"
            "cached .gas file. Lower values give finer energy bins; it only needs\n"
            "to exceed the energies electrons actually reach (a THGEM hole at 24 kV/cm\n"
            "peak field keeps them at a few eV). Garfield raises it automatically\n"
            "if an electron ever exceeds it."
        )
        self.n_field_pts = self._spin(5, 500, 10)
        self.n_field_pts.setToolTip(
            "Number of log-spaced E-field points for the Magboltz transport table.\n"
            "More points → smoother interpolation; fewer → faster gas generation."
        )
        self.e_field_min = self._dspin(10.0, 100_000.0, 100.0, 0, 100.0)
        self.e_field_min.setToolTip(
            "Minimum E-field in the Magboltz table [V/cm].\n"
            "100 V/cm is suitable for most TGC operating conditions."
        )
        self.e_field_max = self._dspin(10_000.0, 1_000_000.0, 10_000.0, 0, 400_000.0)
        self.e_field_max.setToolTip(
            "Maximum E-field in the Magboltz table [V/cm].\n"
            "Must exceed the largest field in the detector — the run prints it and\\n"
            "warns when the table falls short."
        )

        self.gas_file_label = QLabel()
        self.gas_file_label.setWordWrap(True)
        self.gas_file_label.setStyleSheet("font-size: 10px;")

        gas_form.addRow("Temperature [K]",     self.temperature)
        gas_form.addRow("Pressure [Torr]",     self.pressure)
        gas_form.addRow("Penning transfer",    self.penning)
        gas_form.addRow("Magboltz ncoll",      self.ncoll)
        gas_form.addRow("W-value [eV]",        self.w_value)
        gas_form.addRow("Max e⁻ energy [eV]",  self.max_electron_energy)
        gas_form.addRow("Transport ceiling [eV]", self.transport_max_energy)
        gas_form.addRow("Field points",        self.n_field_pts)
        gas_form.addRow("E-field min [V/cm]", self.e_field_min)
        gas_form.addRow("E-field max [V/cm]", self.e_field_max)
        gas_form.addRow("Gas file (auto)",     self.gas_file_label)
        root_layout.addWidget(gas_box)

        # Update gas file label whenever a gas or geometry parameter changes
        self.gas1_combo.currentTextChanged.connect(self._update_gas2_frac_label)
        self.frac1_spin.valueChanged.connect(self._update_gas2_frac_label)
        self.gas1_combo.currentTextChanged.connect(self._update_gas_file_label)
        self.frac1_spin.valueChanged.connect(self._update_gas_file_label)
        self.gas2_combo.currentTextChanged.connect(self._update_gas_file_label)
        self.ion_combo.currentTextChanged.connect(self._update_gas_file_label)
        self.temperature.valueChanged.connect(self._update_gas_file_label)
        self.pressure.valueChanged.connect(self._update_gas_file_label)
        self.penning.toggled.connect(self._update_gas_file_label)
        self.ncoll.valueChanged.connect(self._update_gas_file_label)
        self.max_electron_energy.valueChanged.connect(self._update_gas_file_label)
        self.n_field_pts.valueChanged.connect(self._update_gas_file_label)
        self.e_field_min.valueChanged.connect(self._update_gas_file_label)
        self.e_field_max.valueChanged.connect(self._update_gas_file_label)

        # ── Simulation ────────────────────────────────────────────────────
        sim_box  = QGroupBox("Simulation")
        sim_form = self._left_form_layout(sim_box)

        self.n_events    = self._spin(0, 100000, 1000)
        self.n_events.setSpecialValueText("0  (field only)")
        self.n_events.setToolTip(
            "Events per source point.\n"
            "0 = field only: solve the field, sample it and every read-out electrode's\n"
            "weighting field onto the grid, dump the maps and stop before any transport.\n"
            "The cheap way to check a new geometry — the field solve is the expensive part,\n"
            "and the E-Field / Weighting Field tabs are populated either way."
        )
        self.max_aval    = self._spin(1000, 10000000, 500000)
        self.time_window = self._dspin(10.0, 100000.0, 10.0, 1, 300.0)
        self.time_step   = self._dspin(0.1, 10.0, 0.1, 2, 0.5)
        self.enable_ion_drift = QCheckBox()
        self.enable_ion_drift.setChecked(False)
        self.enable_ion_drift.setToolTip(
            "Drift positive ions after each avalanche (AvalancheMC, bounded).\n"
            "Off by default: ions induce ~nothing on the anode, so the signal is\n"
            "unchanged, and ions are ~1000× slower to transport. Enable for the\n"
            "3D ion-path view or ion-backflow studies."
        )
        self.store_drift_lines = QCheckBox()
        self.store_drift_lines.setChecked(False)
        self.store_drift_lines.setToolTip(
            "Store intermediate drift-line steps for the 3D track view.\n"
            "Off: primary electron shown as straight start→end line, no avalanche paths.\n"
            "On: full curved primary + avalanche-electron trajectories, "
            "but adds ~15 % CPU time per event."
        )
        self.ion_max_step = self._dspin(0.0, 100.0, 1.0, 1, 5.0)
        self.ion_max_step.setToolTip(
            "AvalancheMC ion drift distance step [µm].\n"
            "Smaller steps resolve the early ion signal and curved paths but cost\n"
            "proportionally more CPU. 0 uses the AvalancheMC default step."
        )
        self.ion_time_window = self._dspin(1000.0, 1.0e7, 1000.0, 0, 1.0e6)
        self.ion_time_window.setToolTip(
            "Ion-drift time-window backstop [ns].\n"
            "Terminates an ion trapped at a field stagnation point so it can never\n"
            "loop indefinitely (the old DriftLineRKF had no such bound → hang/OOM).\n"
            "1 ms comfortably exceeds a full drift-gap ion transit (~0.6 ms)."
        )
        self.max_ions_drifted = self._spin(0, 10000000, 200)
        self.max_ions_drifted.setToolTip(
            "Max avalanche ions back-drifted per event (0 = all).\n"
            "Ions drift away from the anode and induce ~nothing on it, so the\n"
            "anode signal is unchanged; transporting all of them dominates the\n"
            "runtime at high gain. Keep ~200 for fast runs; raise or set 0 for\n"
            "ion-backflow studies."
        )
        self.random_seed = self._spin(0, 2147483647, 0)
        self.random_seed.setToolTip(
            "Random-number seed.\n"
            "0 = randomize each run; >0 = fixed seed for reproducible runs."
        )

        sim_form.addRow("Events",             self.n_events)
        sim_form.addRow("Max avalanche size", self.max_aval)
        sim_form.addRow("Time window [ns]",   self.time_window)
        sim_form.addRow("Time step [ns]",     self.time_step)
        sim_form.addRow("Ion transport",      self.enable_ion_drift)
        sim_form.addRow("Store drift lines",  self.store_drift_lines)
        sim_form.addRow("Ion max step [µm]",  self.ion_max_step)
        sim_form.addRow("Ion time window [ns]", self.ion_time_window)
        sim_form.addRow("Max ions drifted",   self.max_ions_drifted)
        sim_form.addRow("Random seed",        self.random_seed)
        root_layout.addWidget(sim_box)

        # ── Amplifier (front-end electronics) ──────────────────────────────
        amp_box  = QGroupBox("Amplifier (front-end)")
        amp_form = self._left_form_layout(amp_box)
        self.amp_enable = QCheckBox()
        self.amp_enable.setChecked(False)
        self.amp_enable.setToolTip(
            "Pass each electrode's induced current through a CIVIDEC C2-TCT broadband\n"
            "transimpedance amplifier to get a shaped output voltage [mV]. The\n"
            "Waveforms tab then offers an 'Amplifier' display mode.")
        self.amp_gain      = self._dspin(0.0, 80.0, 1.0, 1, 40.0)
        self.amp_gain.setToolTip("Voltage gain [dB] (40 dB = ×100).")
        self.amp_zin       = self._dspin(1.0, 10000.0, 10.0, 1, 50.0)
        self.amp_zin.setToolTip("Input impedance [Ω] (transimpedance I→V scale).")
        self.amp_bw_high   = self._dspin(1e6, 1e11, 1e8, 0, 2.0e9)
        self.amp_bw_high.setToolTip("Upper −3 dB bandwidth [Hz] → intrinsic low-pass.")
        self.amp_sample_ns = self._dspin(0.0, 100.0, 0.5, 2, 0.0)
        self.amp_sample_ns.setToolTip("Acquisition aperture / boxcar average [ns] (0 = off).")
        amp_form.addRow("Enable",               self.amp_enable)
        amp_form.addRow("Gain [dB]",            self.amp_gain)
        amp_form.addRow("Input impedance [Ω]",  self.amp_zin)
        amp_form.addRow("Bandwidth high [Hz]",  self.amp_bw_high)
        amp_form.addRow("Output sample [ns]",   self.amp_sample_ns)
        root_layout.addWidget(amp_box)

        # ── Output ────────────────────────────────────────────────────────
        out_box  = QGroupBox("Output")
        out_form = self._left_form_layout(out_box)

        out_row = QWidget()
        out_h   = self._left_row_layout(out_row)
        self.out_dir = QLineEdit("results")
        self.out_dir.setToolTip("Output base directory (relative paths resolve from projects/double_THGEM/)")
        btn_out = QPushButton("…")
        btn_out.setFixedWidth(28)
        btn_out.clicked.connect(self._browse_out_dir)
        out_h.addWidget(self.out_dir)
        out_h.addWidget(btn_out)

        out_form.addRow("Directory", out_row)

        self.run_name = QLineEdit()
        self.run_name.setPlaceholderText("auto  (date + voltage + events)")
        self.run_name.setToolTip(
            "Optional label for the run subfolder.\n"
            "Leave blank: yymmdd_hh-mm__VφV__nη  (auto)\n"
            "Filled:      yymmdd_hh-mm__<your label>")
        out_form.addRow("Run name", self.run_name)

        root_layout.addWidget(out_box)

        root_layout.addStretch()
        self.setWidget(container)

        self._wire_widgets_connect()
        self._update_gas2_frac_label()
        self._update_gas_file_label()
        self._on_plate2_same_toggled(self.plate2_same.isChecked())
        self._on_anode_toggled(self.anode_enabled.isChecked())
        self._update_derived_voltages()
        self._update_wire_pitch_label()

    # ── signal wiring ────────────────────────────────────────────────────

    def _wire_widgets_connect(self):
        """Connect everything that feeds a live derived readout."""
        for w in (self.drift_gap, self.transfer_gap, self.induction_gap,
                  self.e_drift, self.delta_v1, self.e_transfer,
                  self.delta_v2, self.e_induction):
            w.valueChanged.connect(self._update_derived_voltages)
        self.anode_enabled.toggled.connect(self._on_anode_toggled)
        for w in (self.hole_pitch, self.holes_per_wire):
            w.valueChanged.connect(self._update_wire_pitch_label)

    def _on_plate2_same_toggled(self, on: bool):
        """Grey out THGEM 2's shape widgets and mirror plate 1 while ticked."""
        for w in (self.plate2.hole_diameter, self.plate2.plate_thickness,
                  self.plate2.copper_thickness, self.plate2.rim_um,
                  self.plate2.dielectric):
            w.setEnabled(not on)
        if on:
            self.plate2.copy_from(self.plate1)

    def _sync_plate2(self):
        if self.plate2_same.isChecked():
            self.plate2.copy_from(self.plate1)

    def _on_anode_toggled(self, on: bool):
        # Without an anode there is no induction gap and no induction field, and
        # THGEM 2's bottom copper becomes the reference and the readout.
        self.induction_gap.setEnabled(on)
        self.e_induction.setEnabled(on)
        self.readout_checks["anode"].setEnabled(on)
        if not on and self.readout_checks["anode"].isChecked():
            self.readout_checks["anode"].setChecked(False)
            self.readout_checks["thgem2_bottom"].setChecked(True)
        self._update_derived_voltages()

    def _update_wire_pitch_label(self):
        pitch = self.hole_pitch.value() * self.holes_per_wire.value()
        self.wire_pitch_label.setText(f"{pitch:.0f} μm  ({self.holes_per_wire.value()} hole(s) per wire)")

    # ── widget factories ─────────────────────────────────────────────────

    @staticmethod
    def _dspin(lo: float, hi: float, step: float, dec: int, val: float) -> QDoubleSpinBox:
        w = QDoubleSpinBox()
        w.setRange(lo, hi)
        w.setSingleStep(step)
        w.setDecimals(dec)
        w.setValue(val)
        return w

    @staticmethod
    def _spin(lo: int, hi: int, val: int) -> QSpinBox:
        w = QSpinBox()
        w.setRange(lo, hi)
        w.setValue(val)
        return w

    @staticmethod
    def _left_form_layout(parent: QWidget) -> QFormLayout:
        form = QFormLayout(parent)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.setFormAlignment(Qt.AlignLeft | Qt.AlignTop)
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        return form

    @staticmethod
    def _left_row_layout(parent: QWidget) -> QHBoxLayout:
        layout = QHBoxLayout(parent)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        return layout

    # ── gas file label ───────────────────────────────────────────────────

    def _update_gas2_frac_label(self):
        """Keep the gas-2 fraction label in sync with gas-1 fraction spinner."""
        self.gas2_frac_lbl.setText(f"{100.0 - self.frac1_spin.value():.1f} %")

    def _update_gas_file_label(self):
        gas = {
            "gas1":                   self.gas1_combo.currentText().strip().lower(),
            "gas1_fraction_pct":      self.frac1_spin.value(),
            "gas2":                   self.gas2_combo.currentText().strip().lower(),
            "temperature_K":          self.temperature.value(),
            "pressure_Torr":          self.pressure.value(),
            "enable_penning":         self.penning.isChecked(),
            "n_magboltz_collisions":  self.ncoll.value(),
            "max_electron_energy_eV": self.max_electron_energy.value(),
            "n_field_points":         self.n_field_pts.value(),
            "e_field_min_vcm":        self.e_field_min.value(),
            "e_field_max_vcm":        self.e_field_max.value(),
        }
        name = derive_gas_filename(gas)
        exists = (GAS_DIR / name).exists()
        status = "✓ exists" if exists else "will be generated"
        self.gas_file_label.setText(f"gas/{name}\n[{status}]")

    def _update_derived_voltages(self):
        """Show the electrode potentials derived from the physics fields.

        Mirrors DthgemDetector::ComputeGeom in dthgem_sim.cc: the bottom-most electrode
        is the 0 V reference and electrons drift −z toward it.  Keep the two in
        step — this label is the quickest check that a config means what you think.
        """
        anode_on   = self.anode_enabled.isChecked()
        d_ind_cm   = (self.induction_gap.value() * 0.1) if anode_on else 0.0
        d_tr_cm    = self.transfer_gap.value() * 0.1
        d_drift_cm = self.drift_gap.value() * 0.1
        e_ind_vcm   = self.e_induction.value() * 1000.0
        e_tr_vcm    = self.e_transfer.value() * 1000.0
        e_drift_vcm = self.e_drift.value() * 1000.0

        v_anode = 0.0
        v_2bot  = (v_anode - e_ind_vcm * d_ind_cm) if anode_on else 0.0
        v_2top  = v_2bot - self.delta_v2.value()
        v_1bot  = v_2top - e_tr_vcm * d_tr_cm
        v_1top  = v_1bot - self.delta_v1.value()
        v_wire  = v_1top - e_drift_vcm * d_drift_cm

        txt = (f"wire {v_wire:.0f} · 1top {v_1top:.0f} · 1bot {v_1bot:.0f} · "
               f"2top {v_2top:.0f} · 2bot {v_2bot:.0f}")
        txt += f" · anode {v_anode:.0f} V" if anode_on else " V  (2bot = reference)"
        self.derived_v_label.setText(txt)

    def _browse_out_dir(self):
        path = QFileDialog.getExistingDirectory(self, "Select output directory")
        if path:
            self.out_dir.setText(path)

    # ── serialisation ─────────────────────────────────────────────────────

    def selected_electrodes(self) -> list:
        """Ticked readout electrodes, in physical stack order."""
        anode_on = self.anode_enabled.isChecked()
        return [e for e in ELECTRODE_IDS
                if self.readout_checks[e].isChecked() and (anode_on or e != "anode")]

    def to_config_dict(self) -> dict:
        """Assemble widget values into a config dict suitable for JSON dump."""
        if self.dist_random.isChecked():
            dists = None  # → JSON null → C++ random per-event
        else:
            raw = self.distances.text().strip()
            try:
                dists = [float(x.strip()) for x in raw.split(",") if x.strip()]
            except ValueError:
                dists = [1.0]

        if self.x_random.isChecked():
            x_positions = None
        else:
            raw_x = self.x_positions.text().strip()
            try:
                x_positions = [float(v.strip()) for v in raw_x.split(",") if v.strip()]
            except ValueError:
                x_positions = [0.0]

        electrodes = self.selected_electrodes()
        if not electrodes:
            # dthgem_sim rejects an empty list; fall back to what it would have
            # chosen itself rather than failing the run.
            electrodes = ["anode"] if self.anode_enabled.isChecked() else ["thgem2_bottom"]

        return {
            "geometry": {
                "hole_pitch_um":          self.hole_pitch.value(),
                "wire_diameter_um":       self.wire_diameter.value(),
                "holes_per_wire":         self.holes_per_wire.value(),
                "wire_between_holes":     self.wire_between_holes.isChecked(),
                "drift_gap_mm":           self.drift_gap.value(),
                "transfer_gap_mm":        self.transfer_gap.value(),
                "induction_gap_mm":       self.induction_gap.value(),
                "anode_enabled":          self.anode_enabled.isChecked(),
                "thgem1":                 self.plate1.to_dict(),
                "thgem2":                 self.plate2.to_dict(),
                "target_element_size_um": self.target_element.value(),
                "min_elements":           self.min_elements.value(),
                "max_elements":           self.max_elements.value(),
                "periodic_copies":        self.periodic_copies.value(),
                "hole_sectors":           self.hole_sectors.value(),
                "grid_nx":                self.grid_nx.value(),
                "grid_ny":                self.grid_ny.value(),
                "grid_nz":                self.grid_nz.value(),
            },
            "fields": {
                "e_drift_kvcm":     self.e_drift.value(),
                "delta_v_thgem1_V": self.delta_v1.value(),
                "e_transfer_kvcm":  self.e_transfer.value(),
                "delta_v_thgem2_V": self.delta_v2.value(),
                "e_induction_kvcm": self.e_induction.value(),
            },
            "readout": {
                "electrodes": electrodes,
            },
            "source": {
                "energy_keV":          self.energy_kev.value(),
                "source_distances_mm": dists,
                "x_positions_cm":      x_positions,
            },
            "gas": {
                "gas1":                   self.gas1_combo.currentText().strip().lower(),
                "gas1_fraction_pct":      self.frac1_spin.value(),
                "gas2":                   self.gas2_combo.currentText().strip().lower(),
                "ion_species":            self.ion_combo.currentText().strip().lower(),
                "temperature_K":          self.temperature.value(),
                "pressure_Torr":          self.pressure.value(),
                "enable_penning":         self.penning.isChecked(),
                "n_magboltz_collisions":  self.ncoll.value(),
                "w_value_eV":             self.w_value.value(),
                "max_electron_energy_eV": self.max_electron_energy.value(),
                "transport_max_energy_eV": self.transport_max_energy.value(),
                "n_field_points":         self.n_field_pts.value(),
                "e_field_min_vcm":        self.e_field_min.value(),
                "e_field_max_vcm":        self.e_field_max.value(),
            },
            "simulation": {
                "n_events":           self.n_events.value(),
                "max_avalanche_size": self.max_aval.value(),
                "time_window_ns":     self.time_window.value(),
                "time_step_ns":       self.time_step.value(),
                "enable_ion_drift":   self.enable_ion_drift.isChecked(),
                "store_drift_lines":  self.store_drift_lines.isChecked(),
                "ion_max_step_um":    self.ion_max_step.value(),
                "ion_time_window_ns": self.ion_time_window.value(),
                "max_ions_drifted":   self.max_ions_drifted.value(),
                "random_seed":        self.random_seed.value(),
            },
            "amplifier": {
                "enable":              self.amp_enable.isChecked(),
                "gain_db":             self.amp_gain.value(),
                "input_impedance_ohm": self.amp_zin.value(),
                "bandwidth_high_hz":   self.amp_bw_high.value(),
                "output_sample_ns":    self.amp_sample_ns.value(),
            },
        }

    def load_from_dict(self, d: dict):
        """Populate all widgets from a config dict (e.g. loaded from JSON)."""
        g = d.get("geometry", {})
        self.hole_pitch.setValue(     g.get("hole_pitch_um", 800.0))
        self.wire_diameter.setValue(  g.get("wire_diameter_um", 50.0))
        self.holes_per_wire.setValue(int(g.get("holes_per_wire", 1)))
        self.wire_between_holes.setChecked(bool(g.get("wire_between_holes", False)))
        self.drift_gap.setValue(      g.get("drift_gap_mm", 3.0))
        self.transfer_gap.setValue(   g.get("transfer_gap_mm", 2.0))
        self.induction_gap.setValue(  g.get("induction_gap_mm", 2.0))
        self.anode_enabled.setChecked(bool(g.get("anode_enabled", True)))

        p1 = g.get("thgem1", {})
        p2 = g.get("thgem2", {})
        self.plate1.load(p1, {})
        # An absent or partial "thgem2" inherits plate 1, exactly as dthgem_sim does.
        self.plate2.load(p2, p1)
        same = all(p2.get(k, p1.get(k)) == p1.get(k)
                   for k in ("hole_diameter_um", "plate_thickness_um",
                             "copper_thickness_um", "rim_um", "dielectric_material"))
        self.plate2_same.setChecked(same)

        self.target_element.setValue( g.get("target_element_size_um", 120.0))
        self.min_elements.setValue(   int(g.get("min_elements", 2)))
        self.max_elements.setValue(   int(g.get("max_elements", 4)))
        self.periodic_copies.setValue(int(g.get("periodic_copies", 9)))
        self.hole_sectors.setValue(   int(g.get("hole_sectors", 4)))
        self.grid_nx.setValue(        int(g.get("grid_nx", 41)))
        self.grid_ny.setValue(        int(g.get("grid_ny", 41)))
        self.grid_nz.setValue(        int(g.get("grid_nz", 221)))

        fl = d.get("fields", {})
        self.e_drift.setValue(    fl.get("e_drift_kvcm", 0.5))
        self.delta_v1.setValue(   fl.get("delta_v_thgem1_V", 1200.0))
        self.e_transfer.setValue( fl.get("e_transfer_kvcm", 1.0))
        self.delta_v2.setValue(   fl.get("delta_v_thgem2_V", 1200.0))
        self.e_induction.setValue(fl.get("e_induction_kvcm", 2.0))

        ro = (d.get("readout") or {}).get("electrodes")
        if ro is None:
            # Same fallback dthgem_sim applies to a null list.
            ro = ["anode"] if self.anode_enabled.isChecked() else ["thgem2_bottom"]
        for eid, cb in self.readout_checks.items():
            cb.setChecked(eid in ro)

        s = d.get("source", {})
        self.energy_kev.setValue(s.get("energy_keV", 5.9))
        dists = s.get("source_distances_mm", [1.0])
        if dists is None:
            self.dist_random.setChecked(True)
        else:
            self.dist_random.setChecked(False)
            self.distances.setText(",".join(str(v) for v in dists))
        x_positions = s.get("x_positions_cm", None)
        if x_positions is None:
            self.x_random.setChecked(True)
        else:
            self.x_random.setChecked(False)
            self.x_positions.setText(",".join(str(v) for v in x_positions))

        gas = d.get("gas", {})
        self.gas1_combo.setCurrentText(gas.get("gas1", "ar"))
        self.frac1_spin.setValue(       gas.get("gas1_fraction_pct", 70.0))
        self.gas2_combo.setCurrentText(gas.get("gas2", "co2"))
        self.ion_combo.setCurrentText( gas.get("ion_species", "co2"))
        self._update_gas2_frac_label()
        self.temperature.setValue(gas.get("temperature_K", 293.15))
        self.pressure.setValue(   gas.get("pressure_Torr", 760.0))
        self.penning.setChecked(  gas.get("enable_penning", True))
        self.ncoll.setValue(      gas.get("n_magboltz_collisions", 2))
        self.w_value.setValue(    gas.get("w_value_eV", 26.0))
        self.max_electron_energy.setValue(gas.get("max_electron_energy_eV", 2000.0))
        self.transport_max_energy.setValue(gas.get("transport_max_energy_eV", 200.0))
        self.n_field_pts.setValue(        gas.get("n_field_points", 10))
        self.e_field_min.setValue(        gas.get("e_field_min_vcm", 100.0))
        self.e_field_max.setValue(        gas.get("e_field_max_vcm", 400_000.0))

        sim = d.get("simulation", {})
        self.n_events.setValue(        sim.get("n_events", 10))
        self.max_aval.setValue(        sim.get("max_avalanche_size", 200000))
        self.time_window.setValue(     sim.get("time_window_ns", 1200.0))
        self.time_step.setValue(       sim.get("time_step_ns", 1.0))
        self.enable_ion_drift.setChecked(sim.get("enable_ion_drift", False))
        self.store_drift_lines.setChecked(sim.get("store_drift_lines", True))
        self.ion_max_step.setValue(      sim.get("ion_max_step_um", 5.0))
        self.ion_time_window.setValue(   sim.get("ion_time_window_ns", 1.0e6))
        self.max_ions_drifted.setValue(  int(sim.get("max_ions_drifted", 200)))
        self.random_seed.setValue(       int(sim.get("random_seed", 0)))

        amp = d.get("amplifier", {})
        self.amp_enable.setChecked(bool(amp.get("enable", False)))
        self.amp_gain.setValue(      amp.get("gain_db", 40.0))
        self.amp_zin.setValue(       amp.get("input_impedance_ohm", 50.0))
        self.amp_bw_high.setValue(   amp.get("bandwidth_high_hz", 2.0e9))
        self.amp_sample_ns.setValue( amp.get("output_sample_ns", 0.0))

        self._on_anode_toggled(self.anode_enabled.isChecked())
        self._update_derived_voltages()
        self._update_wire_pitch_label()
        self._update_gas_file_label()


# ---------------------------------------------------------------------------
# 3D wireframe drawing kit (shared by the Geometry and 3D Tracks tabs)
# ---------------------------------------------------------------------------

_GEO_OBJECT_BUDGET = 4000

# (note, cylinder facets, wire facets, tiling scale) — the first rung whose
# projected primitive count fits the budget wins.  Ordered so the least
# noticeable degradation comes first.
_GEO_REDUCTION_LADDER = [
    ("",                             12, 8, 1.00),
    ("wire facets 8 #rightarrow 6",  12, 6, 1.00),
    ("facets 12/8 #rightarrow 8/4",   8, 4, 1.00),
    ("facets, tiling #times3/4",      8, 4, 0.75),
    ("facets, tiling #times1/2",      6, 4, 0.50),
    ("facets, tiling #times1/3",      6, 4, 0.33),
    ("wires as centre-lines",         6, 1, 0.33),
    ("solved cell only",              6, 1, 0.00),
]


class _BudgetExceeded(Exception):
    """Raised by _GeoView when a draw pass runs past its primitive budget."""


class _GeoView:
    """The detector stack as a TPolyLine3D wireframe in a TH3F-framed 3D pad.

    This holds what used to be captured by closure inside _update_track_plot:
    the visible cube, the periodic-cell dimensions, the tiling count and the
    keep-alive list — plus, new here, an optional cut plane.

    Making the cube explicit is not only tidier, it removes a real bug: the
    closures read the view centre from locals named px/py/pz, which
    _update_track_plot later rebinds to the primary track's coordinate arrays.

    Cut convention: `cut_axis` in {None, "x", "y", "z"} and the kept half-space
    is ``cut_keep * (coord - cut_pos) >= 0``, so cut_keep = -1 keeps the low
    side.  Three behaviours, by feature type:
      * truncate  — anything with an interval extent along the cut axis
      * arc-restrict — round cross-sections cut transversely (closed form)
      * cull      — zero-thickness features on the hidden side
    It is a display filter over wireframe outlines: no CSG, no capped faces and
    no hidden-line removal (ROOT's TPolyLine3D painter does not depth-sort, so
    the far half of what survives still overdraws the near half).

    Every primitive must be appended to `objects`: ROOT does not own a
    TPolyLine3D drawn with "SAME", so anything not referenced from Python is
    garbage-collected straight back out of the canvas.
    """

    __slots__ = ("R", "objects", "cx", "cy", "cz", "hr", "cell_x", "cell_y",
                 "pitch", "n_holes", "cut_axis", "cut_pos", "cut_keep",
                 "s_cyl", "s_wire", "budget", "n_obj")

    def __init__(self, root, objects, centre, hr, cell_x, cell_y, pitch,
                 n_holes=1, cut_axis=None, cut_pos=0.0, cut_keep=-1,
                 s_cyl=12, s_wire=8, budget=0):
        self.R = root
        self.objects = objects
        self.cx, self.cy, self.cz = (float(c) for c in centre)
        self.hr       = float(hr)
        self.cell_x   = float(cell_x)
        self.cell_y   = float(cell_y)
        self.pitch    = float(pitch)
        self.n_holes  = max(1, int(n_holes))
        self.cut_axis = cut_axis if cut_axis in ("x", "y", "z") else None
        self.cut_pos  = float(cut_pos)
        self.cut_keep = 1 if cut_keep > 0 else -1
        self.s_cyl    = max(3, int(s_cyl))
        self.s_wire   = max(1, int(s_wire))
        self.budget   = int(budget)      # 0 = unlimited (the 3D Tracks tab)
        self.n_obj    = 0

    # ── bookkeeping ──────────────────────────────────────────────────────
    def tile_range(self):
        """Display-copy indices, centred on the solved cell."""
        half = self.n_holes // 2
        return range(-half, self.n_holes - half)

    def _add(self, obj):
        obj.Draw("SAME")
        self.objects.append(obj)
        self.n_obj += 1
        # 1.25x, not 1.0: the estimator is meant to have already picked a rung
        # that fits, so this only catches an estimator miss — and it should
        # leave a labelled partial picture rather than trip on a rounding error.
        if self.budget and self.n_obj > 1.25 * self.budget:
            raise _BudgetExceeded(f"{self.n_obj} primitives")

    def _line(self, xs, ys, zs, color, width=1, alpha=1.0, style=1):
        ln = self.R.TPolyLine3D(len(xs), np.asarray(xs, "f4"),
                                np.asarray(ys, "f4"), np.asarray(zs, "f4"))
        if alpha < 1.0:
            ln.SetLineColorAlpha(color, alpha)
        else:
            ln.SetLineColor(color)
        ln.SetLineWidth(width)
        ln.SetLineStyle(style)
        self._add(ln)

    # ── cut-plane primitives ─────────────────────────────────────────────
    @staticmethod
    def _arc(c_a, c_b, r, n_a, n_b, p, keep):
        """Angular range of circle (c_a, c_b, r) kept by keep*(n.x - p) >= 0.

        On the circle the half-plane test is c0 + r*cos(t - phi) >= p with
        c0 = n.c and phi = atan2(n_b, n_a), so the kept set is a single arc.
        Returns (t0, t1) with t1 > t0, (0, 2pi) if the whole circle survives,
        or None if none of it does.
        """
        if r <= 0.:
            return None
        c0  = n_a * c_a + n_b * c_b
        phi = math.atan2(n_b, n_a)
        u   = (p - c0) / r                    # cos(t - phi) >= u keeps the + side
        if keep > 0:
            if u <= -1.0:
                return (0.0, 2.0 * math.pi)
            if u >= 1.0:
                return None
            t = math.acos(u)
            return (phi - t, phi + t)
        if u >= 1.0:
            return (0.0, 2.0 * math.pi)
        if u <= -1.0:
            return None
        t = math.acos(u)
        return (phi + t, phi + 2.0 * math.pi - t)

    def _span(self, lo, hi, axis):
        """Truncate the interval [lo, hi] along `axis` to the kept half-space."""
        if self.cut_axis != axis:
            return (lo, hi)
        if self.cut_keep > 0:
            lo = max(lo, self.cut_pos)
        else:
            hi = min(hi, self.cut_pos)
        return (lo, hi) if hi > lo else None

    def visible(self, x, y, z):
        """Is this point on the kept side of the cut plane?"""
        if self.cut_axis is None:
            return True
        c = x if self.cut_axis == "x" else (y if self.cut_axis == "y" else z)
        return self.cut_keep * (c - self.cut_pos) >= 0.0

    def _ring_arc(self, cx0, cy0, r):
        """Kept angular range of a z-axis circle under an x or y cut."""
        if self.cut_axis == "x":
            return self._arc(cx0, cy0, r, 1.0, 0.0, self.cut_pos, self.cut_keep)
        if self.cut_axis == "y":
            return self._arc(cx0, cy0, r, 0.0, 1.0, self.cut_pos, self.cut_keep)
        return (0.0, 2.0 * math.pi)

    # ── tracks ───────────────────────────────────────────────────────────
    def pl3(self, xs, ys, zs, color, width=1, alpha=1.0):
        self._line(xs, ys, zs, color, width, alpha)

    def clip_track(self, xs, ys, zs):
        """Contiguous sub-segments inside the visible cube and, with a cut
        active, on its kept side.  Point-mask only — no exact boundary
        intersection — but it keeps ROOT from projecting far outside the frame.
        """
        hr = self.hr
        mask = ((xs >= self.cx - hr) & (xs <= self.cx + hr) &
                (ys >= self.cy - hr) & (ys <= self.cy + hr) &
                (zs >= self.cz - hr) & (zs <= self.cz + hr))
        if self.cut_axis is not None:
            c = {"x": xs, "y": ys, "z": zs}[self.cut_axis]
            mask = mask & (self.cut_keep * (c - self.cut_pos) >= 0.0)
        segs, i, n = [], 0, len(xs)
        while i < n:
            if mask[i]:
                j = i + 1
                while j < n and mask[j]:
                    j += 1
                if j - i >= 2:
                    segs.append((xs[i:j], ys[i:j], zs[i:j]))
                i = j
            else:
                i += 1
        return segs

    # ── geometry ─────────────────────────────────────────────────────────
    def draw_plane_z(self, z, color, width=2, style=1, alpha=1.0):
        """Rectangle in x-y at constant z, clipped to the view and the cut.

        A plane has no thickness, so a z-cut can only cull it; x and y cuts
        clip one bound exactly.
        """
        if z is None or not (self.cz - self.hr <= z <= self.cz + self.hr):
            return
        if self.cut_axis == "z" and not self.visible(0.0, 0.0, z):
            return
        xr = self._span(self.cx - self.hr, self.cx + self.hr, "x")
        yr = self._span(self.cy - self.hr, self.cy + self.hr, "y")
        if xr is None or yr is None:
            return
        x0, x1 = xr
        y0, y1 = yr
        self._line([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0],
                   [z] * 5, color, width, alpha, style)

    def draw_cylinder(self, cx0, cy0, z0, z1, r_cm, color, alpha=1.0,
                      n_sides=None, style=1):
        """Wireframe cylinder (a hole or aperture) between z0 and z1.

        A z-cut truncates the span; an x or y cut restricts the rings to one
        arc.  Facet density is held constant per unit angle, so a 30-degree
        sliver is not drawn with a full ring's worth of lines, and both arc-end
        longitudinals are always drawn so a section reads as a cut rather than
        as a thinner tube.
        """
        span = self._span(min(z0, z1), max(z0, z1), "z")
        if span is None:
            return
        z0, z1 = span
        rng = self._ring_arc(cx0, cy0, r_cm)
        if rng is None:
            return
        t0, t1 = rng
        full = (t1 - t0) >= 2.0 * math.pi - 1e-9
        # n_sides carries the polygon order neBEM actually meshed, but it is
        # still capped by the reduction ladder's facet budget: a degraded draw
        # is allowed to be coarser than the solved polygon, and says so.
        n    = self.s_cyl if n_sides is None else min(max(3, int(n_sides)), self.s_cyl)
        na   = max(2, int(round(n * (t1 - t0) / (2.0 * math.pi))))
        ang  = np.linspace(t0, t1, na + 1)
        xs   = cx0 + r_cm * np.cos(ang)
        ys   = cy0 + r_cm * np.sin(ang)
        for zc in (z0, z1):                       # end rings / cut caps
            self._line(xs, ys, np.full(ang.size, zc), color, 1, alpha, style)
        idx = set(range(0, na, 2))                # every other longitudinal
        if not full:
            idx |= {0, na}                        # ... plus both cut edges
        for i in sorted(idx):
            self._line([xs[i], xs[i]], [ys[i], ys[i]], [z0, z1],
                       color, 1, alpha, style)

    def draw_wire(self, axis, c_a, c_b, rad, color, alpha=1.0,
                  n_sides=None, style=1):
        """Wire of radius `rad` running along `axis` ("x" or "y") across the view.

        (c_a, c_b) is the axis position in the cross-section plane: (x, z) for a
        wire along y, (y, z) for one along x.  A cut along the wire's own axis
        shortens it; a cut in its cross-section plane arc-restricts the facets.
        """
        if axis == "y":
            lo, hi = self.cy - self.hr, self.cy + self.hr
            n_ab = ((1.0, 0.0) if self.cut_axis == "x" else
                    (0.0, 1.0) if self.cut_axis == "z" else (0.0, 0.0))
        else:
            lo, hi = self.cx - self.hr, self.cx + self.hr
            n_ab = ((1.0, 0.0) if self.cut_axis == "y" else
                    (0.0, 1.0) if self.cut_axis == "z" else (0.0, 0.0))
        span = self._span(lo, hi, axis)
        if span is None:
            return                                  # the cut removed the wire
        lo, hi = span
        if n_ab == (0.0, 0.0):
            t0, t1 = 0.0, 2.0 * math.pi
        else:
            rng = self._arc(c_a, c_b, rad, n_ab[0], n_ab[1],
                            self.cut_pos, self.cut_keep)
            if rng is None:
                return
            t0, t1 = rng
        n    = self.s_wire if n_sides is None else max(1, int(n_sides))
        full = (t1 - t0) >= 2.0 * math.pi - 1e-9
        if n <= 1:
            # Degraded rung of the reduction ladder: a bare centre-line.
            pts = [(c_a, c_b)]
        else:
            na  = max(1, int(round(n * (t1 - t0) / (2.0 * math.pi))))
            ang = (np.linspace(t0, t1, na, endpoint=False) if full
                   else np.linspace(t0, t1, max(2, na + 1)))
            pts = [(c_a + rad * math.cos(t), c_b + rad * math.sin(t)) for t in ang]
        for a, b in pts:
            if axis == "y":
                self._line([a, a], [lo, hi], [b, b], color, 1, alpha, style)
            else:
                self._line([lo, hi], [a, a], [b, b], color, 1, alpha, style)

    def draw_wire_y(self, cx0, zc, rad, color, alpha=1.0, n_sides=None):
        self.draw_wire("y", cx0, zc, rad, color, alpha, n_sides)

    def draw_wire_x(self, cy0, zc, rad, color, alpha=1.0, n_sides=None):
        self.draw_wire("x", cy0, zc, rad, color, alpha, n_sides)

    def draw_plate(self, pg, hole_xs, color, split=False,
                   col_cu_top=None, col_cu_bot=None):
        """The THGEM: its two copper faces plus a block of hole barrels.

        split=False draws one barrel at the dielectric hole radius, which is
        what the 3D Tracks tab has always done.  split=True draws the three
        real z-segments — copper at r_cu_cm above and below, dielectric bore at
        r_hole_cm between — so an etched rim (100 um in the shipped default) is
        visible instead of being averaged away.
        """
        z_t, z_b = pg.get("z_top_cu_top_cm"), pg.get("z_bot_cu_bot_cm")
        if z_t is None or z_b is None:
            return
        r_h  = pg.get("r_hole_cm", 0.02)
        r_cu = pg.get("r_cu_cm", r_h)
        zc   = pg.get("z_cen_cm", 0.5 * (z_t + z_b))
        zdh  = pg.get("z_diel_half_cm", 0.0)
        # SolidHole meshes a 4(n-1)-gon, so draw the polygon that was solved.
        ns   = 4 * (max(2, int(pg.get("sectors", 4))) - 1)
        ct   = color if col_cu_top is None else col_cu_top
        cb   = color if col_cu_bot is None else col_cu_bot
        self.draw_plane_z(z_t, ct, 1)
        self.draw_plane_z(z_b, cb, 1)
        if not (self.cz - self.hr <= z_t and z_b <= self.cz + self.hr):
            return
        for i in self.tile_range():
            for xh in hole_xs:
                x0 = xh + i * self.cell_x
                for j in self.tile_range():
                    y0 = j * self.pitch
                    if split and zdh > 0.0:
                        self.draw_cylinder(x0, y0, zc + zdh, z_t, r_cu, ct, 0.55, ns)
                        self.draw_cylinder(x0, y0, zc - zdh, zc + zdh, r_h, color, 0.55, ns)
                        self.draw_cylinder(x0, y0, z_b, zc - zdh, r_cu, cb, 0.55, ns)
                    else:
                        self.draw_cylinder(x0, y0, z_b, z_t, r_h, color, 0.55, ns)

    def draw_cell_box(self, z0, z1, color, width=3, style=1):
        """The neBEM unit cell: cell_x x cell_y, z_min -> z_max.

        This is the volume that was actually solved; everything else on screen
        is a periodic display copy of it.
        """
        hx, hy = 0.5 * self.cell_x, 0.5 * self.cell_y
        xr = self._span(-hx, hx, "x")
        yr = self._span(-hy, hy, "y")
        zr = self._span(min(z0, z1), max(z0, z1), "z")
        if xr is None or yr is None or zr is None:
            return
        x0, x1 = xr
        y0, y1 = yr
        z0, z1 = zr
        for z in (z0, z1):
            self._line([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0],
                       [z] * 5, color, width, style=style)
        for xc, yc in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
            self._line([xc, xc], [yc, yc], [z0, z1], color, width, style=style)

    def draw_copy_footprints(self, z0, z1, color, style=3, width=1):
        """Footprints of the tiled display copies at the two z faces.

        Thin, dotted and footprint-only against the solved cell's solid, heavy,
        full box — three cues at once, so no rotation makes them confusable.
        """
        hx, hy = 0.5 * self.cell_x, 0.5 * self.cell_y
        zr = self._span(min(z0, z1), max(z0, z1), "z")
        if zr is None:
            return
        for i in self.tile_range():
            for j in self.tile_range():
                if i == 0 and j == 0:
                    continue
                xr = self._span(i * self.cell_x - hx, i * self.cell_x + hx, "x")
                yr = self._span(j * self.cell_y - hy, j * self.cell_y + hy, "y")
                if xr is None or yr is None:
                    continue
                x0, x1 = xr
                y0, y1 = yr
                for z in zr:
                    self._line([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0],
                               [z] * 5, color, width, style=style)

    def draw_cut_plane(self, color, style=7):
        """Dashed outline of the cut plane itself, as a datum for the section."""
        if self.cut_axis is None:
            return
        hr, p = self.hr, self.cut_pos
        a0, a1 = self.cx - hr, self.cx + hr
        b0, b1 = self.cy - hr, self.cy + hr
        c0, c1 = self.cz - hr, self.cz + hr
        if self.cut_axis == "x":
            self._line([p] * 5, [b0, b1, b1, b0, b0], [c0, c0, c1, c1, c0],
                       color, 1, 1.0, style)
        elif self.cut_axis == "y":
            self._line([a0, a1, a1, a0, a0], [p] * 5, [c0, c0, c1, c1, c0],
                       color, 1, 1.0, style)
        else:
            self._line([a0, a1, a1, a0, a0], [b0, b0, b1, b1, b0], [p] * 5,
                       color, 1, 1.0, style)

    # ── cost model ───────────────────────────────────────────────────────

    @staticmethod
    def estimate_objects(dv, n, s_cyl, s_wire, split_plate=True, copies=True):
        """Primitives one draw pass would emit, without drawing anything.

        Used to pick a detail rung before committing to a draw, so a large
        Cells count degrades predictably instead of hanging.  The dominant term
        is the hole barrels: two plates, each tiled n x n, each hole split into
        three z-segments when the rim is being shown.
        """
        holes = max(len(dv.get("hole_x_thgem1_cm") or [0.0]),
                    len(dv.get("hole_x_thgem2_cm") or [0.0]))
        wires = len(dv.get("wire_x_cm") or [0.0])

        def _per_cyl(sectors):
            # draw_cylinder emits 2 rings + every other longitudinal, at the
            # solved polygon order capped by the ladder's facet budget.
            ns = min(4 * (max(2, int(sectors)) - 1), max(3, s_cyl))
            return 2 + (ns + 1) // 2

        total = 6                                      # bounding + face planes
        total += n * wires * max(1, s_wire)            # cathode wires
        for key in ("thgem1", "thgem2"):
            pg = dv.get(key) or {}
            total += (n * holes * n * (3 if split_plate else 1)
                      * _per_cyl(pg.get("sectors", 4)))
            total += 2                                 # its two copper face planes
        if dv.get("anode_enabled", True):
            total += 1                                 # the anode plane
        # cell box: 2 z-face rectangles + 4 vertical edges; footprints: 2 per copy
        total += 6 + (n * n - 1) * 2 * bool(copies)
        return total


# ---------------------------------------------------------------------------
# Matplotlib canvas wrapper
# ---------------------------------------------------------------------------

class MplCanvas(FigureCanvasQTAgg):
    """A matplotlib Figure embedded in a Qt widget."""

    def __init__(self, nrows: int = 1, ncols: int = 1,
                 figsize: tuple | None = None, parent=None):
        self.figure = Figure(figsize=figsize or (6, 4))
        self.axes: list = []
        self.set_grid(nrows, ncols)
        super().__init__(self.figure)

    def set_grid(self, nrows: int, ncols: int):
        """Rebuild the subplot grid.

        The Plots tab shows one panel per read-out electrode plus the cascade
        diagnostics, and the electrode set is a config knob — so the grid has to
        follow the data rather than being fixed at construction.
        """
        if len(self.axes) == nrows * ncols:
            return
        self.figure.clf()
        self.axes = [self.figure.add_subplot(nrows, ncols, i + 1)
                     for i in range(nrows * ncols)]



# ---------------------------------------------------------------------------
# Results panel (right side)
# ---------------------------------------------------------------------------

class ResultsPanel(QTabWidget):
    """Results browser with summary tables, plots, waveforms, integrals, and tracks."""

    def __init__(self, parent=None):
        super().__init__(parent)

        # ── Geometry tab state ───────────────────────────────────────────
        self._geo_canvas  = None            # ROOT TCanvas for the geometry view
        self._geo_objects: list = []        # TPolyLine3D / TLatex keep-alive
        self._geo_legend_objects: list = []
        self._geo_cfg:  dict | None = None  # the whole run_config.json on display
        self._geo_geom: dict | None = None  # ... and its "derived" block
        self._geo_run_label: str = ""
        self._geo_last_run_dir: str = ""    # for the "Use last run" button
        self._geo_zoom_scale: float = 1.0
        self._geo_view_phi:   float = 32.0
        self._geo_view_theta: float = 30.0
        self._geo_pan_x = self._geo_pan_y = self._geo_pan_z = 0.0
        self._geo_n_holes:  int = 3         # NxN display copies of the solved cell
        self._geo_last_n_obj: int = 0       # geometry primitives in the last draw
        self._geo_cut_axis: str | None = None
        self._geo_cut_frac: float = 0.5     # slider position, 0..1 of the extent
        self._geo_cut_pos:  float = 0.0     # cm, derived from _geo_cut_frac
        self._geo_cut_keep: int = -1        # -1 keeps the low side
        self._geo_show_cell   = True
        self._geo_show_copies = True
        self._geo_show_labels = True


        # ── Log tab ───────────────────────────────────────────────────────
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        mono = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        mono.setPointSize(11)
        self.log.setFont(mono)
        self.addTab(self.log, "Log")

        # ── Summary tab ───────────────────────────────────────────────────
        _sum_widget = QWidget()
        _sum_vbox   = QVBoxLayout(_sum_widget)
        _sum_vbox.setContentsMargins(4, 4, 4, 4)

        _sum_btn_row = QWidget()
        _sum_btn_h   = QHBoxLayout(_sum_btn_row)
        _sum_btn_h.setContentsMargins(0, 0, 0, 0)
        self.summary_export_btn = QPushButton("Export CSV …")
        self.summary_export_btn.setEnabled(False)
        _sum_btn_h.addWidget(self.summary_export_btn)
        _sum_btn_h.addStretch()
        _sum_vbox.addWidget(_sum_btn_row)

        self.table = QTableWidget()
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        _sum_vbox.addWidget(self.table)

        self._tab_summary = self.addTab(_sum_widget, "Summary")
        self.summary_export_btn.clicked.connect(self._on_summary_export_csv)

        # ── Plots tab: 2×3 matplotlib figure ─────────────────────────────
        self.plots_canvas = MplCanvas(nrows=2, ncols=3, figsize=(11, 5))
        self.addTab(self.plots_canvas, "Plots")

        # ── Waveforms tab: ROOT TCanvas browser ──────────────────────────
        self._waveform_data: dict = {}
        # Keeps the per-canvas TPyDispatcher objects (Closed() → null the ref) alive.
        self._canvas_dispatchers: dict = {}
        self._root_canvas  = None    # ROOT TCanvas (kept alive between events)
        self._root_objects: list = []  # TGraph/TLegend objects (prevent Python GC)
        self._charge_canvas  = None   # ROOT TCanvas for charge integrals
        self._charge_objects: list = []
        self._track_data:   dict = {}  # {dist_label: {xpos_label: data_dict}}
        self._track_geom:   dict | None = None
        self._tracks_canvas  = None   # ROOT TCanvas for 3D tracks
        self._tracks_objects: list = []
        self._trk_legend_objects: list = []   # TLegend + proxy objects (prevent Python GC)
        self._trk_zoom_scale: float = 1.0   # <1 zoomed in, >1 zoomed out
        self._trk_view_phi:   float = 32.0  # TPad azimuthal angle (32° avoids Y-label inside box)
        self._trk_view_theta: float = 30.0  # TPad elevation angle (ROOT default)
        self._trk_pan_x:      float = 0.0   # cm offset of X visible centre
        self._trk_pan_y:      float = 0.0   # cm offset of Y visible centre
        self._trk_pan_z:      float = 0.0   # cm offset of Z visible centre
        self._trk_n_holes:    int   = 4     # N×N block of holes drawn in the 3D view
        self._trk_n_aval_paths: int = 50    # avalanche e⁻ drift lines drawn (0 = hide)
        self._map_n_holes:    int   = 4     # holes tiled across the E/W field maps in x
        self._efield_cache: dict | None = None   # {x, y, Ex, Ey} computed arrays
        self._efield_root_canvas  = None   # ROOT TCanvas for E-field maps
        self._efield_objects: list = []
        self._wfield_cache: dict | None = None   # {x, y, W, Wx, Wy, electrode} arrays
        self._wfield_root_canvas  = None   # ROOT TCanvas for weighting-field maps
        self._wfield_objects: list = []
        self._gas_canvas  = None   # ROOT TCanvas for Magboltz gas properties
        self._gas_objects: list = []
        self._garfield = None              # cached ROOT.Garfield once libs are loaded
        self._garfield_failed = False      # don't retry the load after a failure
        self.config_panel = None           # set by MainWindow; live readout settings
        self._amp_mode_available = False

        mode_widget = QWidget()
        mode_layout = QHBoxLayout(mode_widget)
        mode_layout.setContentsMargins(0, 0, 4, 0)
        mode_layout.setSpacing(6)
        mode_layout.addWidget(QLabel("Display:"))
        self.signal_mode_combo = QComboBox()
        self.signal_mode_combo.addItem("Amplifier", "amp")
        self.signal_mode_combo.addItem("Raw", "raw")
        self.signal_mode_combo.setToolTip(
            "Shared display mode for the Waveforms and Integrals tabs.\n"
            "Amplifier mode plots the front-end output branches when they are available;\n"
            "Raw mode shows the Garfield induced-current waveforms."
        )
        mode_layout.addWidget(self.signal_mode_combo)
        self.setCornerWidget(mode_widget, Qt.TopRightCorner)
        self._signal_mode_widget = mode_widget
        self._signal_mode_widget.hide()
        self.signal_mode_combo.currentIndexChanged.connect(self._on_signal_mode_changed)

        wave_widget = QWidget()
        wave_layout = QVBoxLayout(wave_widget)
        wave_layout.setContentsMargins(8, 6, 8, 6)
        wave_layout.setSpacing(6)

        # — selector row —
        sel_row = QWidget()
        sel_h   = QHBoxLayout(sel_row)
        sel_h.setContentsMargins(0, 0, 0, 0)
        sel_h.addWidget(QLabel("Distance:"))
        self.wave_dist_combo = QComboBox()
        sel_h.addWidget(self.wave_dist_combo)
        sel_h.addSpacing(8)
        sel_h.addWidget(QLabel("X pos:"))
        self.wave_xpos_combo = QComboBox()
        sel_h.addWidget(self.wave_xpos_combo)
        sel_h.addSpacing(16)
        sel_h.addWidget(QLabel("Event:"))
        self.wave_event_slider = QSlider(Qt.Horizontal)
        self.wave_event_slider.setMinimum(0)
        self.wave_event_slider.setMaximum(0)
        self.wave_event_slider.setSingleStep(1)
        sel_h.addWidget(self.wave_event_slider)
        self.wave_event_label = QLabel("— / —")
        self.wave_event_label.setMinimumWidth(55)
        sel_h.addWidget(self.wave_event_label)
        sel_h.addSpacing(8)
        self.wave_split_cb = QCheckBox("e⁻/ion components")
        self.wave_split_cb.setToolTip(
            "Overlay the electron and ion contributions to the induced current\n"
            "(requires a ROOT file produced with the component-split branches).")
        sel_h.addWidget(self.wave_split_cb)
        wave_layout.addWidget(sel_row)

        # — per-event info —
        info_box  = QGroupBox("Current event")
        info_form = QFormLayout(info_box)
        info_form.setVerticalSpacing(2)
        self.wave_qa_title_lbl = QLabel("Q anode [fC]:")
        self.wave_qc_title_lbl = QLabel("Q top [fC]:")
        self.wave_ratio_title_lbl = QLabel("Q ratio:")
        self.wave_qa_lbl    = QLabel("—")
        self.wave_qc_lbl    = QLabel("—")
        self.wave_ratio_lbl = QLabel("—")
        info_form.addRow(self.wave_qa_title_lbl,   self.wave_qa_lbl)
        info_form.addRow(self.wave_qc_title_lbl,   self.wave_qc_lbl)
        info_form.addRow(self.wave_ratio_title_lbl, self.wave_ratio_lbl)
        wave_layout.addWidget(info_box)

        # — hint —
        hint = QLabel(
            "ROOT canvas opens automatically when results are loaded.\n"
            "Right-click inside the ROOT window to zoom, change axes, or save."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: grey; font-size: 11px;")
        wave_layout.addWidget(hint)
        wave_layout.addStretch()

        self.wave_dist_combo.currentIndexChanged.connect(self._on_wave_dist_changed)
        self.wave_xpos_combo.currentIndexChanged.connect(self._on_wave_xpos_changed)
        self.wave_event_slider.valueChanged.connect(self._update_waveform_plot)
        self.wave_split_cb.toggled.connect(self._update_waveform_plot)

        self.addTab(wave_widget, "Waveforms")

        # ── Integrals tab: cumulative integral of the displayed waveforms ────
        charge_widget  = QWidget()
        charge_layout  = QVBoxLayout(charge_widget)
        charge_layout.setContentsMargins(8, 6, 8, 6)
        charge_layout.setSpacing(6)

        # — selector row —
        ch_sel_row = QWidget()
        ch_sel_h   = QHBoxLayout(ch_sel_row)
        ch_sel_h.setContentsMargins(0, 0, 0, 0)
        ch_sel_h.addWidget(QLabel("Distance:"))
        self.charge_dist_combo = QComboBox()
        ch_sel_h.addWidget(self.charge_dist_combo)
        ch_sel_h.addSpacing(8)
        ch_sel_h.addWidget(QLabel("X pos:"))
        self.charge_xpos_combo = QComboBox()
        ch_sel_h.addWidget(self.charge_xpos_combo)
        ch_sel_h.addSpacing(16)
        ch_sel_h.addWidget(QLabel("Event:"))
        self.charge_event_slider = QSlider(Qt.Horizontal)
        self.charge_event_slider.setMinimum(0)
        self.charge_event_slider.setMaximum(0)
        self.charge_event_slider.setSingleStep(1)
        ch_sel_h.addWidget(self.charge_event_slider)
        self.charge_event_label = QLabel("— / —")
        self.charge_event_label.setMinimumWidth(55)
        ch_sel_h.addWidget(self.charge_event_label)
        charge_layout.addWidget(ch_sel_row)

        # — hint —
        ch_hint = QLabel(
            "ROOT canvas opens automatically when results are loaded.\n"
            "Right-click inside the ROOT window to zoom, change axes, or save."
        )
        ch_hint.setWordWrap(True)
        ch_hint.setStyleSheet("color: grey; font-size: 11px;")
        charge_layout.addWidget(ch_hint)
        charge_layout.addStretch()

        self.charge_dist_combo.currentIndexChanged.connect(self._on_charge_dist_changed)
        self.charge_xpos_combo.currentIndexChanged.connect(self._on_charge_xpos_changed)
        self.charge_event_slider.valueChanged.connect(self._update_charge_plot)

        self.addTab(charge_widget, "Integrals")

        # ── Geometry tab ──────────────────────────────────────────────────────
        # The resolved stack on its own, from a run's run_config.json.  Unlike
        # 3D Tracks this needs no transported events, and it can open a run from
        # any earlier session — geometry is the one thing worth looking at
        # without waiting for a solve.
        geo_widget = QWidget()
        geo_layout = QVBoxLayout(geo_widget)
        geo_layout.setContentsMargins(8, 6, 8, 6)
        geo_layout.setSpacing(6)

        # — source row —
        geo_src_row = QWidget()
        geo_src_h   = QHBoxLayout(geo_src_row)
        geo_src_h.setContentsMargins(0, 0, 0, 0)
        geo_load_btn = QPushButton("Load run …")
        geo_load_btn.setMaximumWidth(90)
        geo_load_btn.setToolTip(
            "Open any run directory and read its run_config.json.\n"
            "Geometry comes from the binary's own \"derived\" block, so what you "
            "see is what was solved.")
        geo_load_btn.clicked.connect(self._on_geo_load_run)
        geo_src_h.addWidget(geo_load_btn)
        self.geo_last_btn = QPushButton("Use last run")
        self.geo_last_btn.setMaximumWidth(95)
        self.geo_last_btn.setEnabled(False)
        self.geo_last_btn.clicked.connect(self._on_geo_use_last_run)
        geo_src_h.addWidget(self.geo_last_btn)
        geo_src_h.addSpacing(12)
        self.geo_source_label = QLabel("no run loaded")
        self.geo_source_label.setStyleSheet("color: grey; font-size: 11px;")
        geo_src_h.addWidget(self.geo_source_label)
        geo_src_h.addStretch()
        geo_layout.addWidget(geo_src_row)

        # — view controls —
        geo_view_row = QWidget()
        geo_view_h   = QHBoxLayout(geo_view_row)
        geo_view_h.setContentsMargins(0, 0, 0, 0)
        for _label, _phi, _theta, _rz in [
            ("Gap XY",  0,  90, False),
            ("Top XZ",  0,   0, False),
            ("Side YZ", 90,  0, False),
            ("3D",      32, 30, True),
        ]:
            _btn = QPushButton(_label)
            _btn.setMaximumWidth(72)
            _btn.clicked.connect(
                (lambda p, t, rz: lambda: self._geo_preset_view(p, t, rz))
                (_phi, _theta, _rz))
            geo_view_h.addWidget(_btn)
        geo_view_h.addSpacing(16)
        geo_zin  = QPushButton("Zoom +")
        geo_zout = QPushButton("Zoom −")
        geo_zin.setMaximumWidth(65)
        geo_zout.setMaximumWidth(65)
        geo_zin.clicked.connect(lambda: self._geo_adjust_zoom(0.7))
        geo_zout.clicked.connect(lambda: self._geo_adjust_zoom(1.0 / 0.7))
        geo_view_h.addWidget(geo_zin)
        geo_view_h.addWidget(geo_zout)
        geo_view_h.addSpacing(16)
        geo_view_h.addWidget(QLabel("Cells:"))
        self.geo_cells_spin = QSpinBox()
        self.geo_cells_spin.setRange(1, 15)
        self.geo_cells_spin.setValue(self._geo_n_holes)
        self.geo_cells_spin.setMaximumWidth(52)
        self.geo_cells_spin.setToolTip(
            "N×N display copies of the periodic cell.\n"
            "Only the centre one was solved; the rest are the tiling neBEM "
            "applies, drawn so\nyou can see how the lattices line up. Raising it "
            "may trip the primitive budget,\nwhich coarsens the drawing and says "
            "so below.")
        self.geo_cells_spin.valueChanged.connect(self._on_geo_cells_changed)
        geo_view_h.addWidget(self.geo_cells_spin)
        geo_view_h.addStretch()
        geo_layout.addWidget(geo_view_row)

        # — overlay toggles —
        geo_ovl_row = QWidget()
        geo_ovl_h   = QHBoxLayout(geo_ovl_row)
        geo_ovl_h.setContentsMargins(0, 0, 0, 0)
        self.geo_cb_cell = QCheckBox("neBEM cell")
        self.geo_cb_cell.setChecked(True)
        self.geo_cb_cell.setToolTip(
            "The one cell that was actually solved (solid, heavy, magenta).")
        self.geo_cb_copies = QCheckBox("tiled copies")
        self.geo_cb_copies.setChecked(True)
        self.geo_cb_copies.setToolTip(
            "Footprints of the display copies (dotted, thin, grey) — the tiling "
            "lattice, not solved geometry.")
        self.geo_cb_labels = QCheckBox("dimension labels")
        self.geo_cb_labels.setChecked(True)
        self.geo_cb_labels.setToolTip(
            "Annotation column: every z plane, potential, gap field, the mesh "
            "lattice and the two transport-grid budgets.")
        for _cb, _attr in ((self.geo_cb_cell, "_geo_show_cell"),
                           (self.geo_cb_copies, "_geo_show_copies"),
                           (self.geo_cb_labels, "_geo_show_labels")):
            _cb.toggled.connect(
                (lambda a: lambda on: self._on_geo_toggle(a, on))(_attr))
            geo_ovl_h.addWidget(_cb)
        geo_ovl_h.addStretch()
        geo_layout.addWidget(geo_ovl_row)

        # — cut-away —
        geo_cut_row = QWidget()
        geo_cut_h   = QHBoxLayout(geo_cut_row)
        geo_cut_h.setContentsMargins(0, 0, 0, 0)
        geo_cut_h.addWidget(QLabel("Cut:"))
        self.geo_cut_combo = QComboBox()
        self.geo_cut_combo.addItems(["off", "x", "y", "z"])
        self.geo_cut_combo.setMaximumWidth(64)
        self.geo_cut_combo.currentIndexChanged.connect(self._on_geo_cut_axis_changed)
        geo_cut_h.addWidget(self.geo_cut_combo)
        self.geo_cut_slider = QSlider(Qt.Horizontal)
        self.geo_cut_slider.setRange(0, 1000)
        self.geo_cut_slider.setValue(500)
        self.geo_cut_slider.setEnabled(False)
        self.geo_cut_slider.valueChanged.connect(self._on_geo_cut_moved)
        geo_cut_h.addWidget(self.geo_cut_slider)
        self.geo_cut_label = QLabel("—")
        self.geo_cut_label.setMinimumWidth(110)
        self.geo_cut_label.setStyleSheet("color: grey; font-size: 11px;")
        geo_cut_h.addWidget(self.geo_cut_label)
        self.geo_flip_btn = QPushButton("Flip side")
        self.geo_flip_btn.setMaximumWidth(78)
        self.geo_flip_btn.setEnabled(False)
        self.geo_flip_btn.clicked.connect(self._on_geo_flip_cut)
        geo_cut_h.addWidget(self.geo_flip_btn)
        geo_cut_h.addStretch()
        geo_layout.addWidget(geo_cut_row)

        # — pan —
        geo_pan_row = QWidget()
        geo_pan_h   = QHBoxLayout(geo_pan_row)
        geo_pan_h.setContentsMargins(0, 0, 0, 0)
        geo_pan_h.addWidget(QLabel("Pan:"))
        for _ax, _d, _lbl in [
            ("x", -1, "X-"), ("x", +1, "X+"),
            ("y", -1, "Y-"), ("y", +1, "Y+"),
            ("z", -1, "Z-"), ("z", +1, "Z+"),
        ]:
            _btn = QPushButton(_lbl)
            _btn.setMaximumWidth(42)
            _btn.clicked.connect((lambda a, d: lambda: self._geo_pan(a, d))(_ax, _d))
            geo_pan_h.addWidget(_btn)
        geo_pan_h.addStretch()
        geo_layout.addWidget(geo_pan_row)

        self.geo_status = QLabel("")
        self.geo_status.setWordWrap(True)
        self.geo_status.setStyleSheet("color: grey; font-size: 11px;")
        geo_layout.addWidget(self.geo_status)

        geo_hint = QLabel(
            "The resolved stack, drawn from the run's own \"derived\" block. "
            "Left-drag in the ROOT window to rotate; right-click to save.\n"
            "The cut is a display filter over wireframe outlines: it removes "
            "geometry on one side of an axis-aligned plane, but it does not cap "
            "the section into a solid face, and ROOT's 3D painter does not "
            "depth-sort — so the far half of what remains still draws over the "
            "near half."
        )
        geo_hint.setWordWrap(True)
        geo_hint.setStyleSheet("color: grey; font-size: 11px;")
        geo_layout.addWidget(geo_hint)
        geo_layout.addStretch()

        self._tab_geometry = self.addTab(geo_widget, "Geometry")

        # ── 3D Tracks tab ─────────────────────────────────────────────────────
        tracks_widget = QWidget()
        tracks_layout = QVBoxLayout(tracks_widget)
        tracks_layout.setContentsMargins(8, 6, 8, 6)
        tracks_layout.setSpacing(6)

        # — selector row —
        trk_sel_row = QWidget()
        trk_sel_h   = QHBoxLayout(trk_sel_row)
        trk_sel_h.setContentsMargins(0, 0, 0, 0)
        trk_sel_h.addWidget(QLabel("Distance:"))
        self.trk_dist_combo = QComboBox()
        trk_sel_h.addWidget(self.trk_dist_combo)
        trk_sel_h.addSpacing(12)
        trk_sel_h.addWidget(QLabel("X pos:"))
        self.trk_xpos_combo = QComboBox()
        trk_sel_h.addWidget(self.trk_xpos_combo)
        trk_sel_h.addSpacing(12)
        trk_sel_h.addWidget(QLabel("Event:"))
        self.trk_event_slider = QSlider(Qt.Horizontal)
        self.trk_event_slider.setMinimum(0)
        self.trk_event_slider.setMaximum(0)
        self.trk_event_slider.setSingleStep(1)
        trk_sel_h.addWidget(self.trk_event_slider)
        self.trk_event_label = QLabel("— / —")
        self.trk_event_label.setMinimumWidth(55)
        trk_sel_h.addWidget(self.trk_event_label)
        rel_hint = QLabel("(release slider to update)")
        rel_hint.setStyleSheet("color: grey; font-size: 10px;")
        trk_sel_h.addWidget(rel_hint)
        trk_sel_h.addStretch()
        tracks_layout.addWidget(trk_sel_row)

        # — view controls (preset orientations + zoom) —
        trk_ctrl_row = QWidget()
        trk_ctrl_h   = QHBoxLayout(trk_ctrl_row)
        trk_ctrl_h.setContentsMargins(0, 0, 0, 0)

        for _label, _phi, _theta, _rz in [
            ("Gap XY",   0,  90, False),  # theta=90 → camera along Z → sees X-Y
            ("Top XZ",   0,   0, False),  # phi=0   → top down (along Y) → sees X-Z
            ("Side YZ",  90,  0, False),  # phi=90  → camera along X → sees Y-Z
            ("3D",      32,  30, True),   # default perspective + reset zoom
        ]:
            _btn = QPushButton(_label)
            _btn.setMaximumWidth(72)
            _btn.clicked.connect(
                (lambda p, t, rz: lambda: self._trk_preset_view(p, t, rz))
                (_phi, _theta, _rz))
            trk_ctrl_h.addWidget(_btn)

        trk_ctrl_h.addSpacing(16)
        trk_zoom_in_btn  = QPushButton("Zoom +")
        trk_zoom_out_btn = QPushButton("Zoom −")
        trk_zoom_in_btn.setMaximumWidth(65)
        trk_zoom_out_btn.setMaximumWidth(65)
        trk_zoom_in_btn.clicked.connect(lambda: self._trk_adjust_zoom(0.7))
        trk_zoom_out_btn.clicked.connect(lambda: self._trk_adjust_zoom(1.0 / 0.7))
        trk_ctrl_h.addWidget(trk_zoom_in_btn)
        trk_ctrl_h.addWidget(trk_zoom_out_btn)

        trk_ctrl_h.addSpacing(16)
        trk_ctrl_h.addWidget(QLabel("Holes:"))
        self.trk_holes_spin = QSpinBox()
        self.trk_holes_spin.setRange(1, 15)
        self.trk_holes_spin.setValue(self._trk_n_holes)
        self.trk_holes_spin.setMaximumWidth(52)
        self.trk_holes_spin.setToolTip(
            "Number of holes drawn per side (N×N) in the 3D view.\n"
            "The simulated hole sits at the centre; this is display-only.")
        self.trk_holes_spin.valueChanged.connect(self._on_trk_holes_changed)
        trk_ctrl_h.addWidget(self.trk_holes_spin)

        trk_ctrl_h.addSpacing(10)
        trk_ctrl_h.addWidget(QLabel("Aval paths:"))
        self.trk_aval_spin = QSpinBox()
        self.trk_aval_spin.setRange(0, 200)
        self.trk_aval_spin.setValue(self._trk_n_aval_paths)
        self.trk_aval_spin.setMaximumWidth(58)
        self.trk_aval_spin.setToolTip(
            "Number of avalanche-electron drift lines drawn in the 3D view (0 hides them).\n"
            "Requires a run with 'Store drift lines' enabled.")
        self.trk_aval_spin.valueChanged.connect(self._on_trk_n_aval_changed)
        trk_ctrl_h.addWidget(self.trk_aval_spin)

        trk_ctrl_h.addStretch()
        tracks_layout.addWidget(trk_ctrl_row)

        # — pan controls —
        trk_pan_row = QWidget()
        trk_pan_h   = QHBoxLayout(trk_pan_row)
        trk_pan_h.setContentsMargins(0, 0, 0, 0)
        trk_pan_h.addWidget(QLabel("Pan:"))
        for _ax, _d, _lbl in [
            ("x", -1, "X-"), ("x", +1, "X+"),
            ("y", -1, "Y-"), ("y", +1, "Y+"),
            ("z", -1, "Z-"), ("z", +1, "Z+"),
        ]:
            _btn = QPushButton(_lbl)
            _btn.setMaximumWidth(42)
            _btn.clicked.connect(
                (lambda a, d: lambda: self._trk_pan(a, d))(_ax, _d))
            trk_pan_h.addWidget(_btn)
        trk_pan_h.addStretch()
        tracks_layout.addWidget(trk_pan_row)

        trk_hint = QLabel(
            "ROOT canvas opens automatically when results are loaded.\n"
            "Left-click drag: rotate  ·  Zoom / Pan / View buttons above  ·  Right-click: save."
        )
        trk_hint.setWordWrap(True)
        trk_hint.setStyleSheet("color: grey; font-size: 11px;")
        tracks_layout.addWidget(trk_hint)
        tracks_layout.addStretch()

        self.trk_dist_combo.currentIndexChanged.connect(self._on_trk_dist_changed)
        self.trk_xpos_combo.currentIndexChanged.connect(self._on_trk_xpos_changed)
        self.trk_event_slider.sliderReleased.connect(self._update_track_plot)

        self.addTab(tracks_widget, "3D Tracks")

        # ── E-Field tab (neBEM field map, loaded from the run) ────────────
        efield_widget = QWidget()
        efield_layout = QVBoxLayout(efield_widget)
        efield_layout.setContentsMargins(8, 6, 8, 6)
        efield_layout.setSpacing(6)

        ef_ctrl = QWidget()
        ef_h = QHBoxLayout(ef_ctrl)
        ef_h.setContentsMargins(0, 0, 0, 0)
        ef_h.addWidget(QLabel("Quantity:"))
        self.ef_quantity = QComboBox()
        self.ef_quantity.addItems([
            "|E| [kV/cm]  (x–z)", "Potential [V]  (x–z)",
            "Ez [kV/cm]  (x–z)", "Ex [kV/cm]  (x–z)",
            "|E| [kV/cm]  (y–z, along a wire)", "Potential [V]  (y–z)"])
        self.ef_quantity.setToolTip(
            "The x–z slice cuts across the wires (they appear as points); the y–z slice "
            "runs along one wire. Unlike a single-plate cell the two are not equivalent — "
            "the wires break the x/y symmetry.")
        self.ef_quantity.currentIndexChanged.connect(self._redraw_field)
        ef_h.addWidget(self.ef_quantity)
        ef_h.addSpacing(12)
        ef_h.addWidget(QLabel("Palette:"))
        self.ef_cmap = QComboBox()
        self.ef_cmap.addItems(list(_ROOT_PALETTE))
        self.ef_cmap.currentIndexChanged.connect(self._redraw_field)
        ef_h.addWidget(self.ef_cmap)
        ef_h.addSpacing(12)
        ef_h.addWidget(QLabel("Cells:"))
        self.ef_holes = QSpinBox()
        self.ef_holes.setRange(1, 15)
        self.ef_holes.setValue(self._map_n_holes)
        self.ef_holes.setMaximumWidth(52)
        self.ef_holes.setToolTip(
            "Number of periodic cells shown across x. The field is periodic, so this "
            "tiles the one simulated cell — exact, not an approximation. A cell is "
            "holes_per_wire hole pitches wide and holds one wire.")
        self.ef_holes.valueChanged.connect(self._on_map_holes_changed)
        ef_h.addWidget(self.ef_holes)
        ef_h.addStretch()
        efield_layout.addWidget(ef_ctrl)

        ef_hint = QLabel(
            "The field is solved by neBEM in the simulation and dumped to the run ROOT "
            "file — run a simulation to populate this tab.\n"
            "The ROOT canvas opens automatically: right-click inside it to zoom, rescale "
            "the axes, or save. Left pad = the colour map with the stack overlaid (both "
            "plates' copper and hole walls, the cathode wires, the anode); right pad = "
            "the on-hole-axis profile. When THGEM 2 is staggered its holes sit off the "
            "THGEM 1 axis, so the profile also carries THGEM 2's own axis.")
        ef_hint.setWordWrap(True)
        ef_hint.setStyleSheet("color: grey; font-size: 11px;")
        efield_layout.addWidget(ef_hint)
        efield_layout.addStretch()

        self._field_maps = None   # cached ROOT objects from load_field_maps
        self._field_geom  = None   # run_config.json "derived" block of the loaded run
        self._tab_efield = self.addTab(efield_widget, "E-Field")

        # ── Weighting Field tab (true neBEM Shockley–Ramo field per electrode) ──
        wfield_widget = QWidget()
        wfield_layout = QVBoxLayout(wfield_widget)
        wfield_layout.setContentsMargins(8, 6, 8, 6)
        wfield_layout.setSpacing(6)

        wf_ctrl = QWidget()
        wf_h = QHBoxLayout(wf_ctrl)
        wf_h.setContentsMargins(0, 0, 0, 0)
        wf_h.addWidget(QLabel("Electrode:"))
        self.wf_electrode = QComboBox()
        self.wf_electrode.addItems(["all electrodes"] + ELECTRODE_IDS)
        self.wf_electrode.currentIndexChanged.connect(self._redraw_wfield)
        wf_h.addWidget(self.wf_electrode)
        wf_h.addSpacing(12)
        wf_h.addWidget(QLabel("Quantity:"))
        self.wf_quantity = QComboBox()
        self.wf_quantity.addItems(["W (potential)", "|E_w| [1/cm]"])
        self.wf_quantity.currentIndexChanged.connect(self._redraw_wfield)
        wf_h.addWidget(self.wf_quantity)
        wf_h.addSpacing(12)
        wf_h.addWidget(QLabel("Palette:"))
        self.wf_cmap = QComboBox()
        self.wf_cmap.addItems(list(_ROOT_PALETTE))
        self.wf_cmap.currentIndexChanged.connect(self._redraw_wfield)
        wf_h.addWidget(self.wf_cmap)
        wf_h.addSpacing(12)
        wf_h.addWidget(QLabel("Cells:"))
        self.wf_holes = QSpinBox()
        self.wf_holes.setRange(1, 15)
        self.wf_holes.setValue(self._map_n_holes)
        self.wf_holes.setMaximumWidth(52)
        self.wf_holes.setToolTip(
            "Number of periodic cells shown across x. The weighting field is periodic, "
            "so this tiles the one simulated cell — exact, not an approximation.")
        self.wf_holes.valueChanged.connect(self._on_map_holes_changed)
        wf_h.addWidget(self.wf_holes)
        wf_h.addStretch()
        wfield_layout.addWidget(wf_ctrl)

        wf_hint = QLabel(
            "Exact Shockley–Ramo weighting field of each read-out electrode, solved by "
            "neBEM (1 V on it, 0 V on all the others) and cached per geometry — it does "
            "not depend on the applied voltages, so a ΔV scan reuses one solve. These are "
            "the same maps the induced signals are integrated from.\n"
            "Only the electrodes this run read out have a map. \"all electrodes\" overlays "
            "their on-axis W(z): each should peak at its own position in the stack, which "
            "is the direct check that the signals are not swapped. Right-click the ROOT "
            "canvas to zoom.")
        wf_hint.setWordWrap(True)
        wf_hint.setStyleSheet("color: grey; font-size: 11px;")
        wfield_layout.addWidget(wf_hint)
        wfield_layout.addStretch()

        self._weighting_maps = None   # cached ROOT objects from load_weighting_maps
        self.addTab(wfield_widget, "Weighting Field")


        gas_widget = QWidget()
        gas_layout = QVBoxLayout(gas_widget)
        gas_layout.setContentsMargins(8, 6, 8, 6)
        gas_layout.setSpacing(6)

        exp_row = QWidget()
        exp_h = QHBoxLayout(exp_row)
        exp_h.setContentsMargins(0, 0, 0, 0)
        self.gas_export_root_btn = QPushButton("Export as ROOT …")
        self.gas_export_csv_btn  = QPushButton("Export as CSV …")
        self.gas_export_root_btn.setEnabled(False)
        self.gas_export_csv_btn.setEnabled(False)
        exp_h.addWidget(self.gas_export_root_btn)
        exp_h.addWidget(self.gas_export_csv_btn)
        exp_h.addStretch()
        gas_layout.addWidget(exp_row)

        gas_hint = QLabel(
            "ROOT canvas opens automatically when gas properties are available.\n"
            "Right-click inside the ROOT window to zoom, change axes, or save."
        )
        gas_hint.setWordWrap(True)
        gas_hint.setStyleSheet("color: grey; font-size: 11px;")
        gas_layout.addWidget(gas_hint)
        gas_layout.addStretch()

        self.gas_export_root_btn.clicked.connect(self._on_gas_export_root)
        self.gas_export_csv_btn.clicked.connect(self._on_gas_export_csv)

        self.addTab(gas_widget, "Magboltz")

        # — timer to keep ROOT canvas responsive —
        self.currentChanged.connect(self._on_tab_changed)
        self._root_timer = QTimer(self)
        self._root_timer.setInterval(100)
        self._root_timer.timeout.connect(self._process_root_events)

    # ── Log ───────────────────────────────────────────────────────────────

    def append_log(self, line: str):
        self.log.appendPlainText(line)
        sb = self.log.verticalScrollBar()
        sb.setValue(sb.maximum())

    def clear_log(self):
        self.log.clear()

    # ── Summary table ─────────────────────────────────────────────────────

    def populate_table(self, csv_path: str):
        self._summary_csv_path = csv_path
        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:  # noqa: BLE001
            self.append_log(f"[GUI] Could not read CSV: {exc}")
            return

        df.columns = [c.strip() for c in df.columns]
        self.table.clear()
        self.table.setRowCount(len(df))
        self.table.setColumnCount(len(df.columns))
        self.table.setHorizontalHeaderLabels(list(df.columns))

        for r_idx, row in df.iterrows():
            for c_idx, val in enumerate(row):
                if isinstance(val, float) and not pd.isna(val):
                    text = f"{val:.4g}"
                elif isinstance(val, float):  # NaN = random x-position
                    text = "—"
                else:
                    text = str(val)
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(r_idx, c_idx, item)

        self.table.resizeColumnsToContents()
        self.summary_export_btn.setEnabled(True)

    # ── Plots ─────────────────────────────────────────────────────────────

    def draw_plots(self, csv_path: str):
        try:
            df = pd.read_csv(csv_path)
        except Exception:  # noqa: BLE001
            return

        df.columns = [c.strip() for c in df.columns]
        axes = self.plots_canvas.axes
        for ax in axes:
            ax.cla()

        x = df["source_distance_mm"].to_numpy()

        def _errplot(ax, y_col: str, yerr_col, ylabel: str, title: str):
            if y_col not in df.columns:
                ax.set_title(title + " (no data)")
                ax.axis("off")
                return
            y  = df[y_col].to_numpy()
            ye = df[yerr_col].to_numpy() if (yerr_col and yerr_col in df.columns) else None
            ax.errorbar(x, y, yerr=ye, fmt="o-", capsize=4, lw=1.5, ms=5)
            ax.set_xlabel("Source distance [mm]")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.grid(True, alpha=0.3)

        # Which electrodes the run actually read out is a config choice, so the
        # panels follow the CSV's own columns rather than a fixed list.
        panels = [(f"mean_{e}_charge_fC", f"sem_{e}_charge_fC",
                   f"⟨Q⟩ [fC]", f"{ELECTRODE_LABELS[e]} charge")
                  for e in ELECTRODE_IDS
                  if f"mean_{e}_charge_fC" in df.columns]
        # The cascade diagnostics are what a two-stage stack is actually tuned on.
        panels += [
            ("mean_avalanche_size", "sem_avalanche_size",
             "⟨N_e,total⟩", "Total avalanche size"),
            ("mean_gain_thgem1",    None, "⟨G₁⟩", "THGEM 1 gain"),
            ("mean_gain_thgem2",    None, "⟨G₂⟩", "THGEM 2 gain"),
            ("mean_transfer_eff",   None, "⟨ε_transfer⟩", "Charge transferred to THGEM 2"),
        ]

        # Lay out enough panels for this run's electrode set, at most 4 per row.
        ncols = min(4, max(1, len(panels)))
        nrows = (len(panels) + ncols - 1) // ncols
        self.plots_canvas.set_grid(nrows, ncols)
        axes = self.plots_canvas.axes
        for ax in axes:
            ax.cla()

        for ax, (col, ecol, ylab, title) in zip(axes, panels):
            _errplot(ax, col, ecol, ylab, title)
        for ax in axes[len(panels):]:
            ax.axis("off")

        self.plots_canvas.figure.tight_layout()
        self.plots_canvas.draw()

    def draw_gas_props(self, csv_path: str):
        try:
            df = pd.read_csv(csv_path, comment='#')
        except Exception:  # noqa: BLE001
            return
        df.columns = [c.strip() for c in df.columns]
        self._gas_props_csv = csv_path

        try:
            import ROOT  # noqa: PLC0415
            ROOT.gROOT.SetBatch(False)

            self._gas_canvas = self._ensure_canvas(
                "_gas_canvas", "dthgem_magboltz", "Magboltz Gas Properties", 1200, 900)
            self._gas_canvas.Clear()
            self._gas_canvas.Divide(3, 3)
            self._gas_objects.clear()
            ROOT.TGaxis.SetMaxDigits(0)   # force scientific notation for all values < 1

            e = (df["e_field_Vcm"] / 1000.0).to_numpy().astype("f8")   # kV/cm
            n = len(e)

            # Derive ion species and carrier gas from the "# ion_mobility: <file>"
            # comment written by ExportGasProps at the top of the props CSV.
            # File naming convention: IonMobility_<ION>_<GAS>.txt
            _ion_label, _gas_suffix = "ion", ""
            try:
                with open(csv_path) as _f:
                    _first = _f.readline().strip()
                    if _first.startswith("# ion_mobility:"):
                        _stem = Path(_first.split(":", 1)[1].strip()).stem  # "IonMobility_CO2+_CO2"
                        _parts = _stem[len("IonMobility_"):].split("_", 1)  # ["CO2+", "CO2"]
                        if len(_parts) == 2:
                            _ion_label  = _parts[0]            # e.g. "CO2+"
                            _gas_suffix = " in " + _parts[1]   # e.g. " in CO2"
                    else:
                        # Old CSV (no comment) — binary always uses IonMobility_CO2+_CO2.txt
                        _default = (GARFIELD_INSTALL / "share" / "Garfield"
                                    / "Data" / "IonMobility_CO2+_CO2.txt")
                        if _default.exists():
                            _stem = _default.stem  # "IonMobility_CO2+_CO2"
                            _parts = _stem[len("IonMobility_"):].split("_", 1)
                            if len(_parts) == 2:
                                _ion_label  = _parts[0]
                                _gas_suffix = " in " + _parts[1]
            except Exception:  # noqa: BLE001
                pass
            _ion_title_v  = f"{_ion_label} drift velocity{_gas_suffix}"
            _ion_title_mu = f"{_ion_label} mobility{_gas_suffix}"

            panels = [
                # (pad, col,               take_abs, logy, title, xlabel, ylabel)
                (1, "vd_cm_per_us",     True,  False,
                 "Electron drift velocity",
                 "E [kV/cm]", "|v_{d}| [cm/#mus]"),
                (2, "alpha_per_cm",     False, True,
                 "Townsend #alpha",
                 "E [kV/cm]", "#alpha [cm^{-1}]"),
                (3, "eta_per_cm",       False, True,
                 "Attachment #eta",
                 "E [kV/cm]", "#eta [cm^{-1}]"),
                (4, "dl_sqrtcm",        False, False,
                 "Long. diffusion D_{L}",
                 "E [kV/cm]", "D_{L} [cm^{0.5}]"),
                (5, "dt_sqrtcm",        False, False,
                 "Trans. diffusion D_{T}",
                 "E [kV/cm]", "D_{T} [cm^{0.5}]"),
                (6, None,               False, True,
                 "Effective gain (#alpha-#eta)",
                 "E [kV/cm]", "(#alpha-#eta) [cm^{-1}]"),
                (7, "v_ion_cm_per_us",  True,  False,
                 _ion_title_v,
                 "E [kV/cm]", "|v_{ion}| [cm/#mus]"),
                (8, "mu_ion_cm2_per_Vus", False, False,
                 _ion_title_mu,
                 "E [kV/cm]", "#mu [cm^{2}/(V#upoint#mus)]"),
            ]
            for pad_num, col, take_abs, logy, title, xlabel, ylabel in panels:
                self._gas_canvas.cd(pad_num)
                ROOT.gPad.SetLeftMargin(0.18)
                ROOT.gPad.SetBottomMargin(0.16)
                ROOT.gPad.SetRightMargin(0.04)
                ROOT.gPad.SetTopMargin(0.08)
                ROOT.gPad.SetLogx()
                ROOT.gPad.SetGrid()
                if logy:
                    ROOT.gPad.SetLogy()

                if col is None:
                    # effective gain = alpha - eta
                    if "alpha_per_cm" not in df.columns or "eta_per_cm" not in df.columns:
                        continue
                    yraw = (df["alpha_per_cm"] - df["eta_per_cm"]).to_numpy()
                else:
                    if col not in df.columns:
                        continue
                    yraw = df[col].to_numpy()
                    if take_abs:
                        yraw = np.abs(yraw)

                mask = (yraw > 0) if logy else np.ones(n, dtype=bool)
                xe = e[mask].astype("f8")
                ye = yraw[mask].astype("f8")
                if len(xe) == 0:
                    continue

                g = ROOT.TGraph(len(xe), xe, ye)
                g.SetTitle(f"{title};{xlabel};{ylabel}")
                g.SetLineColor(ROOT.kBlue + 1)
                g.SetMarkerColor(ROOT.kBlue + 1)
                g.SetMarkerStyle(20)
                g.SetMarkerSize(0.5)
                g.SetLineWidth(2)
                g.Draw("ALP")
                for _axis in (g.GetXaxis(), g.GetYaxis()):
                    _axis.SetTitleSize(_axis.GetTitleSize() + 0.03)
                    _axis.SetLabelSize(_axis.GetLabelSize() + 0.03)
                self._gas_objects.append(g)

            self._gas_canvas.cd(9)   # leave pad 9 empty

            self._gas_canvas.Update()
            ROOT.TGaxis.SetMaxDigits(5)   # restore ROOT default so other tabs are unaffected
            self._root_timer.start()

            self.gas_export_root_btn.setEnabled(True)
            self.gas_export_csv_btn.setEnabled(True)

        except Exception as exc:  # noqa: BLE001
            self.append_log(f"[GUI] Magboltz ROOT canvas error: {exc}")

    def _on_gas_export_root(self):
        if not self._gas_props_csv:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Magboltz as ROOT", str(DTHGEM_DIR), "ROOT files (*.root)")
        if not path:
            return
        try:
            import ROOT  # noqa: PLC0415
            df = pd.read_csv(self._gas_props_csv, comment='#')
            df.columns = [c.strip() for c in df.columns]
            e = (df["e_field_Vcm"] / 1000.0).to_numpy().astype("f8")
            f = ROOT.TFile(path, "RECREATE")
            spec = [
                ("vd",    "vd_cm_per_us",       True,
                 "Electron drift velocity;E [kV/cm];|v_{d}| [cm/#mus]"),
                ("alpha", "alpha_per_cm",        False,
                 "Townsend #alpha;E [kV/cm];#alpha [cm^{-1}]"),
                ("eta",   "eta_per_cm",          False,
                 "Attachment #eta;E [kV/cm];#eta [cm^{-1}]"),
                ("dl",    "dl_sqrtcm",           False,
                 "Long. diffusion;E [kV/cm];D_{L} [cm^{0.5}]"),
                ("dt",    "dt_sqrtcm",           False,
                 "Trans. diffusion;E [kV/cm];D_{T} [cm^{0.5}]"),
                ("v_ion", "v_ion_cm_per_us",     True,
                 "Ion drift velocity;E [kV/cm];|v_{ion}| [cm/#mus]"),
                ("mu",    "mu_ion_cm2_per_Vus",  False,
                 "Ion mobility;E [kV/cm];#mu [cm^{2}/(V#upoint#mus)]"),
            ]
            for gname, col, take_abs, title in spec:
                if col not in df.columns:
                    continue
                y = df[col].to_numpy().astype("f8")
                if take_abs:
                    y = np.abs(y)
                g = ROOT.TGraph(len(e), e, y)
                g.SetTitle(title)
                g.SetName(gname)
                g.Write()
            if "alpha_per_cm" in df.columns and "eta_per_cm" in df.columns:
                eff = (df["alpha_per_cm"] - df["eta_per_cm"]).to_numpy().astype("f8")
                g = ROOT.TGraph(len(e), e, eff)
                g.SetTitle("Effective gain;E [kV/cm];(#alpha-#eta) [cm^{-1}]")
                g.SetName("eff_gain")
                g.Write()
            f.Close()
            self.append_log(f"[GUI] Magboltz data exported to {path}")
        except Exception as exc:  # noqa: BLE001
            self.append_log(f"[GUI] ROOT export failed: {exc}")
            QMessageBox.warning(self.parent(), "Export failed", str(exc))

    def _on_gas_export_csv(self):
        if not self._gas_props_csv or not Path(self._gas_props_csv).exists():
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Magboltz as CSV", str(DTHGEM_DIR), "CSV files (*.csv)")
        if not path:
            return
        import shutil
        shutil.copy2(self._gas_props_csv, path)
        self.append_log(f"[GUI] Magboltz CSV exported to {path}")

    def _on_summary_export_csv(self) -> None:
        csv_path = getattr(self, "_summary_csv_path", None)
        if not csv_path or not Path(csv_path).exists():
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export summary as CSV", "summary.csv", "CSV files (*.csv)")
        if not path:
            return
        import shutil
        shutil.copy2(csv_path, path)
        self.append_log(f"[GUI] Summary CSV exported to {path}")

    def _save_plots_root(self, run_dir) -> None:
        """Write all currently-rendered ROOT canvases to dthgem_plots.root in run_dir."""
        try:
            import ROOT  # noqa: PLC0415
            out = Path(run_dir) / "dthgem_plots.root"
            tf = ROOT.TFile.Open(str(out), "RECREATE")
            if not tf or tf.IsZombie():
                self.append_log("[GUI] Warning: could not create dthgem_plots.root")
                return
            saved = []
            for canvas, key in [
                (self._root_canvas,        "waveforms"),
                (self._charge_canvas,      "charge"),
                (self._tracks_canvas,      "tracks_3d"),
                (self._gas_canvas,         "magboltz"),
                (self._efield_root_canvas, "efield"),
                (self._wfield_root_canvas, "wfield"),
            ]:
                if canvas is None:        # closed canvases have a None ref
                    continue
                tf.cd()
                canvas.Write(key)
                saved.append(key)
            tf.Close()
            if saved:
                self.append_log(
                    f"[GUI] Plots saved → {out.name}  ({', '.join(saved)})")
        except Exception as exc:  # noqa: BLE001
            self.append_log(f"[GUI] Could not save plots ROOT file: {exc}")

    # ── Waveforms ─────────────────────────────────────────────────────────

    def _ensure_canvas(self, attr, name, title, w, h):
        """Return a live ROOT TCanvas stored on ``self.<attr>``, creating it if needed.

        Robust to the user closing the window: each canvas's ``Closed()`` signal nulls
        ``self.<attr>`` (via a kept-alive TPyDispatcher), and pending close events are
        flushed first, so a stale dead-window canvas is never reused — which on macOS
        otherwise draws to a freed Cocoa drawable and hard-crashes the process.  The
        canvas list itself is unreliable here: a closed canvas lingers in
        ``GetListOfCanvases()`` even though its native window is gone.
        """
        import ROOT  # noqa: PLC0415
        ROOT.gSystem.ProcessEvents()          # deliver any pending window-close → Closed()
        canvas = getattr(self, attr)
        if canvas is not None:
            return canvas                     # still open (a close would have nulled it)
        canvas = ROOT.TCanvas(name, title, w, h)
        disp = ROOT.TPyDispatcher(lambda a=attr: setattr(self, a, None))
        canvas.Connect("Closed()", "TPyDispatcher", disp, "Dispatch()")
        self._canvas_dispatchers[attr] = disp  # keep the dispatcher alive
        setattr(self, attr, canvas)
        return canvas

    def _process_root_events(self):
        """Keep the ROOT TCanvas window responsive while Qt runs."""
        try:
            import ROOT  # noqa: PLC0415
            ROOT.gSystem.ProcessEvents()
        except Exception:  # noqa: BLE001
            pass

    def load_waveform_data(self, root_path: str):
        """Load per-event TTree waveforms (and mean TProfiles) from the ROOT file.

        Which electrodes were read out is a per-run config choice, so the series
        are stored under their electrode ids rather than in fixed anode/cathode
        slots, and every plot downstream iterates over that list.
        """
        try:
            import uproot  # noqa: PLC0415
        except ImportError:
            self.append_log("[GUI] uproot not available — Waveforms/Integrals tabs will be empty")
            return

        if not Path(root_path).exists():
            self.append_log(f"[GUI] ROOT file not found: {root_path}")
            return

        # Force canvas recreation for the new run
        self._root_canvas   = None
        self._charge_canvas = None
        self._warned_no_split = False

        self._waveform_data.clear()
        self._set_signal_mode_available(False)
        self.wave_dist_combo.blockSignals(True)
        self.wave_dist_combo.clear()
        self.wave_xpos_combo.blockSignals(True)
        self.wave_xpos_combo.clear()
        self.charge_dist_combo.blockSignals(True)
        self.charge_dist_combo.clear()
        self.charge_xpos_combo.blockSignals(True)
        self.charge_xpos_combo.clear()

        run_config_amp = False
        run_cfg_electrodes = None
        run_config_path = Path(root_path).with_name("run_config.json")
        if run_config_path.exists():
            try:
                with run_config_path.open("r", encoding="utf-8") as fh:
                    run_cfg = json.load(fh)
                run_config_amp = bool(run_cfg.get("amplifier", {}).get("enable", False))
                run_cfg_electrodes = (run_cfg.get("readout") or {}).get("electrodes")
            except Exception as exc:  # noqa: BLE001
                self.append_log(f"[GUI] Could not read {run_config_path.name}: {exc}")

        try:
            amp_available_any = False
            with uproot.open(root_path) as f:
                dist_keys = sorted({
                    k.split("/")[0] for k in f.keys(cycle=False)
                    if k.split("/")[0].startswith("dist_")
                })
                for key in dist_keys:
                    rest = key.removeprefix("dist_")
                    dist_raw, sep, xpos_raw = rest.partition("_x")
                    dist_label = "—" if dist_raw == "rnd" else dist_raw.replace("p", ".").replace("mm", " mm")
                    xpos_label = xpos_raw.replace("p", ".").replace("mm", " mm") if sep else "—"
                    try:
                        tree = f[f"{key}/t_signals"]
                        branches = set(tree.keys())
                        # Trust the run config when it is there, but fall back to
                        # whatever branches the file actually carries.
                        ids = [e for e in (run_cfg_electrodes or ELECTRODE_IDS)
                               if e in branches]
                        if not ids:
                            self.append_log(f"[GUI] Waveforms: no electrode branches in {key}")
                            continue

                        times = f[f"{key}/p_{ids[0]}_signal"].axis(0).centers()
                        elec, amp_here = {}, False
                        for eid in ids:
                            # std::vector<float> branches → object array of 1D arrays;
                            # np.stack() converts to a proper (n_evt, nBins) 2D array.
                            ch = {"sig":  np.stack(tree[eid].array(library="np")),
                                  "mean": f[f"{key}/p_{eid}_signal"].values()}
                            for suffix in ("e", "i"):
                                br = f"{eid}_{suffix}"
                                if br in branches:
                                    ch[suffix] = np.stack(tree[br].array(library="np"))
                            if f"{eid}_amp" in branches:
                                ch["amp"] = np.stack(tree[f"{eid}_amp"].array(library="np"))
                                ch["mean_amp"] = f[f"{key}/p_{eid}_amp"].values()
                                amp_here = amp_here or self._array_has_signal(ch["mean_amp"])
                            elec[eid] = ch

                        data = {
                            "times": times,
                            "ids":   ids,
                            "elec":  elec,
                            "amp_available": run_config_amp or amp_here,
                        }
                        # Cascade diagnostics, shown alongside the waveform metrics.
                        for br in ("gain_thgem1", "gain_thgem2", "transfer_eff"):
                            if br in branches:
                                data[br] = tree[br].array(library="np")
                        amp_available_any = amp_available_any or data["amp_available"]
                        self._waveform_data.setdefault(dist_label, {})[xpos_label] = data
                    except Exception as exc:  # noqa: BLE001
                        self.append_log(f"[GUI] Waveforms: could not read {key}: {exc}")
                # Populate dist combos in sorted order (random "—" first)
                for dl in self._sorted_dists(self._waveform_data.keys()):
                    self.wave_dist_combo.addItem(dl)
                    self.charge_dist_combo.addItem(dl)
                self._set_signal_mode_available(amp_available_any)
        except Exception as exc:  # noqa: BLE001
            self.append_log(f"[GUI] Could not open ROOT file: {exc}")

        self.wave_dist_combo.blockSignals(False)
        self.wave_xpos_combo.blockSignals(False)
        self.charge_dist_combo.blockSignals(False)
        self.charge_xpos_combo.blockSignals(False)
        # Triggering wave syncs charge combos + slider; then explicitly draw charge canvas
        if self.wave_dist_combo.count():
            self._on_wave_dist_changed(0)   # syncs charge combos + creates wave canvas
            self._update_charge_plot()      # create charge canvas on initial load
            self._root_timer.start()

    # ── Waveform/Charge sync helpers ──────────────────────────────────────────

    @staticmethod
    def _sorted_xpos(xpos_dict: dict) -> list:
        """Return x-position labels sorted numerically; '—' (random) sorts first."""
        def _key(s):
            try:
                return float(s.replace(" mm", ""))
            except ValueError:
                return -1e9
        return sorted(xpos_dict.keys(), key=_key)

    @staticmethod
    def _sorted_dists(dists_iterable) -> list:
        """Return distance labels sorted numerically; '—' (random) sorts first."""
        def _key(s):
            try:
                return float(s.replace(" mm", ""))
            except ValueError:
                return -1e9
        return sorted(dists_iterable, key=_key)

    @staticmethod
    def _array_has_signal(arr) -> bool:
        return bool(np.any(np.abs(np.asarray(arr, dtype="f8")) > 0.0))

    def _set_signal_mode_available(self, amp_available: bool):
        self._amp_mode_available = amp_available
        self.signal_mode_combo.blockSignals(True)
        self.signal_mode_combo.setCurrentIndex(0 if amp_available else 1)
        self.signal_mode_combo.blockSignals(False)
        self._signal_mode_widget.setVisible(amp_available)

    def _display_amp_mode(self, data: dict | None = None) -> bool:
        if not self._amp_mode_available or self.signal_mode_combo.currentData() != "amp":
            return False
        return True if data is None else bool(data.get("amp_available", False))

    @staticmethod
    def _display_label_meta(amp_mode: bool) -> dict:
        """Mode-specific labels for the Qt metrics and ROOT canvases."""
        if amp_mode:
            return {
                "wave_units": "V [mV]",
                "root_integral_units": "#int V dt [mV#upointns]",
                "metric_unit": "mV·ns",
            }
        return {
            "wave_units": "i [fC/ns]",
            "root_integral_units": "Q [fC]",
            "metric_unit": "fC",
        }

    def _select_display_series(self, data: dict, evt_idx: int) -> dict:
        """Per-electrode series for one event, in the selected display mode.

        Falls back to the raw current for any electrode without an amplifier
        branch, so a mixed file still plots rather than raising.
        """
        amp_mode = self._display_amp_mode(data)
        series = {}
        for eid in data["ids"]:
            ch = data["elec"][eid]
            use_amp = amp_mode and "amp" in ch
            series[eid] = {
                "evt":  (ch["amp"] if use_amp else ch["sig"])[evt_idx].astype("f8"),
                "mean": (ch["mean_amp"] if use_amp else ch["mean"]).astype("f8"),
                "e":    ch["e"][evt_idx].astype("f8") if "e" in ch else None,
                "i":    ch["i"][evt_idx].astype("f8") if "i" in ch else None,
            }
        return {"amp_mode": amp_mode, "ids": data["ids"], "series": series,
                **self._display_label_meta(amp_mode)}

    @staticmethod
    def _collecting_electrode(ids: list) -> str:
        """The electrode that collects the avalanche, if it is being read out.

        Its integral is negated for a conventionally positive collected charge —
        the same convention dthgem_sim writes into the *_charge_fC branches.
        """
        for eid in ("anode", "thgem2_bottom"):
            if eid in ids:
                return eid
        return ""

    def _on_signal_mode_changed(self, _index: int):
        self._update_waveform_plot()
        self._update_charge_plot()

    def _rebuild_charge_xpos(self):
        """Repopulate charge_xpos_combo to match the current charge_dist selection."""
        dist_label = self.charge_dist_combo.currentText()
        xpos_dict  = self._waveform_data.get(dist_label, {})
        self.charge_xpos_combo.blockSignals(True)
        self.charge_xpos_combo.clear()
        for xp in self._sorted_xpos(xpos_dict):
            self.charge_xpos_combo.addItem(xp)
        self.charge_xpos_combo.blockSignals(False)

    def _rebuild_wave_xpos(self):
        """Repopulate wave_xpos_combo to match the current wave_dist selection."""
        dist_label = self.wave_dist_combo.currentText()
        xpos_dict  = self._waveform_data.get(dist_label, {})
        self.wave_xpos_combo.blockSignals(True)
        self.wave_xpos_combo.clear()
        for xp in self._sorted_xpos(xpos_dict):
            self.wave_xpos_combo.addItem(xp)
        self.wave_xpos_combo.blockSignals(False)

    def _sync_charge_slider(self):
        """Update charge_event_slider range for the current (charge_dist, charge_xpos)."""
        dist_label = self.charge_dist_combo.currentText()
        xpos_label = self.charge_xpos_combo.currentText()
        data = self._waveform_data.get(dist_label, {}).get(xpos_label)
        if data is None:
            return
        n = len(data["elec"][data["ids"][0]]["sig"])
        self.charge_event_slider.blockSignals(True)
        self.charge_event_slider.setMaximum(max(0, n - 1))
        self.charge_event_slider.setValue(0)
        self.charge_event_slider.blockSignals(False)
        self.charge_event_label.setText(f"1 / {n}")

    def _sync_wave_slider(self):
        """Update wave_event_slider range for the current (wave_dist, wave_xpos)."""
        dist_label = self.wave_dist_combo.currentText()
        xpos_label = self.wave_xpos_combo.currentText()
        data = self._waveform_data.get(dist_label, {}).get(xpos_label)
        if data is None:
            return
        n = len(data["elec"][data["ids"][0]]["sig"])
        self.wave_event_slider.blockSignals(True)
        self.wave_event_slider.setMaximum(max(0, n - 1))
        self.wave_event_slider.setValue(0)
        self.wave_event_slider.blockSignals(False)
        self.wave_event_label.setText(f"1 / {n}")

    def _on_wave_dist_changed(self, index: int):
        dist_label = self.wave_dist_combo.currentText()
        xpos_dict  = self._waveform_data.get(dist_label, {})

        # Rebuild xpos combo for this distance
        self.wave_xpos_combo.blockSignals(True)
        self.wave_xpos_combo.clear()
        for xp in self._sorted_xpos(xpos_dict):
            self.wave_xpos_combo.addItem(xp)
        self.wave_xpos_combo.blockSignals(False)

        # Sync charge tab (blocked)
        self.charge_dist_combo.blockSignals(True)
        self.charge_dist_combo.setCurrentIndex(index)
        self.charge_dist_combo.blockSignals(False)
        self._rebuild_charge_xpos()

        self._on_wave_xpos_changed(0)

    def _on_wave_xpos_changed(self, index: int):
        dist_label = self.wave_dist_combo.currentText()
        xpos_label = self.wave_xpos_combo.currentText()
        data = self._waveform_data.get(dist_label, {}).get(xpos_label)
        if data is None:
            return
        n = len(data["elec"][data["ids"][0]]["sig"])
        self.wave_event_slider.blockSignals(True)
        self.wave_event_slider.setMaximum(max(0, n - 1))
        self.wave_event_slider.setValue(0)
        self.wave_event_slider.blockSignals(False)
        self.wave_event_label.setText(f"1 / {n}")
        # Sync charge xpos (blocked) and update its slider
        self.charge_xpos_combo.blockSignals(True)
        self.charge_xpos_combo.setCurrentIndex(index)
        self.charge_xpos_combo.blockSignals(False)
        self._sync_charge_slider()
        self._update_waveform_plot()

    def _update_waveform_plot(self):
        """Draw the selected event in a ROOT TCanvas, one pad per read-out electrode."""
        dist_label = self.wave_dist_combo.currentText()
        xpos_label = self.wave_xpos_combo.currentText()
        data  = self._waveform_data.get(dist_label, {}).get(xpos_label)
        label = f"{dist_label}  x={xpos_label}" if xpos_label != "—" else dist_label
        if data is None:
            return

        evt_idx = self.wave_event_slider.value()
        ids     = data["ids"]
        n       = len(data["elec"][ids[0]]["sig"])
        self.wave_event_label.setText(f"{evt_idx + 1} / {n}")

        times = data["times"].astype("f8")
        nbins = len(times)
        dt    = float(times[1] - times[0]) if nbins > 1 else 1.0

        series   = self._select_display_series(data, evt_idx)
        amp_mode = series["amp_mode"]
        units    = series["wave_units"]
        unit_lbl = series["metric_unit"]

        # Metrics: the collected charge on the collecting electrode, and this
        # event's cascade gains — which is what a two-stage stack is read on.
        coll = self._collecting_electrode(ids)
        if coll:
            q = float(-np.sum(series["series"][coll]["evt"]) * dt)
            self.wave_qa_title_lbl.setText(f"{ELECTRODE_LABELS[coll]} [{unit_lbl}]:")
            self.wave_qa_lbl.setText(f"{q:.4g}")
        else:
            self.wave_qa_title_lbl.setText(f"{ELECTRODE_LABELS[ids[0]]} [{unit_lbl}]:")
            self.wave_qa_lbl.setText(f"{float(np.sum(series['series'][ids[0]]['evt']) * dt):.4g}")

        def _evt_scalar(key):
            arr = data.get(key)
            return float(arr[evt_idx]) if arr is not None and evt_idx < len(arr) else float("nan")

        g1, g2 = _evt_scalar("gain_thgem1"), _evt_scalar("gain_thgem2")
        tr     = _evt_scalar("transfer_eff")
        self.wave_qc_title_lbl.setText("Gain G₁ · G₂:")
        self.wave_qc_lbl.setText(f"{g1:.3g} · {g2:.3g}")
        self.wave_ratio_title_lbl.setText("Transfer ε:")
        self.wave_ratio_lbl.setText(f"{tr:.3g}")

        # Optional e⁻/ion component overlay (current mode only)
        has_split = any("e" in data["elec"][e] for e in ids)
        self.wave_split_cb.setEnabled(not amp_mode and has_split)
        split = self.wave_split_cb.isChecked() and not amp_mode and has_split
        if self.wave_split_cb.isChecked() and not has_split:
            if not getattr(self, "_warned_no_split", False):
                self.append_log(
                    "[GUI] This ROOT file has no e⁻/ion component branches — overlay disabled.")
                self._warned_no_split = True

        try:
            import ROOT  # noqa: PLC0415
            ROOT.gROOT.SetBatch(False)

            self._root_canvas = self._ensure_canvas(
                "_root_canvas", "dthgem_waveforms", "Double-THGEM Waveforms", 950, 700)

            self._root_canvas.Clear()
            ncols = 1 if len(ids) <= 3 else 2
            nrows = (len(ids) + ncols - 1) // ncols
            self._root_canvas.Divide(ncols, nrows)
            self._root_objects.clear()   # release previous objects

            for pad_idx, eid in enumerate(ids, start=1):
                ser = series["series"][eid]
                self._root_canvas.cd(pad_idx)
                ROOT.gPad.SetGrid()
                ga = ROOT.TGraph(nbins, times, ser["evt"])
                ga.SetTitle(
                    f"{ELECTRODE_LABELS[eid]} - {label}, event {evt_idx + 1};"
                    f"Time [ns];{units}"
                )
                ga.SetLineColor(electrode_color(eid))
                ga.SetLineWidth(2)
                gm = ROOT.TGraph(nbins, times, ser["mean"])
                gm.SetLineColor(ROOT.kGray + 1)
                gm.SetLineWidth(1)
                gm.SetLineStyle(2)    # dashed mean
                ga.Draw("AL")
                gm.Draw("L same")
                leg = ROOT.TLegend(0.65, 0.70, 0.88, 0.88)
                leg.AddEntry(ga, "this event", "L")
                leg.AddEntry(gm, "mean",       "L")
                if split and ser["e"] is not None:
                    ge = ROOT.TGraph(nbins, times, ser["e"])
                    ge.SetLineColor(ROOT.kGreen + 2)
                    ge.SetLineWidth(1)
                    gi = ROOT.TGraph(nbins, times, ser["i"])
                    gi.SetLineColor(ROOT.kMagenta + 1)
                    gi.SetLineWidth(1)
                    ge.Draw("L same")
                    gi.Draw("L same")
                    leg.AddEntry(ge, "e^{-} component", "L")
                    leg.AddEntry(gi, "ion component",   "L")
                    self._root_objects.extend([ge, gi])
                leg.SetBorderSize(0)
                leg.Draw()
                self._root_objects.extend([ga, gm, leg])

            self._root_canvas.Update()

        except Exception as exc:  # noqa: BLE001
            self.append_log(f"[GUI] ROOT canvas error: {exc}")

    # ── Integrals (cumulative integral of the displayed mode) ─────────────────

    def _on_charge_dist_changed(self, index: int):
        dist_label = self.charge_dist_combo.currentText()
        xpos_dict  = self._waveform_data.get(dist_label, {})

        # Rebuild xpos combo for this distance
        self.charge_xpos_combo.blockSignals(True)
        self.charge_xpos_combo.clear()
        for xp in self._sorted_xpos(xpos_dict):
            self.charge_xpos_combo.addItem(xp)
        self.charge_xpos_combo.blockSignals(False)

        # Sync wave tab (blocked)
        self.wave_dist_combo.blockSignals(True)
        self.wave_dist_combo.setCurrentIndex(index)
        self.wave_dist_combo.blockSignals(False)
        self._rebuild_wave_xpos()

        self._on_charge_xpos_changed(0)

    def _on_charge_xpos_changed(self, index: int):
        dist_label = self.charge_dist_combo.currentText()
        xpos_label = self.charge_xpos_combo.currentText()
        data = self._waveform_data.get(dist_label, {}).get(xpos_label)
        if data is None:
            return
        n = len(data["elec"][data["ids"][0]]["sig"])
        self.charge_event_slider.blockSignals(True)
        self.charge_event_slider.setMaximum(max(0, n - 1))
        self.charge_event_slider.setValue(0)
        self.charge_event_slider.blockSignals(False)
        self.charge_event_label.setText(f"1 / {n}")
        # Sync wave xpos (blocked) and update its slider
        self.wave_xpos_combo.blockSignals(True)
        self.wave_xpos_combo.setCurrentIndex(index)
        self.wave_xpos_combo.blockSignals(False)
        self._sync_wave_slider()
        self._update_charge_plot()

    def _update_charge_plot(self):
        """Draw cumulative integrals of the displayed waveform mode in a ROOT TCanvas."""
        dist_label = self.charge_dist_combo.currentText()
        xpos_label = self.charge_xpos_combo.currentText()
        data  = self._waveform_data.get(dist_label, {}).get(xpos_label)
        label = f"{dist_label}  x={xpos_label}" if xpos_label != "—" else dist_label
        if data is None:
            return

        evt_idx = self.charge_event_slider.value()
        ids     = data["ids"]
        n       = len(data["elec"][ids[0]]["sig"])
        self.charge_event_label.setText(f"{evt_idx + 1} / {n}")

        times  = data["times"].astype("f8")
        series = self._select_display_series(data, evt_idx)
        nbins  = len(times)
        dt     = float(times[1] - times[0]) if nbins > 1 else 1.0
        coll   = self._collecting_electrode(ids)

        try:
            import ROOT  # noqa: PLC0415
            ROOT.gROOT.SetBatch(False)

            self._charge_canvas = self._ensure_canvas(
                "_charge_canvas", "dthgem_charges", "Double-THGEM Integrals", 950, 700)

            self._charge_canvas.Clear()
            ncols = 1 if len(ids) <= 3 else 2
            nrows = (len(ids) + ncols - 1) // ncols
            self._charge_canvas.Divide(ncols, nrows)
            self._charge_objects.clear()

            for pad_idx, eid in enumerate(ids, start=1):
                ser = series["series"][eid]
                # Negate the collecting electrode so its integral runs positive —
                # the same convention as the *_charge_fC branches.
                sign = -1.0 if eid == coll else 1.0
                y_evt  = sign * np.cumsum(ser["evt"]) * dt
                y_mean = sign * np.cumsum(ser["mean"]) * dt

                self._charge_canvas.cd(pad_idx)
                ROOT.gPad.SetGrid()
                ga = ROOT.TGraph(nbins, times, y_evt)
                ga.SetTitle(
                    f"{ELECTRODE_LABELS[eid]} integral - {label}, event {evt_idx + 1};"
                    f"Time [ns];{series['root_integral_units']}"
                )
                ga.SetLineColor(electrode_color(eid))
                ga.SetLineWidth(2)
                gm = ROOT.TGraph(nbins, times, y_mean)
                gm.SetLineColor(ROOT.kGray + 1)
                gm.SetLineWidth(1)
                gm.SetLineStyle(2)
                ga.Draw("AL")
                gm.Draw("L same")
                leg = ROOT.TLegend(0.65, 0.75, 0.88, 0.88)
                leg.AddEntry(ga, "this event", "L")
                leg.AddEntry(gm, "mean",       "L")
                leg.SetBorderSize(0)
                leg.Draw()
                self._charge_objects.extend([ga, gm, leg])

            self._charge_canvas.Update()

        except Exception as exc:  # noqa: BLE001
            self.append_log(f"[GUI] ROOT charge canvas error: {exc}")

    # ── 3D Tracks ──────────────────────────────────────────────────────────────

    def load_track_data(self, root_path: str, run_dir: str):
        """Load per-event track branches and geometry from the ROOT file."""
        try:
            import uproot  # noqa: PLC0415
        except ImportError:
            self.append_log("[GUI] uproot not available — 3D Tracks tab disabled")
            return

        self._track_data.clear()
        self._track_geom = None
        self._tracks_canvas  = None   # force recreation for the new run
        self._trk_zoom_scale = 1.0
        self._trk_view_phi   = 32.0
        self._trk_view_theta = 30.0
        self._trk_pan_x = 0.0
        self._trk_pan_y = 0.0
        self._trk_pan_z = 0.0
        self.trk_dist_combo.blockSignals(True)
        self.trk_dist_combo.clear()
        self.trk_xpos_combo.blockSignals(True)
        self.trk_xpos_combo.clear()

        # Geometry comes from run_config.json written by the binary
        cfg_path = Path(run_dir) / "run_config.json"
        if cfg_path.exists():
            try:
                with open(cfg_path) as f:
                    rc = json.load(f)
                g  = rc.get("geometry", {})
                dv = rc.get("derived", {})
                # dthgem_sim echoes the whole resolved stack under "derived", so the
                # GUI never re-derives geometry from the config panel (which may
                # have been edited since the run) and cannot drift out of sync.
                self._track_geom = {
                    "pitch_cm":    dv.get("pitch_cm", g.get("hole_pitch_um", 800.0) * 1e-4),
                    "cell_x_cm":   dv.get("cell_x_cm"),
                    "cell_y_cm":   dv.get("cell_y_cm"),
                    "n_holes_x":   int(dv.get("n_holes_x", 1)),
                    "hole_x_thgem1_cm": dv.get("hole_x_thgem1_cm", [0.0]),
                    "hole_x_thgem2_cm": dv.get("hole_x_thgem2_cm", [0.0]),
                    "z_wire_cm":   dv.get("z_wire_cm"),
                    "r_wire_cm":   dv.get("r_wire_cm", 25e-4),
                    "z_anode_cm":  dv.get("z_anode_cm"),
                    "z_min_cm":    dv.get("z_min_cm"),
                    "z_max_cm":    dv.get("z_max_cm"),
                    "anode_enabled": bool(dv.get("anode_enabled", True)),
                    "thgem1":      dv.get("thgem1", {}),
                    "thgem2":      dv.get("thgem2", {}),
                }
            except Exception as exc:  # noqa: BLE001
                self.append_log(f"[GUI] run_config.json read error: {exc}")

        if not Path(root_path).exists():
            self.trk_dist_combo.blockSignals(False)
            return

        try:
            with uproot.open(root_path) as f:
                # Folder names: dist_0p1mm_x0p18mm  (or dist_0p1mm for old files)
                all_keys = sorted({
                    k.split("/")[0] for k in f.keys(cycle=False)
                    if k.split("/")[0].startswith("dist_")
                })
                for key in all_keys:
                    rest = key.removeprefix("dist_")
                    dist_raw, sep, xpos_raw = rest.partition("_x")
                    dist_label = "—" if dist_raw == "rnd" else dist_raw.replace("p", ".").replace("mm", " mm")
                    xpos_label = (xpos_raw.replace("p", ".").replace("mm", " mm")
                                  if sep else "—")
                    try:
                        tree = f[f"{key}/t_signals"]
                        if "primary_x" not in tree.keys():
                            continue   # pre-feature ROOT file — skip silently
                        data_dict = {
                            "primary_x": tree["primary_x"].array(library="np"),
                            "primary_y": tree["primary_y"].array(library="np"),
                            "primary_z": tree["primary_z"].array(library="np"),
                            "cloud_x":   tree["cloud_x"].array(library="np"),
                            "cloud_y":   tree["cloud_y"].array(library="np"),
                            "cloud_z":   tree["cloud_z"].array(library="np"),
                            "ion_x":     tree["ion_x"].array(library="np"),
                            "ion_y":     tree["ion_y"].array(library="np"),
                            "ion_z":     tree["ion_z"].array(library="np"),
                            "ion_npts":  tree["ion_npts"].array(library="np"),
                        }
                        # Avalanche-electron drift lines (added later; older ROOT
                        # files lack them → fall back to empty per-event arrays).
                        n_ev = len(data_dict["primary_x"])
                        if "aval_x" in tree.keys():
                            for br in ("aval_x", "aval_y", "aval_z", "aval_npts"):
                                data_dict[br] = tree[br].array(library="np")
                        else:
                            for br in ("aval_x", "aval_y", "aval_z", "aval_npts"):
                                data_dict[br] = [np.empty(0) for _ in range(n_ev)]
                        self._track_data.setdefault(dist_label, {})[xpos_label] = data_dict
                    except Exception as exc:  # noqa: BLE001
                        self.append_log(f"[GUI] Track load error for {key}: {exc}")
                # Populate dist combo in sorted order (random "—" first)
                for dl in self._sorted_dists(self._track_data.keys()):
                    self.trk_dist_combo.addItem(dl)
        except Exception as exc:  # noqa: BLE001
            self.append_log(f"[GUI] Could not open ROOT file for tracks: {exc}")

        self.trk_dist_combo.blockSignals(False)
        self.trk_xpos_combo.blockSignals(False)
        if self.trk_dist_combo.count():
            self._on_trk_dist_changed(0)
            self._root_timer.start()   # keep tracks window responsive

    def _on_trk_dist_changed(self, index: int):
        dist_label = self.trk_dist_combo.currentText()
        xpos_dict  = self._track_data.get(dist_label, {})

        self.trk_xpos_combo.blockSignals(True)
        self.trk_xpos_combo.clear()
        for xpos_label in sorted(
                xpos_dict.keys(),
                key=lambda s: float(s.replace(" mm", "")) if s != "—" else 0.0):
            self.trk_xpos_combo.addItem(xpos_label)
        self.trk_xpos_combo.blockSignals(False)

        self._on_trk_xpos_changed(0)

    def _on_trk_xpos_changed(self, index: int):
        dist_label = self.trk_dist_combo.currentText()
        xpos_label = self.trk_xpos_combo.currentText()
        data = self._track_data.get(dist_label, {}).get(xpos_label)
        if data is None:
            return
        n = len(data["primary_x"])
        self.trk_event_slider.blockSignals(True)
        self.trk_event_slider.setMaximum(max(0, n - 1))
        self.trk_event_slider.setValue(0)
        self.trk_event_slider.blockSignals(False)
        self.trk_event_label.setText(f"1 / {n}")
        self._update_track_plot()

    def _update_track_plot(self):
        """Render detector geometry and per-event tracks in a ROOT TCanvas."""
        dist_label = self.trk_dist_combo.currentText()
        xpos_label = self.trk_xpos_combo.currentText()
        data = self._track_data.get(dist_label, {}).get(xpos_label)
        if data is None:
            return
        label = f"{dist_label}  x={xpos_label}" if xpos_label != "—" else dist_label

        ev = self.trk_event_slider.value()
        n  = len(data["primary_x"])
        self.trk_event_label.setText(f"{ev + 1} / {n}")

        geom    = self._track_geom or {}
        pitch   = geom.get("pitch_cm", 0.08)
        cell_x  = geom.get("cell_x_cm") or pitch
        cell_y  = geom.get("cell_y_cm") or pitch
        p1      = geom.get("thgem1", {})
        p2      = geom.get("thgem2", {})
        z_wire  = geom.get("z_wire_cm")
        r_wire  = geom.get("r_wire_cm", 25e-4)
        z_anode = geom.get("z_anode_cm") if geom.get("anode_enabled", True) else None
        z_min   = geom.get("z_min_cm", 0.0)
        z_max   = geom.get("z_max_cm", z_wire if z_wire is not None else 0.6)
        # The drift axis is z and the stack runs from the bottom electrode up to
        # the wire plane — unlike the single-plate sibling it is not centred on
        # z = 0, so the view cube is centred on the stack instead of the origin.
        z_centre = 0.5 * (z_min + z_max)
        gap      = 0.5 * max(z_max - z_min, 1e-3)
        x_half   = 1.5 * cell_x
        max_half = max(x_half, gap)

        try:
            import ROOT  # noqa: PLC0415
            ROOT.gROOT.SetBatch(False)

            self._tracks_canvas = self._ensure_canvas(
                "_tracks_canvas", "dthgem_tracks", "Double-THGEM 3D Tracks", 900, 700)

            self._tracks_canvas.cd()
            self._tracks_canvas.Clear()
            self._tracks_objects.clear()
            self._tracks_canvas.SetPhi(self._trk_view_phi)
            self._tracks_canvas.SetTheta(self._trk_view_theta)

            # TH3F frame — defines axes and 3D coordinate range
            s  = self._trk_zoom_scale
            px = self._trk_pan_x
            py = self._trk_pan_y
            pz = z_centre + self._trk_pan_z
            frame = ROOT.TH3F(
                "trk_frame",
                f"Double-THGEM 3D Tracks - {label}, event {ev + 1};"
                "x [cm];y [cm];z [cm]",
                1, px - max_half * s, px + max_half * s,
                1, py - max_half * s, py + max_half * s,
                1, pz - max_half * s, pz + max_half * s,
            )
            frame.SetStats(0)
            # Dynamic margins: make the inner pad area square so ROOT maps the
            # equal-range 3D cube without horizontal stretch, regardless of the
            # actual Qt-determined canvas pixel size.
            _cw = self._tracks_canvas.GetWw() or 900
            _ch = self._tracks_canvas.GetWh() or 700
            _top, _bottom = 0.05, 0.10
            _ih  = _ch * (1.0 - _top - _bottom)         # inner height in px
            _lr  = max(0.18, 1.0 - _ih / _cw)           # left+right fraction needed
            self._tracks_canvas.SetTopMargin(_top)
            self._tracks_canvas.SetBottomMargin(_bottom)
            self._tracks_canvas.SetLeftMargin(_lr * 0.55)   # more left for y-label
            self._tracks_canvas.SetRightMargin(_lr * 0.45)
            # Push all axis titles away from their axis lines.
            frame.GetXaxis().SetTitleOffset(1.6)
            frame.GetYaxis().SetTitleOffset(2.5)
            frame.GetZaxis().SetTitleOffset(1.6)
            frame.Draw()
            self._tracks_objects.append(frame)

            # The wireframe drawers live on _GeoView, shared with the Geometry
            # tab.  budget=0: this tab draws whatever the geometry needs, with
            # no reduction ladder.  Passing the centre explicitly also fixes a
            # latent bug in the closures this replaces: they captured px/py/pz,
            # which are rebound below to the primary track's coordinate arrays.
            view = _GeoView(ROOT, self._tracks_objects, (px, py, pz),
                            max_half * s, cell_x, cell_y, pitch,
                            n_holes=self._trk_n_holes)

            # Bounding electrode planes.
            view.draw_plane_z(z_wire, ROOT.kCyan - 7)      # wire cathode (top)
            if z_anode is not None:
                view.draw_plane_z(z_anode, ROOT.kRed - 7)  # anode pad (bottom)

            # The wire cathode itself: one wire per cell, running along y.
            if z_wire is not None and pz - max_half * s <= z_wire <= pz + max_half * s:
                for xw in (geom.get("wire_x_cm") or [0.0]):
                    for i in view.tile_range():
                        view.draw_wire_y(xw + i * cell_x, z_wire, r_wire,
                                         ROOT.kCyan + 2, 0.9)

            # The two multiplying stages, in distinct colours so a staggered
            # second plate is visibly offset from the first.
            view.draw_plate(p1, geom.get("hole_x_thgem1_cm", [0.0]), ROOT.kOrange + 7)
            view.draw_plate(p2, geom.get("hole_x_thgem2_cm", [0.0]), ROOT.kAzure + 7)

            # ── Primary electron drift (blue) ─────────────────────────────────
            px = np.asarray(data["primary_x"][ev])
            py = np.asarray(data["primary_y"][ev])
            pz = np.asarray(data["primary_z"][ev])
            # No Python-level clipping — always draw the full track so it
            # remains visible at any zoom level. ROOT's 3D→2D projector handles
            # clipping at the pad boundary automatically.
            if len(px) >= 2:
                view.pl3(px, py, pz, ROOT.kBlue + 1, 2, alpha=0.65)

            # ── Avalanche cloud (orange markers) ──────────────────────────────
            cx_ = np.asarray(data["cloud_x"][ev])
            cy_ = np.asarray(data["cloud_y"][ev])
            cz_ = np.asarray(data["cloud_z"][ev])
            if len(cx_) > 0:
                p = np.empty(3 * len(cx_), "f4")
                p[0::3] = cx_; p[1::3] = cy_; p[2::3] = cz_
                mrk = ROOT.TPolyMarker3D(len(cx_), p, 7)
                mrk.SetMarkerColorAlpha(ROOT.kOrange + 1, 0.50)
                mrk.SetMarkerSize(0.4)
                mrk.Draw("SAME")
                self._tracks_objects.append(mrk)

            # ── Avalanche-electron transport (orange drift lines) ─────────────
            # Draw the first self._trk_n_aval_paths stored secondary drift lines so
            # the cascade's transport through the hole to the anode is visible.
            av_x = np.asarray(data["aval_x"][ev])
            av_y = np.asarray(data["aval_y"][ev])
            av_z = np.asarray(data["aval_z"][ev])
            av_np = np.asarray(data["aval_npts"][ev])
            n_draw = min(int(self._trk_n_aval_paths), len(av_np))
            off = 0
            for k in range(len(av_np)):
                n_seg = int(av_np[k])
                if k < n_draw and n_seg >= 2:
                    xs = av_x[off:off + n_seg]
                    ys = av_y[off:off + n_seg]
                    zs = av_z[off:off + n_seg]
                    for _seg in view.clip_track(xs, ys, zs):
                        view.pl3(*_seg, ROOT.kOrange + 1, 1, alpha=0.40)
                off += n_seg

            # ── Ion drift paths (colour-coded by destination) ─────────────────
            ion_x = np.asarray(data["ion_x"][ev])
            ion_y = np.asarray(data["ion_y"][ev])
            ion_z = np.asarray(data["ion_z"][ev])
            inpts = np.asarray(data["ion_npts"][ev])
            tol   = 0.05 * gap
            off   = 0
            for n_seg in inpts:
                xs = ion_x[off:off + n_seg]
                ys = ion_y[off:off + n_seg]
                zs = ion_z[off:off + n_seg]
                off += n_seg
                if len(ys) < 2:
                    # single start-point: ion immediately absorbed — draw as marker
                    if len(ys) == 1:
                        pt = np.array([float(xs[0]), float(ys[0]), float(zs[0])], "f4")
                        dot = ROOT.TPolyMarker3D(1, pt, 7)
                        dot.SetMarkerColorAlpha(ROOT.kGray + 2, 0.5)
                        dot.SetMarkerSize(0.3)
                        dot.Draw("SAME")
                        self._tracks_objects.append(dot)
                    continue
                z_end = float(zs[-1])
                if z_wire is not None and abs(z_end - z_wire) <= tol:
                    col = ROOT.kGreen + 2    # → wire cathode (ions drift up)
                elif z_anode is not None and abs(z_end - z_anode) <= tol:
                    col = ROOT.kMagenta      # → anode pad
                else:
                    col = ROOT.kGray + 1     # absorbed on a plate / out of window
                for _seg in view.clip_track(xs, ys, zs):
                    view.pl3(*_seg, col, 1, alpha=0.55)

            # ── Legend ────────────────────────────────────────────────────────
            self._trk_legend_objects.clear()

            def _mk_line(color: int, width: int = 1) -> object:
                ln = ROOT.TLine()
                ln.SetLineColor(color)
                ln.SetLineWidth(width)
                return ln

            def _mk_marker(color: int) -> object:
                mk = ROOT.TMarker()
                mk.SetMarkerColor(color)
                mk.SetMarkerStyle(7)
                mk.SetMarkerSize(1.2)
                return mk

            _leg_proxies = [
                (_mk_line(ROOT.kBlue + 1, 2),  "Primary e^{-}",           "L"),
                (_mk_marker(ROOT.kOrange + 1), "Avalanche e^{-} (birth)", "P"),
                (_mk_line(ROOT.kOrange + 1),   "Avalanche e^{-} (path)",  "L"),
                (_mk_line(ROOT.kGreen + 2),    "Ion #rightarrow wires",   "L"),
                (_mk_line(ROOT.kMagenta),      "Ion #rightarrow anode",   "L"),
                (_mk_line(ROOT.kGray + 1),     "Ion (absorbed)",          "L"),
                (_mk_line(ROOT.kOrange + 7),   "THGEM 1 holes",           "L"),
                (_mk_line(ROOT.kAzure + 7),    "THGEM 2 holes",           "L"),
                (_mk_line(ROOT.kCyan + 2),     "Cathode wires",           "L"),
                (_mk_line(ROOT.kRed - 7, 2),   "Anode plane",             "L"),
            ]
            leg = ROOT.TLegend(0.70, 0.56, 0.99, 0.97)
            leg.SetBorderSize(0)
            leg.SetFillColorAlpha(ROOT.kWhite, 0.75)
            leg.SetTextSize(0.024)
            for _proxy, _label, _opt in _leg_proxies:
                leg.AddEntry(_proxy, _label, _opt)
            leg.Draw()
            self._trk_legend_objects = [leg] + [p for p, _, _ in _leg_proxies]
            # ──────────────────────────────────────────────────────────────────

            self._tracks_canvas.Update()

        except Exception as exc:  # noqa: BLE001
            self.append_log(f"[GUI] ROOT 3D tracks error: {exc}")


    # ── Geometry tab ───────────────────────────────────────────────────────

    def load_geometry(self, run_dir: str) -> bool:
        """Cache <run_dir>/run_config.json for the Geometry tab.

        The tab's source is a run on disk, so any earlier run is inspectable
        without re-solving.  "derived" is the authority for every geometric and
        electrical number; the raw "geometry" block is consulted only for the
        three things "derived" does not echo (the dielectric name,
        periodic_copies and the grid node counts).

        Caches only — drawing is left to _update_geometry_plot, so a finished
        run does not pop a ROOT window in front of whatever the user is doing.
        """
        cfg_path = Path(run_dir) / "run_config.json"
        if not cfg_path.exists():
            self.append_log(f"[GUI] No run_config.json in {run_dir}")
            return False
        try:
            with cfg_path.open("r", encoding="utf-8") as fh:
                cfg = json.load(fh)
        except Exception as exc:  # noqa: BLE001
            self.append_log(f"[GUI] Could not read {cfg_path}: {exc}")
            return False
        dv = cfg.get("derived") or {}
        if dv.get("z_max_cm") is None or not dv.get("thgem1"):
            self.append_log(f"[GUI] {cfg_path} has no usable 'derived' block "
                            "(written by an older binary?)")
            return False

        self._geo_cfg  = cfg
        self._geo_geom = dv
        self._geo_run_label   = Path(run_dir).name
        self._geo_last_run_dir = str(run_dir)
        self._geo_zoom_scale  = 1.0
        self._geo_pan_x = self._geo_pan_y = self._geo_pan_z = 0.0
        anode = "anode" if dv.get("anode_enabled", True) else "no anode"
        self.geo_source_label.setText(
            f"{self._geo_run_label}  ·  2 × THGEM + wire cathode, {anode}  ·  cell "
            f"{dv.get('cell_x_cm', 0) * 1e4:.0f} × "
            f"{dv.get('cell_y_cm', 0) * 1e4:.0f} µm")
        self.geo_last_btn.setEnabled(True)
        self._geo_update_cut_pos()
        return True

    def _on_geo_load_run(self):
        start = str(DTHGEM_DIR / "results")
        if not Path(start).exists():
            start = str(DTHGEM_DIR)
        d = QFileDialog.getExistingDirectory(self, "Open run directory", start)
        if not d:
            return
        if self.load_geometry(d):
            self._update_geometry_plot()
        else:
            QMessageBox.warning(
                self, "No geometry",
                f"{d}\n\nhas no readable run_config.json with a 'derived' block.")

    def _geo_refresh_if_live(self):
        """Redraw only if the canvas is already open or the tab is current."""
        if self._geo_canvas is not None or self.currentIndex() == self._tab_geometry:
            self._update_geometry_plot()

    def _on_geo_use_last_run(self):
        if self._geo_last_run_dir and self.load_geometry(self._geo_last_run_dir):
            self._update_geometry_plot()

    def _geo_cut_extent(self):
        """(lo, hi) of the tiled geometry along the cut axis, in cm.

        Deliberately the geometry extent and not the view cube: mapping the
        slider to the cube would make the plane walk whenever you zoom or pan.
        """
        dv = self._geo_geom or {}
        n  = max(1, int(self._geo_n_holes))
        if self._geo_cut_axis == "z":
            return dv.get("z_min_cm", 0.0), dv.get("z_max_cm", 1.0)
        cell = (dv.get("cell_x_cm") if self._geo_cut_axis == "x"
                else dv.get("cell_y_cm")) or dv.get("pitch_cm", 0.1)
        return -0.5 * n * cell, 0.5 * n * cell

    def _geo_update_cut_pos(self):
        if self._geo_cut_axis is None:
            self.geo_cut_label.setText("—")
            return
        lo, hi = self._geo_cut_extent()
        self._geo_cut_pos = lo + self._geo_cut_frac * (hi - lo)
        sign = "≥" if self._geo_cut_keep > 0 else "≤"
        self.geo_cut_label.setText(
            f"{self._geo_cut_axis} {sign} {self._geo_cut_pos * 1e4:+.1f} µm")

    def _on_geo_cut_axis_changed(self, _idx: int):
        txt = self.geo_cut_combo.currentText()
        self._geo_cut_axis = None if txt == "off" else txt
        on = self._geo_cut_axis is not None
        self.geo_cut_slider.setEnabled(on)
        self.geo_flip_btn.setEnabled(on)
        self._geo_update_cut_pos()
        self._geo_refresh_if_live()

    def _on_geo_cut_moved(self, value: int):
        self._geo_cut_frac = value / 1000.0
        self._geo_update_cut_pos()
        self._geo_refresh_if_live()

    def _on_geo_flip_cut(self):
        self._geo_cut_keep = -self._geo_cut_keep
        self._geo_update_cut_pos()
        self._geo_refresh_if_live()

    def _on_geo_toggle(self, attr: str, on: bool):
        setattr(self, attr, bool(on))
        self._geo_refresh_if_live()

    def _on_geo_cells_changed(self, value: int):
        self._geo_n_holes = int(value)
        self._geo_update_cut_pos()      # the x/y extent scales with the tiling
        self._geo_refresh_if_live()

    def _geo_adjust_zoom(self, factor: float) -> None:
        self._geo_zoom_scale = max(0.005, min(20.0, self._geo_zoom_scale * factor))
        self._geo_refresh_if_live()

    def _geo_preset_view(self, phi: float, theta: float,
                         reset_zoom: bool = False) -> None:
        self._geo_view_phi   = phi
        self._geo_view_theta = theta
        if reset_zoom:
            self._geo_zoom_scale = 1.0
            self._geo_pan_x = self._geo_pan_y = self._geo_pan_z = 0.0
        self._geo_refresh_if_live()

    def _geo_pan(self, axis: str, direction: int) -> None:
        dv = self._geo_geom or {}
        cell_x = dv.get("cell_x_cm") or dv.get("pitch_cm", 0.08)
        z_min  = dv.get("z_min_cm", 0.0)
        z_max  = dv.get("z_max_cm", 0.6)
        max_half = max(1.5 * cell_x, 0.5 * max(z_max - z_min, 1e-3))
        step = max_half * self._geo_zoom_scale * 0.3 * direction
        if   axis == "x": self._geo_pan_x += step
        elif axis == "y": self._geo_pan_y += step
        else:             self._geo_pan_z += step
        self._geo_refresh_if_live()

    def _geo_pick_detail(self, dv):
        """Walk the reduction ladder until the projected count fits the budget.

        Returns (n_cells, s_cyl, s_wire, estimate, note).  Never silently draws
        something other than what is configured: the note is surfaced in the Qt
        status label, the canvas annotation and the log.
        """
        n_want = max(1, int(self._geo_n_holes))
        note, s_cyl, s_wire, n_try, est = "", 12, 8, n_want, 0
        for note, s_cyl, s_wire, scale in _GEO_REDUCTION_LADDER:
            n_try = max(1, int(round(n_want * scale))) if scale else 1
            est = _GeoView.estimate_objects(dv, n_try, s_cyl, s_wire,
                                            True, self._geo_show_copies)
            if est <= _GEO_OBJECT_BUDGET:
                break
        return n_try, s_cyl, s_wire, est, (note if (note or n_try != n_want) else "")

    def _update_geometry_plot(self):
        """Draw the resolved stack into the Geometry canvas."""
        dv = self._geo_geom
        if not dv:
            return
        cfg = self._geo_cfg or {}
        n_cells, s_cyl, s_wire, est, note = self._geo_pick_detail(dv)
        reduced = bool(note) or n_cells != self._geo_n_holes
        notes = []
        if reduced:
            msg = (f"reduced: {note or 'tiling'}; cells "
                   f"{self._geo_n_holes} → {n_cells}")
            self.append_log(f"[GUI] Geometry: {msg} "
                            f"(projected {est} / {_GEO_OBJECT_BUDGET} primitives)")

        cell_x = dv.get("cell_x_cm") or dv.get("pitch_cm", 0.08)
        cell_y = dv.get("cell_y_cm") or dv.get("pitch_cm", 0.08)
        pitch  = dv.get("pitch_cm", cell_y)
        z_min  = dv.get("z_min_cm", 0.0)
        z_max  = dv.get("z_max_cm", 0.6)
        z_wire = dv.get("z_wire_cm")
        r_wire = dv.get("r_wire_cm", 25e-4)
        z_anode = dv.get("z_anode_cm")
        z_centre = 0.5 * (z_min + z_max)
        max_half = max(1.5 * cell_x, 0.5 * max(z_max - z_min, 1e-3))

        try:
            import ROOT  # noqa: PLC0415
            ROOT.gROOT.SetBatch(ROOT.gROOT.IsBatch())
            canvas = self._ensure_canvas("_geo_canvas", "dthgem_geometry",
                                         "Double-THGEM Geometry", 1200, 760)
            # This tab can be the first canvas opened in a session, so it has to
            # start the ROOT event pump itself.  QTimer.start() is idempotent.
            self._root_timer.start()
            canvas.cd()
            canvas.Clear()
            self._geo_objects.clear()
            self._geo_legend_objects.clear()

            # Two pads, not one pad with a right margin: ROOT projects a 3D
            # TView across the whole pad and ignores its margins, so an
            # annotation column drawn in NDC on the same pad ends up *under* the
            # cube.  A dedicated text pad is the only way to reserve the space.
            cw = canvas.GetWw() or 1200
            ch = canvas.GetWh() or 760
            labels = self._geo_show_labels and cw >= 820
            split  = 0.68 if labels else 1.0
            pad3d = ROOT.TPad("geo_pad3d", "", 0.0, 0.0, split, 1.0)
            pad3d.SetFillColor(0)
            pad3d.SetBorderMode(0)
            pad3d.Draw()
            self._geo_objects.append(pad3d)
            if labels:
                padtxt = ROOT.TPad("geo_padtxt", "", split, 0.0, 1.0, 1.0)
                padtxt.SetFillColor(0)
                padtxt.SetBorderMode(0)
                padtxt.Draw()
                self._geo_objects.append(padtxt)
            else:
                padtxt = None
            pad3d.cd()
            pad3d.SetPhi(self._geo_view_phi)
            pad3d.SetTheta(self._geo_view_theta)

            s  = self._geo_zoom_scale
            vx = self._geo_pan_x
            vy = self._geo_pan_y
            vz = z_centre + self._geo_pan_z
            hr = max_half * s

            frame = ROOT.TH3F(
                "geo_frame",
                f"Double-THGEM geometry - {self._geo_run_label};"
                "x [cm];y [cm];z [cm]",
                1, vx - hr, vx + hr,
                1, vy - hr, vy + hr,
                1, vz - hr, vz + hr,
            )
            frame.SetStats(0)
            frame.SetDirectory(0)   # owned by _geo_objects, not gDirectory

            # Square the 3D pad's inner area so ROOT maps the equal-range cube
            # without horizontal stretch, whatever size Qt gave the window.
            pw = cw * split
            m_top, m_bot = 0.06, 0.10
            inner_h = ch * (1.0 - m_top - m_bot)
            m_lr    = max(0.16, 1.0 - inner_h / pw)
            pad3d.SetTopMargin(m_top)
            pad3d.SetBottomMargin(m_bot)
            pad3d.SetLeftMargin(m_lr * 0.55)
            pad3d.SetRightMargin(m_lr * 0.45)
            frame.GetXaxis().SetTitleOffset(1.6)
            frame.GetYaxis().SetTitleOffset(2.5)
            frame.GetZaxis().SetTitleOffset(1.6)
            frame.Draw()
            self._geo_objects.append(frame)

            view = _GeoView(ROOT, self._geo_objects, (vx, vy, vz), hr,
                            cell_x, cell_y, pitch, n_holes=n_cells,
                            cut_axis=self._geo_cut_axis,
                            cut_pos=self._geo_cut_pos,
                            cut_keep=self._geo_cut_keep,
                            s_cyl=s_cyl, s_wire=s_wire,
                            budget=_GEO_OBJECT_BUDGET)
            try:
                # The wire-cathode plane bounds the stack in z; the anode
                # only exists when it was enabled, and without it plate 2's
                # bottom copper is both the reference and the lower boundary.
                view.draw_plane_z(z_wire, geo_color("wire_cathode"), 2)
                if dv.get("anode_enabled", True):
                    view.draw_plane_z(z_anode, geo_color("anode"), 2)
                if z_wire is not None and vz - hr <= z_wire <= vz + hr:
                    for xw in (dv.get("wire_x_cm") or [0.0]):
                        for i in view.tile_range():
                            view.draw_wire_y(xw + i * cell_x, z_wire, r_wire,
                                             geo_color("wire_cathode"), 0.9)
                # Each plate on its own hole lattice, so a staggered THGEM 2 is
                # visibly offset from THGEM 1 rather than redrawn on its lattice.
                for key, xkey in (("thgem1", "hole_x_thgem1_cm"),
                                  ("thgem2", "hole_x_thgem2_cm")):
                    view.draw_plate(dv.get(key, {}),
                                    dv.get(xkey, [0.0]),
                                    geo_color(f"{key}_diel"), split=True,
                                    col_cu_top=geo_color(f"{key}_top"),
                                    col_cu_bot=geo_color(f"{key}_bottom"))
                if self._geo_show_copies:
                    view.draw_copy_footprints(z_min, z_max, geo_color("copies"),
                                              geo_style("copies"))
                if self._geo_show_cell:
                    view.draw_cell_box(z_min, z_max, geo_color("cell"), 3)
                view.draw_cut_plane(geo_color("cut"), geo_style("cut"))
            except _BudgetExceeded as exc:
                notes.append((f"drawing truncated at {exc}", True))

            # Report what was actually drawn, not what was projected — the
            # estimator is a budgeting tool, not a measurement.  view.n_obj
            # counts geometry only; the annotation TLatex rows are not in it.
            self._geo_last_n_obj = view.n_obj
            if reduced:
                txt = (f"reduced: {note or 'tiling'}; cells "
                       f"{self._geo_n_holes} → {n_cells}  ·  "
                       f"{view.n_obj} primitives (budget {_GEO_OBJECT_BUDGET})")
                notes.insert(0, (txt.replace("→", "#rightarrow"), True))
                self.geo_status.setStyleSheet("color: #c0392b; font-size: 11px;")
            else:
                txt = f"{view.n_obj} primitives"
                notes.insert(0, (txt, False))
                self.geo_status.setStyleSheet("color: grey; font-size: 11px;")
            self.geo_status.setText(txt)

            if padtxt is not None:
                # The annotation column carries the colours on its own rows, so
                # a separate legend would only duplicate it in smaller type.
                padtxt.cd()
                self._draw_geo_labels(padtxt, cw, ch, split, dv, cfg, notes)
            else:
                pad3d.cd()
                self._draw_geo_legend(pad3d, dv)
            canvas.cd()
            canvas.Update()
        except Exception as exc:  # noqa: BLE001
            self.append_log(f"[GUI] ROOT geometry error: {exc}")

    def _draw_geo_labels(self, pad, cw, ch, split, dv, cfg, notes):
        """Dimension + potential column in the canvas's right margin.

        ROOT has no 3D text, and leader lines into a rotating cube would need a
        projection we do not have — so this is a flat NDC block in the reserved
        margin.  No sub-pads: a TPad drawn into a canvas that also gets Clear()ed
        every redraw is a PyROOT double-ownership trap.

        Font 83/103 is Courier at precision 3, i.e. sized in *pixels*, so the
        block neither shrinks with the pad geometry nor misaligns its numeric
        columns.

        Every number comes from the run's own "derived" block.  The gap fields
        are recomputed here as |dV| / dz rather than read from "fields", which
        makes the column a live cross-check of the potential chain: if the two
        ever disagree, the stack is not what the config asked for.
        """
        import ROOT  # noqa: PLC0415
        # Pad-local NDC: the text pad spans (split .. 1) of the canvas width.
        pw  = cw * (1.0 - split)
        fs  = 12 if pw >= 340 else 10
        x_l = 0.02
        x_r = 0.985
        y   = [0.985]
        dy  = (fs * 1.5) / ch

        def row(left, right="", color=ROOT.kBlack, bold=False, gap=0.0):
            y[0] -= gap
            for txt, x, align in ((left, x_l, 12), (right, x_r, 32)):
                if not txt:
                    continue
                t = ROOT.TLatex(x, y[0], txt)
                t.SetNDC(True)
                t.SetTextFont(103 if bold else 83)
                t.SetTextSize(fs)
                t.SetTextColor(color)
                t.SetTextAlign(align)
                t.Draw()
                self._geo_objects.append(t)
            y[0] -= dy

        def um(c):
            return c * 1.0e4
        g   = cfg.get("geometry", {})
        p1  = dv.get("thgem1", {})
        p2  = dv.get("thgem2", {})
        anode_on = dv.get("anode_enabled", True)

        def gap_of(z_hi, z_lo, v_hi, v_lo):
            d = z_hi - z_lo
            return (um(d), abs(v_hi - v_lo) / d * 1e-3) if d > 0 else (0.0, 0.0)

        def plate_rows(tag, pg, key, name):
            """One plate: Cu top, the foil, Cu bottom — with its own numbers."""
            t_cu   = um(pg.get("z_top_cu_top_cm", 0) -
                        (pg.get("z_cen_cm", 0) + pg.get("z_diel_half_cm", 0)))
            t_diel = um(2.0 * pg.get("z_diel_half_cm", 0))
            rim    = um(pg.get("r_cu_cm", 0) - pg.get("r_hole_cm", 0))
            v_t    = dv.get(f"v_{key}_top", 0)
            v_b    = dv.get(f"v_{key}_bot", 0)
            row(f" {name} Cu top",
                f"z {um(pg.get('z_top_cu_top_cm',0)):8.1f} #mum {v_t:+7.0f} V",
                geo_color(f"{key}_top"))
            row(f"   {g.get(key,{}).get('dielectric_material','?')} "
                f"{t_diel:.0f} #mum, Cu {t_cu:.0f}",
                f"#DeltaV {v_t - v_b:+7.0f} V", geo_color(f"{key}_diel"))
            row(f" {name} Cu bottom",
                f"z {um(pg.get('z_bot_cu_bot_cm',0)):8.1f} #mum {v_b:+7.0f} V",
                geo_color(f"{key}_bottom"))
            return rim

        d_dr, e_dr = gap_of(dv.get("z_wire_cm", 0), p1.get("z_top_cu_top_cm", 0),
                            dv.get("v_wire", 0), dv.get("v_thgem1_top", 0))
        d_tr, e_tr = gap_of(p1.get("z_bot_cu_bot_cm", 0), p2.get("z_top_cu_top_cm", 0),
                            dv.get("v_thgem1_bot", 0), dv.get("v_thgem2_top", 0))
        d_in, e_in = gap_of(p2.get("z_bot_cu_bot_cm", 0), dv.get("z_anode_cm", 0),
                            dv.get("v_thgem2_bot", 0), dv.get("v_anode", 0))

        row(f"GEOMETRY  {self._geo_run_label[:26]}", bold=True)
        row(f"2 #times THGEM + wire cathode #upoint cell "
            f"{um(dv.get('cell_x_cm',0)):.0f}#times{um(dv.get('cell_y_cm',0)):.0f} #mum",
            color=ROOT.kGray + 2)

        row("Stack (top #rightarrow bottom)", bold=True, gap=0.5 * dy)
        row(" wire cathode", f"z {um(dv.get('z_wire_cm',0)):8.1f} #mum "
                             f"{dv.get('v_wire',0):+7.0f} V",
            geo_color("wire_cathode"))
        row(f"   drift    {d_dr:7.1f} #mum", f"<E> {e_dr:7.2f} kV/cm")
        rim1 = plate_rows("1", p1, "thgem1", "THGEM 1")
        row(f"   transfer {d_tr:7.1f} #mum", f"<E> {e_tr:7.2f} kV/cm")
        rim2 = plate_rows("2", p2, "thgem2", "THGEM 2")
        if anode_on:
            row(f"   induction{d_in:7.1f} #mum", f"<E> {e_in:7.2f} kV/cm")
            row(" anode pad", f"z {um(dv.get('z_anode_cm',0)):8.1f} #mum "
                              f"{dv.get('v_anode',0):+7.0f} V", geo_color("anode"))
        else:
            row(" no anode", "THGEM 2 Cu bottom = reference", ROOT.kGray + 2)

        row("Lattice", bold=True, gap=0.5 * dy)
        row(f" hole dia. {2*um(p1.get('r_hole_cm',0)):.1f} / "
            f"{2*um(p2.get('r_hole_cm',0)):.1f} #mum", f"rim {rim1:.0f} / {rim2:.0f}")
        row(f" pitch {um(dv.get('pitch_cm',0)):.0f} #mum, "
            f"{dv.get('n_holes_x',1)} hole(s)/cell", "")
        row(" THGEM 1 x = " +
            ", ".join(f"{um(h) + 0.0:.0f}" for h in dv.get("hole_x_thgem1_cm", [0.0])) +
            " #mum", "", geo_color("thgem1_top"))
        row(" THGEM 2 x = " +
            ", ".join(f"{um(h) + 0.0:.0f}" for h in dv.get("hole_x_thgem2_cm", [0.0])) +
            " #mum", "", geo_color("thgem2_top"))
        off_x = um(p2.get("off_x_cm", 0))
        off_y = um(p2.get("off_y_cm", 0))
        if off_x or off_y:
            row(f" THGEM 2 stagger {off_x:+.0f}, {off_y:+.0f} #mum", "",
                geo_color("thgem2_top"))
        row(f" wire dia. {2*um(dv.get('r_wire_cm',0)):.0f} #mum",
            f"pitch {um(dv.get('cell_x_cm',0)):.0f} #mum", geo_color("wire_cathode"))
        row(f" lattice shift {um(dv.get('lattice_shift_cm',0)):.0f} #mum", "")

        # The transport grid is the field the avalanche actually sees; how many
        # nodes land across a plate is the number that decides whether the hole
        # field is resolved at all.
        row("Transport grid", bold=True, gap=0.5 * dy)
        nx, ny, nz = (g.get("grid_nx", 0), g.get("grid_ny", 0), g.get("grid_nz", 0))
        z_span = dv.get("z_max_cm", 0) - dv.get("z_min_cm", 0)
        dx = um(dv.get("cell_x_cm", 0)) / max(1, nx - 1)
        dy_um = um(dv.get("cell_y_cm", 0)) / max(1, ny - 1)
        dz = um(z_span) / max(1, nz - 1)
        row(f" {nx}#times{ny}#times{nz}", f"{nx*ny*nz} nodes")
        row(f" #Delta {dx:.1f} #times {dy_um:.1f} #times {dz:.1f} #mum", "")
        n_plate = (um(p1.get("z_top_cu_top_cm", 0) - p1.get("z_bot_cu_bot_cm", 0))
                   / dz) if dz > 0 else 0.0
        row(" nodes / plate (z)", f"{n_plate:6.2f}",
            ROOT.kRed + 1 if n_plate < 6.0 else ROOT.kBlack)
        n_wire = (2 * um(dv.get("r_wire_cm", 0)) / dx) if dx > 0 else 0.0
        row(" nodes / wire (x)", f"{n_wire:6.2f}",
            ROOT.kRed + 1 if n_wire < 1.0 else ROOT.kBlack)

        row("View", bold=True, gap=0.5 * dy)
        row(" neBEM cell (solved, heavy)", f"pc {g.get('periodic_copies','?')}",
            geo_color("cell"))
        if self._geo_show_copies:
            row(" display copies (tiled, dotted)",
                f"{self._geo_n_holes}#times{self._geo_n_holes}",
                geo_color("copies"))
        if self._geo_cut_axis:
            sgn = "#geq" if self._geo_cut_keep > 0 else "#leq"
            row(f" cut: {self._geo_cut_axis} {sgn} "
                f"{um(self._geo_cut_pos):+.1f} #mum")
        for note, warn in notes:
            row(f" {note}", color=ROOT.kRed + 1 if warn else ROOT.kGray + 2)

    def _on_tab_changed(self, index: int):
        if index == self._tab_geometry and self._geo_geom and self._geo_canvas is None:
            self._update_geometry_plot()

    def _draw_geo_legend(self, pad, dv):
        """Colour key, used when the window is too narrow for the label column."""
        import ROOT  # noqa: PLC0415
        entries = [
            ("wire_cathode",  "Wire cathode"),
            ("thgem1_top",    "THGEM 1 Cu top"),
            ("thgem1_diel",   "THGEM 1 dielectric bore"),
            ("thgem1_bottom", "THGEM 1 Cu bottom (rim)"),
            ("thgem2_top",    "THGEM 2 Cu top"),
            ("thgem2_diel",   "THGEM 2 dielectric bore"),
            ("thgem2_bottom", "THGEM 2 Cu bottom (rim)"),
        ]
        if dv.get("anode_enabled", True):
            entries.append(("anode", "Anode pad"))
        entries += [("cell",   "neBEM cell (solved)"),
                    ("copies", "display copies (tiled)")]
        if self._geo_cut_axis:
            entries.append(("cut", "cut plane"))

        leg = ROOT.TLegend(0.68, 0.02, 0.99, 0.02 + 0.030 * len(entries))
        leg.SetBorderSize(0)
        leg.SetFillColorAlpha(ROOT.kWhite, 0.75)
        leg.SetTextSize(0.024)
        for key, text in entries:
            ln = ROOT.TLine()
            ln.SetLineColor(geo_color(key))
            ln.SetLineStyle(geo_style(key))
            ln.SetLineWidth(3 if key == "cell" else 2)
            leg.AddEntry(ln, text, "L")
            self._geo_legend_objects.append(ln)
        leg.Draw()
        self._geo_legend_objects.append(leg)

    def _trk_adjust_zoom(self, factor: float) -> None:
        """Scale the visible axis range and redraw (factor < 1 = zoom in)."""
        self._trk_zoom_scale = max(0.005, min(20.0, self._trk_zoom_scale * factor))
        self._update_track_plot()

    def _on_trk_holes_changed(self, value: int) -> None:
        """Redraw with an N×N block of holes (display-only)."""
        self._trk_n_holes = int(value)
        self._update_track_plot()

    def _on_trk_n_aval_changed(self, value: int) -> None:
        """Redraw with the given number of avalanche-electron drift lines."""
        self._trk_n_aval_paths = int(value)
        self._update_track_plot()

    def _trk_pan(self, axis: str, direction: int) -> None:
        """Shift the visible centre by 30 % of the current visible half-range."""
        geom    = self._track_geom or {}
        cell_x  = geom.get("cell_x_cm") or geom.get("pitch_cm", 0.08)
        z_min   = geom.get("z_min_cm", 0.0)
        z_max   = geom.get("z_max_cm", 0.6)
        gap     = 0.5 * max(z_max - z_min, 1e-3)
        max_half = max(1.5 * cell_x, gap)        # matches the TH3F frame in _update_track_plot
        step = max_half * self._trk_zoom_scale * 0.3 * direction
        if   axis == "x": self._trk_pan_x += step
        elif axis == "y": self._trk_pan_y += step
        else:             self._trk_pan_z += step
        self._update_track_plot()

    def _trk_preset_view(self, phi: float, theta: float,
                         reset_zoom: bool = False) -> None:
        """Set pad view angles and redraw."""
        self._trk_view_phi   = phi
        self._trk_view_theta = theta
        if reset_zoom:
            self._trk_zoom_scale = 1.0
            self._trk_pan_x = self._trk_pan_y = self._trk_pan_z = 0.0
        self._update_track_plot()

    # ── E-Field ────────────────────────────────────────────────────────────────

    @staticmethod
    def _clone_root(obj):
        """Detach a histogram/graph from its TFile so it survives the file being closed."""
        c = obj.Clone()
        try:
            c.SetDirectory(0)      # TH*; TGraph has no SetDirectory
        except AttributeError:
            pass
        return c

    def _load_run_geometry(self, root_path: str):
        """Read the run's resolved stack from run_config.json's "derived" block.

        The overlays used to re-derive geometry from the config panel, which is
        wrong the moment the panel is edited after a run — and silently so.  The
        binary echoes everything needed, so read that instead.
        """
        cfg_path = Path(root_path).with_name("run_config.json")
        if not cfg_path.exists():
            self._field_geom = None
            return
        try:
            with cfg_path.open("r", encoding="utf-8") as fh:
                self._field_geom = json.load(fh).get("derived", {})
        except Exception as exc:  # noqa: BLE001
            self.append_log(f"[GUI] Could not read run_config.json: {exc}")
            self._field_geom = None

    def load_field_maps(self, root_path: str):
        """Load the neBEM field-map dump (field/ dir) from the run ROOT file."""
        try:
            import ROOT  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            return
        self._load_run_geometry(root_path)
        f = ROOT.TFile.Open(root_path)
        if not f or f.IsZombie():
            return
        try:
            hmag = f.Get("field/h_field_mag")
            hpot = f.Get("field/h_potential")
            hez  = f.Get("field/h_field_ez")
            hex_ = f.Get("field/h_field_ex")
            hmyz = f.Get("field/h_field_mag_yz")     # along the wires
            hpyz = f.Get("field/h_potential_yz")
            gE   = f.Get("field/g_axis_field")
            gV   = f.Get("field/g_axis_potential")
            gE2  = f.Get("field/g_axis_field_p2")    # THGEM 2's own hole axis
            gV2  = f.Get("field/g_axis_potential_p2")
            if not hmag:
                return
            self._field_maps = dict(
                mag=self._clone_root(hmag),
                pot=self._clone_root(hpot) if hpot else None,
                ez=self._clone_root(hez) if hez else None,
                ex=self._clone_root(hex_) if hex_ else None,
                mag_yz=self._clone_root(hmyz) if hmyz else None,
                pot_yz=self._clone_root(hpyz) if hpyz else None,
                axE=self._clone_root(gE) if gE else None,
                axV=self._clone_root(gV) if gV else None,
                axE2=self._clone_root(gE2) if gE2 else None,
                axV2=self._clone_root(gV2) if gV2 else None)
        finally:
            f.Close()
        self._redraw_field()

    def load_weighting_maps(self, root_path: str):
        """Load the neBEM weighting map of every read-out electrode (field/h_wpot_<id>, …).

        Runs produced before the per-electrode weighting solve existed simply have no
        such objects; the tab then stays empty rather than raising.
        """
        try:
            import ROOT  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            return
        f = ROOT.TFile.Open(root_path)
        if not f or f.IsZombie():
            return
        try:
            maps = {}
            for eid in ELECTRODE_IDS:
                hw = f.Get(f"field/h_wpot_{eid}")
                if not hw:
                    continue
                hwe = f.Get(f"field/h_wfield_mag_{eid}")
                gw  = f.Get(f"field/g_axis_wpot_{eid}")
                maps[eid] = dict(
                    wpot=self._clone_root(hw),
                    wmag=self._clone_root(hwe) if hwe else None,
                    axW=self._clone_root(gw) if gw else None)
            if not maps:
                # Older run: clear any map still shown from a previously loaded run.
                self._weighting_maps = None
                self._wfield_objects.clear()
                if self._wfield_root_canvas is not None:
                    self._wfield_root_canvas.Clear()
                    self._wfield_root_canvas.Update()
                self.append_log(
                    "[GUI] This run has no weighting maps — re-run to populate "
                    "the Weighting Field tab.")
                return
            self._weighting_maps = maps
        finally:
            f.Close()
        self._redraw_wfield()

    def _draw_field_canvas(self, attr, cname, ctitle, h2, prof, palette, objects,
                           overlay: bool = True):
        """Draw a TH2 colour map (+ geometry overlay) and an on-axis profile into an
        interactive ROOT canvas — right-click to zoom, rescale the axes, or save."""
        import ROOT  # noqa: PLC0415
        ROOT.gROOT.SetBatch(False)
        canvas = self._ensure_canvas(attr, cname, ctitle, 1150, 540)
        canvas.cd()
        canvas.Clear()
        objects.clear()
        canvas.Divide(2, 1)

        ROOT.gStyle.SetOptStat(0)
        ROOT.gStyle.SetPalette(_ROOT_PALETTE.get(palette, 112))

        canvas.cd(1)
        ROOT.gPad.SetRightMargin(0.16)
        ROOT.gPad.SetLeftMargin(0.13)
        if h2:
            # The dump spans exactly two periodic cells in x, so half the map's
            # x-range is the cell period — read it from the map itself rather than
            # from the config panel, which may have drifted since the run.
            cell_x = (h2.GetXaxis().GetXmax() - h2.GetXaxis().GetXmin()) / 2.0
            if overlay:
                h2 = self._tile_map_x(h2, self._map_n_holes, cell_x)
            h2.Draw("COLZ")
            objects.append(h2)
            if overlay:
                for ln in self._root_geometry_lines(h2, cell_x):
                    ln.Draw("SAME")
                    objects.append(ln)

        canvas.cd(2)
        ROOT.gPad.SetGridx()
        ROOT.gPad.SetGridy()
        ROOT.gPad.SetLeftMargin(0.15)
        if prof:
            prof.SetLineWidth(2)
            prof.SetLineColor(ROOT.kAzure + 2)
            prof.Draw("AL")
            objects.append(prof)

        canvas.Modified()
        canvas.Update()
        return canvas

    def _tile_map_x(self, h2, n_cells, cell_x):
        """Return a copy of the x–z map widened to `n_cells` periodic cells across x.

        The dumped map already spans two full periods, and the field is periodic, so
        this is an exact tiling — not an interpolation.  z binning and the per-cell x
        resolution are preserved (nbinsx scales with the width).

        The map is centred on the reference hole axis, which is not necessarily
        x = 0 (a `wire_between_holes` lattice puts it at half a pitch), so the wrap
        is taken about the map's own centre.
        """
        import ROOT  # noqa: PLC0415
        n = max(1, int(n_cells))
        if cell_x <= 0 or n == 1:
            return h2

        srcx = h2.GetXaxis()
        dx = (srcx.GetXmax() - srcx.GetXmin()) / srcx.GetNbins()   # source x bin width
        xc = 0.5 * (srcx.GetXmin() + srcx.GetXmax())               # reference hole axis
        half = n * cell_x / 2.0
        nx = max(1, int(round(2.0 * half / dx)))                   # preserve resolution
        nz = h2.GetNbinsY()
        zax = h2.GetYaxis()
        wide = ROOT.TH2D(h2.GetName() + "_wide", h2.GetTitle(),
                         nx, xc - half, xc + half, nz, zax.GetXmin(), zax.GetXmax())
        wide.SetDirectory(0)
        wide.GetZaxis().SetTitle(h2.GetZaxis().GetTitle())
        for iz in range(1, nz + 1):
            z = wide.GetYaxis().GetBinCenter(iz)
            jz = zax.FindBin(z)
            for ix in range(1, nx + 1):
                x = wide.GetXaxis().GetBinCenter(ix)
                # wrap x into one period centred on the map's reference axis
                xw = xc + ((x - xc + cell_x / 2.0) % cell_x) - cell_x / 2.0
                wide.SetBinContent(ix, iz, h2.GetBinContent(srcx.FindBin(xw), jz))
        return wide

    def _on_map_holes_changed(self, value: int) -> None:
        """Re-tile both field maps; keep the two 'Holes' spinboxes in sync."""
        self._map_n_holes = int(value)
        for spin in (getattr(self, "ef_holes", None), getattr(self, "wf_holes", None)):
            if spin is not None and spin.value() != self._map_n_holes:
                spin.blockSignals(True)
                spin.setValue(self._map_n_holes)
                spin.blockSignals(False)
        self._redraw_field()
        self._redraw_wfield()

    def _root_geometry_lines(self, h2, cell_x):
        """TLine overlay of the stack: both plates' copper surfaces and hole walls,
        the cathode wires, and the bounding electrode planes.

        Everything comes from the loaded run's own "derived" block, so the overlay
        always describes the run on screen — not whatever the config panel happens
        to hold now.
        """
        import ROOT  # noqa: PLC0415
        lines = []
        dv = self._field_geom
        if not dv:
            return lines

        x0, x1 = h2.GetXaxis().GetXmin(), h2.GetXaxis().GetXmax()
        zmin, zmax = h2.GetYaxis().GetXmin(), h2.GetYaxis().GetXmax()
        pitch = dv.get("pitch_cm", cell_x)

        def _hline(z, colour, width=1, style=1):
            if not (zmin <= z <= zmax):
                return
            ln = ROOT.TLine(x0, z, x1, z)
            ln.SetLineColor(colour)
            ln.SetLineWidth(width)
            ln.SetLineStyle(style)
            lines.append(ln)

        def _vline(x, za, zb, colour, style=2):
            if not (x0 <= x <= x1):
                return
            ln = ROOT.TLine(x, za, x, zb)
            ln.SetLineColor(colour)
            ln.SetLineStyle(style)
            ln.SetLineWidth(1)
            lines.append(ln)

        # Both plates: copper faces as solid white lines, hole walls dashed.
        for pkey, xkey in (("thgem1", "hole_x_thgem1_cm"), ("thgem2", "hole_x_thgem2_cm")):
            pg = dv.get(pkey) or {}
            z_t = pg.get("z_top_cu_top_cm")
            z_b = pg.get("z_bot_cu_bot_cm")
            zdh = pg.get("z_diel_half_cm")
            if z_t is None or z_b is None or zdh is None:
                continue
            zc  = pg.get("z_cen_cm", 0.5 * (z_t + z_b))
            r   = pg.get("r_hole_cm", 0.02)
            rcu = pg.get("r_cu_cm", r)
            for z in (z_t, zc + zdh, zc - zdh, z_b):
                _hline(z, ROOT.kWhite)
            # Tile the cell's own hole columns across the visible x-range, so a
            # staggered plate is drawn where its holes actually are.
            hole_xs = dv.get(xkey) or [0.0]
            ncells = int(math.ceil((x1 - x0) / cell_x)) + 2 if cell_x > 0 else 1
            for c in range(-ncells, ncells + 1):
                for xh in hole_xs:
                    xcen = xh + c * cell_x
                    for xw in (xcen - r, xcen + r):
                        _vline(xw, zc - zdh, zc + zdh, ROOT.kWhite)
                    for xw in (xcen - rcu, xcen + rcu):
                        _vline(xw, zc + zdh, z_t, ROOT.kWhite)
                        _vline(xw, z_b, zc - zdh, ROOT.kWhite)

        # Cathode wires: one per cell, drawn as a short vertical tick at the wire
        # plane (the map slice cuts each wire lengthwise, so it is a point in x).
        z_wire = dv.get("z_wire_cm")
        r_wire = dv.get("r_wire_cm", 25e-4)
        if z_wire is not None and zmin <= z_wire <= zmax:
            _hline(z_wire, ROOT.kCyan + 1, 2, 2)
            ncells = int(math.ceil((x1 - x0) / cell_x)) + 2 if cell_x > 0 else 1
            for c in range(-ncells, ncells + 1):
                xw = c * cell_x
                if x0 <= xw <= x1:
                    # A wire is thinner than a pixel here; mark it with a tick
                    # spanning a few radii so it is visible at all.
                    ln = ROOT.TLine(xw, z_wire - 4 * r_wire, xw, z_wire + 4 * r_wire)
                    ln.SetLineColor(ROOT.kCyan + 1)
                    ln.SetLineWidth(3)
                    lines.append(ln)

        # The bottom electrode bounds the map in z: the anode pad when present,
        # otherwise THGEM 2's bottom copper (already drawn white above).
        if dv.get("anode_enabled", True):
            _hline(dv.get("z_anode_cm", zmin), ROOT.kRed - 4, 3)
        return lines

    def _axis_profile(self, h2, name, ytitle):
        """On-hole-axis profile (the x = 0 column of the map) as a TGraph."""
        import ROOT  # noqa: PLC0415
        ib = h2.GetXaxis().FindBin(0.0)
        n  = h2.GetNbinsY()
        z  = np.empty(n, "f8"); y = np.empty(n, "f8")
        for j in range(1, n + 1):
            z[j - 1] = h2.GetYaxis().GetBinCenter(j)
            y[j - 1] = h2.GetBinContent(ib, j)
        g = ROOT.TGraph(n, z, y)
        g.SetName(name)
        g.SetTitle(f"On hole axis;z [cm];{ytitle}")
        return g

    def _redraw_field(self):
        d = self._field_maps
        if not d:
            return
        idx = self.ef_quantity.currentIndex()
        if idx == 1:
            h2, prof = d["pot"], d["axV"]
        elif idx == 2 and d.get("ez"):
            h2 = d["ez"]; prof = self._axis_profile(h2, "g_axis_ez", "E_{z} [kV/cm]")
        elif idx == 3 and d.get("ex"):
            h2 = d["ex"]; prof = self._axis_profile(h2, "g_axis_ex", "E_{x} [kV/cm]")
        elif idx == 4 and d.get("mag_yz"):
            # The y–z slice runs along a wire; its profile is the plate-2 axis
            # only in name, so pair it with the same on-axis |E| for comparison.
            h2, prof = d["mag_yz"], d["axE"]
        elif idx == 5 and d.get("pot_yz"):
            h2, prof = d["pot_yz"], d["axV"]
        else:
            h2, prof = d["mag"], d["axE"]
        # A y–z slice is along the wires, so the x-tiling and the x-based stack
        # overlay do not apply to it.
        along_wire = idx in (4, 5)
        try:
            self._draw_field_canvas(
                "_efield_root_canvas", "dthgem_efield", "Double-THGEM E-Field",
                h2, prof, self.ef_cmap.currentText(), self._efield_objects,
                overlay=not along_wire)
        except Exception as exc:  # noqa: BLE001
            self.append_log(f"[GUI] E-field canvas error: {exc}")

    def _redraw_wfield(self):
        maps = self._weighting_maps
        if not maps:
            return
        eid = self.wf_electrode.currentText()
        if eid == "all electrodes":
            self._draw_wfield_overlay(maps)
            return
        d = maps.get(eid)
        if d is None:
            self.append_log(f"[GUI] This run did not read out '{eid}' — no weighting map.")
            return
        want_mag = self.wf_quantity.currentIndex() == 1
        h2   = d["wmag"] if want_mag else d["wpot"]
        prof = None if want_mag else d["axW"]
        try:
            self._draw_field_canvas(
                "_wfield_root_canvas", "dthgem_wfield",
                f"Double-THGEM {eid} Weighting Field",
                h2, prof, self.wf_cmap.currentText(), self._wfield_objects)
        except Exception as exc:  # noqa: BLE001
            self.append_log(f"[GUI] Weighting-field canvas error: {exc}")

    def _draw_wfield_overlay(self, maps):
        """Overlay every read-out electrode's on-axis weighting potential W(z).

        Each should peak at its own place in the stack — the direct check that the
        signals are attributed to the right electrodes.
        """
        import ROOT  # noqa: PLC0415
        ROOT.gROOT.SetBatch(False)
        canvas = self._ensure_canvas("_wfield_root_canvas", "dthgem_wfield",
                                     "Double-THGEM Weighting Potentials", 1000, 620)
        canvas.cd()
        canvas.Clear()
        self._wfield_objects.clear()
        ROOT.gStyle.SetOptStat(0)
        ROOT.gPad.SetGrid()
        leg = ROOT.TLegend(0.68, 0.68, 0.99, 0.93)
        leg.SetBorderSize(0)
        frame = None
        for eid in ELECTRODE_IDS:
            d = maps.get(eid)
            if d is None or d.get("axW") is None:
                continue
            g = d["axW"].Clone()
            try:
                g.SetDirectory(0)
            except AttributeError:
                pass
            g.SetLineColor(electrode_color(eid))
            g.SetLineWidth(2)
            g.SetTitle("On-axis weighting potentials;z [cm];W")
            g.Draw("AL" if frame is None else "L same")
            if frame is None:
                g.GetYaxis().SetRangeUser(-0.1, 1.05)
                frame = g
            leg.AddEntry(g, ELECTRODE_LABELS.get(eid, eid), "L")
            self._wfield_objects.append(g)
        leg.Draw()
        self._wfield_objects.append(leg)
        canvas.Modified()
        canvas.Update()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self._runner: SimRunner | None = None
        self._last_loaded_config_path: str | None = None

        binary_ok = BINARY.exists()
        suffix = "" if binary_ok else "  ⚠ Binary not found — build first"
        self.setWindowTitle(f"Double-THGEM Simulation{suffix}")
        self.resize(1200, 740)

        # ── Toolbar ───────────────────────────────────────────────────────
        tb = QToolBar("Main")
        tb.setMovable(False)
        self.addToolBar(tb)

        self.act_run  = tb.addAction("▶  Run")
        self.act_stop = tb.addAction("■  Stop")
        tb.addSeparator()
        self.act_load = tb.addAction("Load Config")
        self.act_save = tb.addAction("Save Config")

        self.act_run.setEnabled(binary_ok)
        self.act_stop.setEnabled(False)

        self.act_run.triggered.connect(self._on_run)
        self.act_stop.triggered.connect(self._on_stop)
        self.act_load.triggered.connect(self._on_load_config)
        self.act_save.triggered.connect(self._on_save_config)

        # ── Central splitter ─────────────────────────────────────────────
        splitter = QSplitter(Qt.Horizontal)

        self.config_panel  = ConfigPanel()
        # Open on the shipped default configuration so the GUI is a single source
        # of truth with config/default_dthgem.json (avoids widget defaults drifting
        # from the tuned config).  Falls back to the widget defaults if it is absent.
        _default_cfg = DTHGEM_DIR / "config" / "default_dthgem.json"
        if _default_cfg.exists():
            try:
                with open(_default_cfg) as _f:
                    self.config_panel.load_from_dict(json.load(_f))
            except Exception:  # noqa: BLE001
                pass
        self.results_panel = ResultsPanel()
        # Give the E-Field tab live access to the geometry for its overlay.
        self.results_panel.config_panel = self.config_panel

        splitter.addWidget(self.config_panel)
        splitter.addWidget(self.results_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([350, 850])

        self.setCentralWidget(splitter)

        # ── Status bar ────────────────────────────────────────────────────
        if binary_ok:
            self.statusBar().showMessage(f"Ready — binary: {BINARY}")
        else:
            self.statusBar().showMessage(
                f"Binary not found at {BINARY} — run cmake to build"
            )

    # ── Toolbar actions ───────────────────────────────────────────────────

    def _on_run(self):
        if not BINARY.exists():
            QMessageBox.critical(
                self, "Binary not found",
                f"dthgem_sim binary not found at:\n{BINARY}\n\n"
                "Build the project first:\n"
                "  cmake -S projects/double_THGEM -B projects/double_THGEM/build ...\n"
                "  cmake --build projects/double_THGEM/build -j4"
            )
            return

        cfg     = self.config_panel.to_config_dict()
        out_str = self.config_panel.out_dir.text().strip() or "results"

        # Resolve relative paths from the tgc project directory
        out_path = Path(out_str)
        if not out_path.is_absolute():
            out_path = (DTHGEM_DIR / out_str).resolve()
        out_path.mkdir(parents=True, exist_ok=True)

        # Build the run subfolder name: yymmdd_hh-mm__ + user tag or auto params
        date_pfx = datetime.now().strftime("%y%m%d_%H-%M")
        tag      = self.config_panel.run_name.text().strip()
        if tag:
            subdir = f"{date_pfx}__{tag}"
        else:
            # Mirror BuildRunFolderName in dthgem_sim.cc: both stage voltages, then
            # the event count.  .get() with defaults so a hand-edited config can
            # never crash the run before it starts.
            fl = cfg.get("fields", {})
            v1 = int(fl.get("delta_v_thgem1_V", 0))
            v2 = int(fl.get("delta_v_thgem2_V", 0))
            n  = cfg.get("simulation", {}).get("n_events", 0)
            # n_events 0 is a field-only run; "__field" reads better than "__n0".
            suffix = "field" if n == 0 else f"n{n}"
            subdir = f"{date_pfx}__dV{v1}-{v2}V__{suffix}"

        self.results_panel.clear_log()
        self.results_panel.setCurrentIndex(0)   # show Log tab while running
        self.statusBar().showMessage("Running…")

        self._runner = SimRunner(cfg, str(out_path), run_name=subdir)
        self._runner.log_line.connect(self.results_panel.append_log)
        self._runner.finished.connect(self._on_run_finished)
        self._runner.failed.connect(self._on_run_failed)
        self._runner.stopped.connect(self._on_run_stopped)

        self.act_run.setEnabled(False)
        self.act_stop.setEnabled(True)

        if self._last_loaded_config_path:
            self.results_panel.append_log(
                f"[GUI] Config based on: {self._last_loaded_config_path}"
            )
        else:
            self.results_panel.append_log("[GUI] Config from widget defaults")

        self._runner.start()

    def _on_stop(self):
        if self._runner:
            self._runner.stop()
        self.act_run.setEnabled(True)
        self.act_stop.setEnabled(False)
        self.statusBar().showMessage("Stopped by user")

    def _on_run_finished(self, run_dir: str):
        self.act_run.setEnabled(True)
        self.act_stop.setEnabled(False)
        warned = getattr(self._runner, "exit_code", 0) == SimRunner.EXIT_WARNINGS
        self.statusBar().showMessage(
            (f"Done, with field-validation warnings — output in {run_dir}"
             if warned else f"Done — output in {run_dir}"))

        self.results_panel.append_log(
            f"\n[GUI] Simulation complete{' (with warnings)' if warned else ''}."
            f"  Output: {run_dir}")

        csv_path  = str(Path(run_dir) / "summary.csv")
        root_path = str(Path(run_dir) / "dthgem_sim.root")

        # A field-only run (n_events = 0, or --field-only from outside the GUI)
        # transports nothing, so there is no summary.csv and no per-event data.
        # Asking for it anyway would just log a read error and leave the user on
        # an empty Summary tab; go straight to what the run did produce.
        field_only = (self.config_panel.n_events.value() == 0
                      or not Path(csv_path).exists())

        if not field_only:
            self.results_panel.populate_table(csv_path)
            self.results_panel.draw_plots(csv_path)
        self.results_panel.load_waveform_data(root_path)
        self.results_panel.load_track_data(root_path, run_dir)
        self.results_panel.load_field_maps(root_path)
        self.results_panel.load_weighting_maps(root_path)
        # Caches only; the Geometry tab draws itself when it is first selected.
        self.results_panel.load_geometry(run_dir)
        self._try_load_gas_props()
        if field_only:
            self.results_panel.append_log(
                "[GUI] Field-only run: no events were transported, so the Summary, "
                "Plots, Waveforms, Integrals and 3D Tracks tabs stay empty.")
        self.results_panel.setCurrentIndex(
            self.results_panel._tab_efield if field_only
            else self.results_panel._tab_summary)
        self.results_panel._save_plots_root(run_dir)

    def _try_load_gas_props(self):
        """Load Magboltz properties CSV if it exists for the current gas config."""
        gas_cfg = self.config_panel.to_config_dict().get("gas", {})
        props_path = GAS_DIR / derive_gas_props_filename(gas_cfg)
        if props_path.exists():
            self.results_panel.draw_gas_props(str(props_path))

    def _on_run_failed(self, msg: str):
        self.act_run.setEnabled(True)
        self.act_stop.setEnabled(False)
        self.statusBar().showMessage(f"Failed: {msg}")
        self.results_panel.append_log(f"\n[GUI] ERROR: {msg}")
        QMessageBox.warning(self, "Simulation failed", msg)

    def _on_run_stopped(self):
        """User clicked Stop (or closed the window) — not an error."""
        self.act_run.setEnabled(True)
        self.act_stop.setEnabled(False)
        self.statusBar().showMessage("Run stopped")
        self.results_panel.append_log("\n[GUI] Run stopped by user.")

    # ── Config load/save ──────────────────────────────────────────────────

    def _on_load_config(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load config", str(DTHGEM_DIR / "config"),
            "JSON files (*.json);;All files (*)"
        )
        if not path:
            return
        try:
            with open(path) as f:
                d = json.load(f)
            self.config_panel.load_from_dict(d)
            self._last_loaded_config_path = path
            self.statusBar().showMessage(f"Config loaded from {path}")
            self._try_load_gas_props()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Load failed", str(exc))

    def _on_save_config(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save config", str(DTHGEM_DIR / "config"),
            "JSON files (*.json);;All files (*)"
        )
        if not path:
            return
        try:
            cfg = self.config_panel.to_config_dict()
            with open(path, "w") as f:
                json.dump(cfg, f, indent=2)
            self.statusBar().showMessage(f"Config saved to {path}")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Save failed", str(exc))

    # ── Window lifecycle ──────────────────────────────────────────────────

    def closeEvent(self, event):
        if self._runner and self._runner.isRunning():
            self._runner.stop()
            self._runner.wait(3000)

        # Stop ROOT timer and close all ROOT TCanvas windows before Qt tears
        # down its macOS Cocoa layer — prevents "drawable not found" crash.
        rp = self.results_panel
        rp._root_timer.stop()
        try:
            import ROOT  # noqa: PLC0415
            for _canvas in [rp._root_canvas, rp._charge_canvas,
                            rp._tracks_canvas, rp._efield_root_canvas,
                            rp._wfield_root_canvas, rp._gas_canvas]:
                try:
                    if (_canvas is not None and
                            ROOT.gROOT.GetListOfCanvases()
                                      .FindObject(_canvas.GetName())):
                        _canvas.Close()
                except Exception:  # noqa: BLE001
                    pass
        except Exception:  # noqa: BLE001
            pass

        super().closeEvent(event)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Double-THGEM Simulation")
    win = MainWindow()
    win.show()
    code = app.exec_()
    # os._exit bypasses Python/ROOT atexit destructors that crash on macOS
    # when ROOT's Cocoa layer outlives Qt's autorelease pool.
    os._exit(code)


if __name__ == "__main__":
    main()
