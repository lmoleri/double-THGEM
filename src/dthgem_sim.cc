// Garfield++ double-THGEM cascade simulation
//
// Geometry : a double-THGEM cascade under a wire cathode.  The plates lie in
//            the x–y plane, the drift axis is z and electrons drift down (−z):
//
//                ○   ○   ○   ○   ○      wire cathode  V_wire   (wires ∥ y)
//                      drift gap
//              ▓▓▓▓░░▓▓▓▓▓▓░░▓▓▓▓       THGEM 1  (top Cu / dielectric / bot Cu)
//                     transfer gap
//              ▓▓▓▓░░▓▓▓▓▓▓░░▓▓▓▓       THGEM 2
//                    induction gap
//              ═══════════════════      anode pad  0 V   (optional)
//
//            One periodic unit cell is modelled: cellX = holes_per_wire ×
//            hole_pitch (one wire, N holes per plate), cellY = hole_pitch.
//            The cell is tiled by neBEM with translation periodicity, so the
//            second plate's hole lattice may be staggered freely.
// Field    : solved in-process by ComponentNeBem3d (native boundary-element
//            method) — neither the hole field nor the wire field has a usable
//            closed form here.  Electrode potentials are derived from the
//            physics fields, with the bottom-most electrode as the reference:
//              V_anode = 0                             (anode enabled)
//              V_2bot  = −E_ind · d_ind                (0 when no anode)
//              V_2top  = V_2bot − ΔV_THGEM2
//              V_1bot  = V_2top − E_transfer · d_transfer
//              V_1top  = V_1bot − ΔV_THGEM1
//              V_wire  = V_1top − E_drift · d_drift
//            so electrons drift toward the most-positive bottom electrode.
// Gas      : Ar:CO2 (configurable), 1 atm, 293.15 K, transported by Magboltz.
// Source   : N = E/W primary electrons placed at a configurable height in the
//            drift gap below the wire plane; a single representative electron
//            is transported by AvalancheMicroscopic and the result scaled by N.
// Readout  : any subset of six electrodes — wire_cathode, thgem1_top,
//            thgem1_bottom, thgem2_top, thgem2_bottom, anode.  Induced signals
//            come from each electrode's true Shockley–Ramo weighting potential,
//            solved natively by neBEM and sampled onto the transport grid.
//
// Ported from projects/THGEM/src/thgem_sim.cc (single plate, no wires); the
// gas, avalanche, signal, track and I/O machinery is shared.  The wire concept
// comes from projects/tgc, but not its code: that project's wires live in a
// ComponentAnalyticField with a different axis convention.

#include <TCanvas.h>
#include <TDirectory.h>
#include <TFile.h>
#include <TGraph.h>
#include <TGraphErrors.h>
#include <TH1D.h>
#include <TH2D.h>
#include <TProfile.h>
#include <TROOT.h>
#include <TRandom.h>
#include <TStyle.h>
#include <TTree.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cctype>
#include <ctime>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "Garfield/AvalancheMC.hh"
#include "Garfield/AvalancheMicroscopic.hh"
#include "Garfield/Component.hh"
#include "Garfield/ComponentGrid.hh"
#include "Garfield/ComponentNeBem3d.hh"
#include "Garfield/FundamentalConstants.hh"
#include "Garfield/GarfieldConstants.hh"
#include "Garfield/GeometrySimple.hh"
#include "Garfield/MediumConductor.hh"
#include "Garfield/MediumMagboltz.hh"
#include "Garfield/MediumPlastic.hh"
#include "Garfield/Random.hh"
#include "Garfield/RandomEngineRoot.hh"
#include "Garfield/Sensor.hh"
#include "Garfield/Solid.hh"
#include "Garfield/SolidBox.hh"
#include "Garfield/SolidHole.hh"
#include "Garfield/SolidWire.hh"
#include "nlohmann/json.hpp"

namespace fs = std::filesystem;

namespace {

using Garfield::AvalancheMC;
using Garfield::AvalancheMicroscopic;
using Garfield::ComponentGrid;
using Garfield::ComponentNeBem3d;
using Garfield::GeometrySimple;
using Garfield::MediumConductor;
using Garfield::MediumMagboltz;
using Garfield::MediumPlastic;
using Garfield::Sensor;
using Garfield::Solid;
using Garfield::SolidBox;
using Garfield::SolidHole;
using Garfield::SolidWire;
using json = nlohmann::json;

// ─── Readout electrode identifiers ────────────────────────────────────────────
// These strings are the Solid labels neBEM solves weighting fields for, the
// Sensor electrode names, and the ROOT branch-name prefixes — one vocabulary
// shared end to end, including by the GUI.

constexpr const char* kElecWire     = "wire_cathode";
constexpr const char* kElec1Top     = "thgem1_top";
constexpr const char* kElec1Bot     = "thgem1_bottom";
constexpr const char* kElec2Top     = "thgem2_top";
constexpr const char* kElec2Bot     = "thgem2_bottom";
constexpr const char* kElecAnode    = "anode";

const std::array<std::string, 6> kAllElectrodeIds{
    kElecWire, kElec1Top, kElec1Bot, kElec2Top, kElec2Bot, kElecAnode};

// ─── Configuration structs ────────────────────────────────────────────────────

// One THGEM plate.  Both plates use this struct; every THGEM 2 key defaults to
// the THGEM 1 value it was given, so an unspecified second plate is an exact
// copy of the first.  The hole *pitch* is deliberately not here: one periodic
// cell cannot hold two incommensurate lattices, so both plates share
// GeometryConfig::holePitchUm and differ only by an offset.
struct PlateConfig {
  double holeDiameterUm    = 500.0;   // hole diameter [µm]
  double plateThicknessUm  = 400.0;   // dielectric foil thickness [µm]
  double copperThicknessUm = 35.0;    // copper cladding thickness per face [µm]
  double rimUm             = 0.0;     // copper etched back from the hole edge [µm]
  std::string dielectric   = "fr4";   // "fr4" | "kapton"
  double offsetXUm         = 0.0;     // hole-lattice stagger in x [µm]
  double offsetYUm         = 0.0;     // hole-lattice stagger in y [µm]
};

struct GeometryConfig {
  double holePitchUm = 800.0;   // hole lattice pitch, both plates, x and y [µm]
  PlateConfig thgem1;
  PlateConfig thgem2;           // defaults filled from thgem1 in LoadConfig

  // Wire cathode: wires run along y, spaced along x.  The wire pitch is an
  // integer multiple of the hole pitch so that one periodic cell holds exactly
  // one wire and holesPerWire holes per plate — the cell x-period is
  // holesPerWire × holePitchUm.
  double wireDiameterUm  = 50.0;
  int    holesPerWire    = 1;
  bool   wireBetweenHoles = false;   // shift the hole lattice by half a pitch so
                                     // the wire sits between holes, not over one

  // Gaps, surface to surface [mm]
  double driftGapMm     = 3.0;   // wire plane        → THGEM1 top copper
  double transferGapMm  = 2.0;   // THGEM1 bottom Cu  → THGEM2 top copper
  double inductionGapMm = 2.0;   // THGEM2 bottom Cu  → anode pad
  bool   anodeEnabled   = true;  // false → THGEM2 bottom copper is the reference
                                 // electrode and the volume ends at its surface

  // neBEM mesh / solver controls (rarely touched; coarser = faster, less accurate)
  double targetElementSizeUm = 150.0;  // target boundary-element size [µm]
  int    minElements         = 2;      // min elements along a primitive edge
  int    maxElements         = 4;      // max elements along a primitive edge
  int    periodicCopies      = 9;      // neBEM periodic copies; the tiled wire /
                                       // anode patches only approximate infinite
                                       // structures, and too few copies leaves the
                                       // on-axis drift field *reversed* mid-gap.
                                       // The Ez-sign check in ValidateField() is
                                       // what tells you this number is too small.
  int    holeSectors         = 4;      // hole circle approximation (2=square, 3=octagon, …)

  // The neBEM field is sampled once onto this grid (fast trilinear interpolation
  // during the avalanche).  It spans exactly one periodic cell in x and y, and
  // the full electrode stack in z.
  int gridNx = 41;    // nodes across the cell in x (cellX = holesPerWire × pitch)
  int gridNy = 41;    // nodes across the cell in y (cellY = pitch)
  int gridNz = 201;   // nodes along z (bottom electrode → wire plane)
};

struct FieldConfig {
  double eDriftKvcm     = 0.5;    // *average* drift-gap field [kV/cm] — the local
                                  // field at a wire surface is far higher
  double deltaVThgem1V  = 800.0;  // voltage across THGEM 1 (top→bottom Cu) [V]
  double eTransferKvcm  = 1.0;    // transfer-gap field [kV/cm]
  double deltaVThgem2V  = 800.0;  // voltage across THGEM 2 [V]
  double eInductionKvcm = 3.0;    // induction-gap field [kV/cm] (anode only)
};

// Which electrodes are read out.  Every extra electrode costs one neBEM
// weighting-field sampling pass and one cached grid (tens of MB), so the
// default is the single collecting electrode.
struct ReadoutConfig {
  // nullopt → "anode" when the anode is enabled, else "thgem2_bottom".
  std::optional<std::vector<std::string>> electrodes;
};

struct SourceConfig {
  double energyKeV = 5.9;
  // Height of the primary electrons above THGEM 1's top copper, in the drift
  // gap [mm] — the same reference as the single-plate sibling project.
  // nullopt → uniform random over the drift gap per event.
  std::optional<std::vector<double>> fixedDistMm = std::vector<double>{1.0};
  // Fixed x-position within the unit cell [cm]; nullopt → random over the cell.
  // (y is always sampled uniformly over the cell.)
  std::optional<std::vector<double>> fixedXCmList;
};

struct GasConfig {
  std::string gas1           = "ar";
  double      frac1          = 70.0;
  std::string gas2           = "co2";
  std::string ionSpecies     = "co2";
  double temperatureK        = 293.15;
  double pressureTorr        = 760.0;
  bool   enablePenning       = true;
  int    nCollisions         = 2;
  double maxElectronEnergyEV = 2000.0;  // EFINAL of the Magboltz table (keys the .gas file name)
  // Ceiling of the microscopic collision-rate table.  AvalancheMicroscopic samples
  // every transport step against the *maximum* collision rate over the whole energy
  // grid (MediumMagboltz::m_cfNull), rejecting the rest as null collisions.  A ceiling
  // far above the energies the electrons actually reach therefore costs a proportional
  // number of wasted steps.  Applied after LoadGasFile, which rebuilds the rate table
  // without touching the transport tables.
  double transportMaxEnergyEV = 200.0;
  int    nFieldPoints        = 10;
  double eFieldMinVcm        = 100.0;
  double eFieldMaxVcm        = 400000.0;
  double wValueEV            = 26.0;
};

struct SimulationConfig {
  std::size_t nEvents          = 100;
  std::size_t maxAvalancheSize = 200000;
  double      timeWindowNs     = 200.0;
  double      timeStepNs       = 0.5;
  bool        enableIonDrift   = false;
  bool        storeDriftLines  = false;
  double      ionMaxStepUm     = 5.0;
  // Wall-clock safety bound for ion drift (AvalancheMC).  Ions are ~1000x slower
  // than electrons; distance-stepping bounds a normal ion by geometry, and this
  // time window is the backstop that terminates an ion trapped at a field
  // stagnation point.
  double      ionTimeWindowNs  = 1.0e6;
  // Cap on the number of avalanche ions actually back-drifted per event (0 =
  // no cap).  Ions drift up, away from the anode, so they contribute ~nothing
  // to its signal — but transporting all of them dominates the runtime at the
  // high gain a cascade reaches.  Raise it (or set 0) for ion-backflow studies.
  std::size_t maxIonsDrifted   = 200;
  int         randomSeed       = 0;
};

// Front-end amplifier (CIVIDEC C2-TCT broadband transimpedance current amp): turns a
// binned induced current [fC/ns ≡ µA] into an output voltage [mV].  Datasheet defaults.
struct AmplifierConfig {
  bool   enable            = false;
  double gainDb            = 40.0;    // voltage gain [dB] (40 dB = ×100)
  double inputImpedanceOhm = 50.0;    // input impedance [Ω]
  double bandwidthHighHz   = 2.0e9;   // upper −3 dB edge → low-pass τ = 1/(2π f)
  double outputSampleNs    = 0.0;     // finite acquisition aperture / boxcar [ns]
};

// ─── 3D-visualisation display limits ─────────────────────────────────────────
constexpr std::size_t kMaxDispIonPaths      = 100;  // ion drift paths saved per event
constexpr std::size_t kMaxDispCloudPts      = 500;  // avalanche-cloud points saved per event
constexpr std::size_t kMaxDispElectronPaths = 200;  // avalanche e⁻ drift lines saved per event

// ─── Field / weighting map dump resolution ───────────────────────────────────
// Two slices are dumped: x–z (across the wires, through a hole axis) and y–z
// (along a wire, through the same hole axis).  Unlike the single-plate sibling
// these are *not* equivalent — the wires break the x/y symmetry.  Shared by the
// E-field and weighting maps so both land on an identical grid.  nx/ny are odd
// so the centre column sits exactly on the reference hole axis.
constexpr int kMapNx = 81;
constexpr int kMapNy = 81;
constexpr int kMapNz = 241;   // taller stack than a single plate

// Lateral half-span of the Sensor drift area, in periodic cells.  The field is
// supplied for any cell by the grid's periodicity, so this only has to be wide
// enough that diffusion and the avalanche cone stay inside it.
constexpr double kSensorSpanCells = 3.0;

struct Config {
  GeometryConfig   geometry;
  FieldConfig      fields;
  ReadoutConfig    readout;
  SourceConfig     source;
  GasConfig        gas;
  SimulationConfig simulation;
  AmplifierConfig  amplifier;
};

// ─── Per-electrode and per-distance summaries ────────────────────────────────

struct ElectrodeStats {
  std::string id;
  double meanChargeFC = 0.;
  double rmsChargeFC  = 0.;
  double semChargeFC  = 0.;
};

struct DistanceSummary {
  std::optional<double> distanceMm;    // nullopt = random per event
  std::optional<double> xPositionCm;   // nullopt = random per event
  std::size_t nEvents             = 0;
  std::size_t nInteracted         = 0;
  double      interactionFraction = 0.;
  std::vector<ElectrodeStats> electrodes;
  double      meanPrimaryElectrons = 0.;
  double      meanAvalancheSize    = 0.;
  double      rmsAvalancheSize     = 0.;
  double      semAvalancheSize     = 0.;
  // Cascade diagnostics: electrons *born* in each multiplying stage, and the
  // per-stage gains they imply.  gain1 = 1 + n_born(THGEM1); gain2 is the
  // multiplication seen by the charge that reached THGEM 2.
  double      meanBornThgem1  = 0.;
  double      meanBornThgem2  = 0.;
  double      meanGain1       = 0.;
  double      meanGain2       = 0.;
  double      meanTransferEff = 0.;   // fraction of stage-1 charge entering stage 2
};
// ─── Utility ──────────────────────────────────────────────────────────────────

std::string FormatNumber(double v, int precision = 4) {
  std::ostringstream ss;
  ss << std::fixed << std::setprecision(precision) << v;
  std::string s = ss.str();
  // Trim trailing zeros only *after* a decimal point.  With precision 0 the
  // fixed form has no point at all, and an unguarded trim eats the number's own
  // trailing zeros — 600 prints as "6", 530 as "53".
  if (s.find('.') != std::string::npos) {
    while (!s.empty() && s.back() == '0') s.pop_back();
    if (!s.empty() && s.back() == '.') s.pop_back();
  }
  return s.empty() ? "0" : s;
}

std::string FileSafeNumber(double v) {
  std::string s = FormatNumber(v);
  std::replace(s.begin(), s.end(), '.', 'p');
  std::replace(s.begin(), s.end(), '-', 'm');
  return s;
}

std::string DeriveGasFileName(const GasConfig& g) {
  auto I = [](double v) {
    return std::to_string(static_cast<long long>(std::llround(v)));
  };
  const int    efKv    = static_cast<int>(std::llround(g.eFieldMaxVcm / 1000.0));
  const int    efMinV  = static_cast<int>(std::llround(g.eFieldMinVcm));
  const double frac2 = 100.0 - g.frac1;
  const std::string prefix = g.gas1 + I(g.frac1) + "_" + g.gas2 + "_" + I(frac2);
  return prefix
       + "_T"  + I(g.temperatureK)
       + "_P"  + I(g.pressureTorr)
       + "_Ee" + I(g.maxElectronEnergyEV)
       + "_Ef" + std::to_string(efMinV) + "v-" + std::to_string(efKv) + "k"
       + "_n"  + std::to_string(g.nFieldPoints)
       + "_c"  + std::to_string(g.nCollisions)
       + (g.enablePenning ? "_pen" : "_nopen")
       + ".gas";
}

void EnsureDirectory(const fs::path& p) { fs::create_directories(p); }

/// Relative permittivity of a named dielectric foil material.
double DielectricEpsR(const std::string& material) {
  if (material == "fr4") return 4.6;
  if (material == "kapton") return 3.5;
  return 4.0;  // generic plastic fallback
}

template <typename T>
double Mean(const std::vector<T>& v) {
  if (v.empty()) return 0.;
  return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

template <typename T>
double Rms(const std::vector<T>& v, double mean) {
  if (v.size() < 2) return 0.;
  double var = 0.;
  for (const auto& x : v) { double d = static_cast<double>(x) - mean; var += d * d; }
  return std::sqrt(var / static_cast<double>(v.size()));
}

double Sem(double rms, std::size_t n) {
  return n < 2 ? 0. : rms / std::sqrt(static_cast<double>(n));
}

// ─── JSON helpers ─────────────────────────────────────────────────────────────

[[noreturn]] void ThrowJsonTypeError(const std::initializer_list<std::string_view>& path,
                                     std::string_view expect) {
  std::string msg = "JSON error at '";
  bool first = true;
  for (auto p : path) { if (!first) msg += '.'; first = false; msg += std::string(p); }
  msg += "': expected " + std::string(expect) + ".";
  throw std::runtime_error(msg);
}

const json* FindMember(const json& obj, std::string_view key,
                       const std::initializer_list<std::string_view>& path) {
  if (!obj.is_object()) ThrowJsonTypeError(path, "an object");
  auto it = obj.find(std::string(key));
  return it == obj.end() ? nullptr : &(*it);
}

const json* FindSection(const json& obj, std::string_view key) {
  auto* p = FindMember(obj, key, {key});
  if (p && !p->is_object()) ThrowJsonTypeError({key}, "an object");
  return p;
}

double ReadDouble(const json& obj, std::string_view sec, std::string_view key, double fb) {
  auto* v = FindMember(obj, key, {sec, key});
  if (!v) return fb;
  if (!v->is_number()) ThrowJsonTypeError({sec, key}, "a number");
  return v->get<double>();
}

int ReadInt(const json& obj, std::string_view sec, std::string_view key, int fb) {
  auto* v = FindMember(obj, key, {sec, key});
  if (!v) return fb;
  if (!v->is_number_integer()) ThrowJsonTypeError({sec, key}, "an integer");
  return v->get<int>();
}

std::size_t ReadSizeT(const json& obj, std::string_view sec, std::string_view key, std::size_t fb) {
  auto* v = FindMember(obj, key, {sec, key});
  if (!v) return fb;
  if (!v->is_number_integer() && !v->is_number_unsigned())
    ThrowJsonTypeError({sec, key}, "a non-negative integer");
  auto val = v->get<long long>();
  if (val < 0) throw std::runtime_error("Expected non-negative integer at key '" + std::string(key) + "'");
  return static_cast<std::size_t>(val);
}

bool ReadBool(const json& obj, std::string_view sec, std::string_view key, bool fb) {
  auto* v = FindMember(obj, key, {sec, key});
  if (!v) return fb;
  if (!v->is_boolean()) ThrowJsonTypeError({sec, key}, "a boolean");
  return v->get<bool>();
}

std::string ReadString(const json& obj, std::string_view sec, std::string_view key,
                       const std::string& fb) {
  auto* v = FindMember(obj, key, {sec, key});
  if (!v) return fb;
  if (!v->is_string()) ThrowJsonTypeError({sec, key}, "a string");
  return v->get<std::string>();
}

json ReadJsonFile(const fs::path& p) {
  std::ifstream s(p);
  if (!s) throw std::runtime_error("Cannot open JSON file: " + p.string());
  try { return json::parse(s); }
  catch (const json::parse_error& e) {
    throw std::runtime_error("JSON parse error in '" + p.string() + "': " + e.what());
  }
}

void WriteJsonFile(const fs::path& p, const json& payload) {
  std::ofstream s(p);
  if (!s) throw std::runtime_error("Cannot write JSON file: " + p.string());
  s << std::setw(2) << payload << '\n';
}

// ─── CLI ──────────────────────────────────────────────────────────────────────

struct CliOptions {
  fs::path configPath{"config/default_dthgem.json"};
  fs::path outDir{"results"};
  std::string runName;                    // empty = auto-generate from config
  std::optional<double> singleDistanceMm;
  // Solve the field, sample it, dump the field/weighting maps and stop before
  // any transport.  The cheap way to validate a new geometry — a bad field
  // solve is the failure mode that costs the most time to diagnose downstream.
  bool fieldOnly = false;
};

[[noreturn]] void PrintUsageAndExit(const char* prog, int code) {
  std::ostream& out = code == 0 ? std::cout : std::cerr;
  out << "Usage: " << prog << " [options]\n"
         "  --config <path>    JSON config file (default: config/default_dthgem.json)\n"
         "  --out    <dir>     Output directory (default: results)\n"
         "  --run-name <name>  Subdirectory name under --out (default: auto)\n"
         "  --distance <mm>    Run only this drift-gap height (overrides config list)\n"
         "  --field-only       Solve and dump the field maps, then exit (no transport).\n"
         "                     simulation.n_events = 0 in the config does the same.\n"
         "  --help             Show this message\n";
  std::exit(code);
}

CliOptions ParseCli(int argc, char* argv[]) {
  CliOptions opts;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--config") {
      if (i + 1 >= argc) PrintUsageAndExit(argv[0], 1);
      opts.configPath = argv[++i];
    } else if (arg == "--out") {
      if (i + 1 >= argc) PrintUsageAndExit(argv[0], 1);
      opts.outDir = argv[++i];
    } else if (arg == "--run-name") {
      if (i + 1 >= argc) PrintUsageAndExit(argv[0], 1);
      opts.runName = argv[++i];
    } else if (arg == "--distance") {
      if (i + 1 >= argc) PrintUsageAndExit(argv[0], 1);
      opts.singleDistanceMm = std::stod(argv[++i]);
    } else if (arg == "--field-only") {
      opts.fieldOnly = true;
    } else if (arg == "--help" || arg == "-h") {
      PrintUsageAndExit(argv[0], 0);
    } else {
      throw std::runtime_error("Unknown argument: " + arg);
    }
  }
  return opts;
}

// ─── Config loading ───────────────────────────────────────────────────────────

// Read one plate's keys, each defaulting to the matching value in `fb`.  For
// THGEM 2 the fallback is the already-resolved THGEM 1, so an omitted "thgem2"
// section yields an exact copy of the first plate — the documented default.
PlateConfig ReadPlate(const json& parent, const char* secName, const PlateConfig& fb) {
  PlateConfig p = fb;
  const auto* o = FindMember(parent, secName, {"geometry", secName});
  if (!o) return p;
  if (!o->is_object()) ThrowJsonTypeError({"geometry", secName}, "an object");
  p.holeDiameterUm    = ReadDouble(*o, secName, "hole_diameter_um",    p.holeDiameterUm);
  p.plateThicknessUm  = ReadDouble(*o, secName, "plate_thickness_um",  p.plateThicknessUm);
  p.copperThicknessUm = ReadDouble(*o, secName, "copper_thickness_um", p.copperThicknessUm);
  p.rimUm             = ReadDouble(*o, secName, "rim_um",              p.rimUm);
  p.dielectric        = ReadString(*o, secName, "dielectric_material", p.dielectric);
  p.offsetXUm         = ReadDouble(*o, secName, "offset_x_um",         p.offsetXUm);
  p.offsetYUm         = ReadDouble(*o, secName, "offset_y_um",         p.offsetYUm);
  return p;
}

// True if `id` names one of the six electrodes that exist in this geometry.
// The anode only exists when it is enabled.
bool IsKnownElectrode(const std::string& id, bool anodeEnabled) {
  if (id == kElecAnode) return anodeEnabled;
  return std::find(kAllElectrodeIds.begin(), kAllElectrodeIds.end(), id) !=
         kAllElectrodeIds.end();
}

Config LoadConfig(const fs::path& path) {
  if (!fs::exists(path))
    throw std::runtime_error("Configuration file not found: " + path.string());
  const json root = ReadJsonFile(path);
  if (!root.is_object()) ThrowJsonTypeError({"<root>"}, "a JSON object");

  Config cfg;

  if (const auto* g = FindSection(root, "geometry")) {
    auto& gm = cfg.geometry;
    gm.holePitchUm      = ReadDouble(*g, "geometry", "hole_pitch_um",       gm.holePitchUm);
    gm.wireDiameterUm   = ReadDouble(*g, "geometry", "wire_diameter_um",    gm.wireDiameterUm);
    gm.holesPerWire     = ReadInt   (*g, "geometry", "holes_per_wire",      gm.holesPerWire);
    gm.wireBetweenHoles = ReadBool  (*g, "geometry", "wire_between_holes",  gm.wireBetweenHoles);
    gm.driftGapMm       = ReadDouble(*g, "geometry", "drift_gap_mm",        gm.driftGapMm);
    gm.transferGapMm    = ReadDouble(*g, "geometry", "transfer_gap_mm",     gm.transferGapMm);
    gm.inductionGapMm   = ReadDouble(*g, "geometry", "induction_gap_mm",    gm.inductionGapMm);
    gm.anodeEnabled     = ReadBool  (*g, "geometry", "anode_enabled",       gm.anodeEnabled);
    gm.targetElementSizeUm = ReadDouble(*g, "geometry", "target_element_size_um", gm.targetElementSizeUm);
    gm.minElements      = ReadInt   (*g, "geometry", "min_elements",        gm.minElements);
    gm.maxElements      = ReadInt   (*g, "geometry", "max_elements",        gm.maxElements);
    gm.periodicCopies   = ReadInt   (*g, "geometry", "periodic_copies",     gm.periodicCopies);
    gm.holeSectors      = ReadInt   (*g, "geometry", "hole_sectors",        gm.holeSectors);
    gm.gridNx           = ReadInt   (*g, "geometry", "grid_nx",             gm.gridNx);
    gm.gridNy           = ReadInt   (*g, "geometry", "grid_ny",             gm.gridNy);
    gm.gridNz           = ReadInt   (*g, "geometry", "grid_nz",             gm.gridNz);
    // Order matters: THGEM 2 falls back to the resolved THGEM 1, not to the
    // struct defaults, so "same as plate 1" needs no keys at all.  The offsets
    // are the exception — a stagger must be asked for explicitly.
    gm.thgem1 = ReadPlate(*g, "thgem1", gm.thgem1);
    PlateConfig plate2Fallback = gm.thgem1;
    plate2Fallback.offsetXUm = 0.;
    plate2Fallback.offsetYUm = 0.;
    gm.thgem2 = ReadPlate(*g, "thgem2", plate2Fallback);
  }

  if (const auto* f = FindSection(root, "fields")) {
    cfg.fields.eDriftKvcm     = ReadDouble(*f, "fields", "e_drift_kvcm",      cfg.fields.eDriftKvcm);
    cfg.fields.deltaVThgem1V  = ReadDouble(*f, "fields", "delta_v_thgem1_V",  cfg.fields.deltaVThgem1V);
    cfg.fields.eTransferKvcm  = ReadDouble(*f, "fields", "e_transfer_kvcm",   cfg.fields.eTransferKvcm);
    cfg.fields.deltaVThgem2V  = ReadDouble(*f, "fields", "delta_v_thgem2_V",  cfg.fields.deltaVThgem2V);
    cfg.fields.eInductionKvcm = ReadDouble(*f, "fields", "e_induction_kvcm",  cfg.fields.eInductionKvcm);
  }

  if (const auto* r = FindSection(root, "readout")) {
    auto* el = FindMember(*r, "electrodes", {"readout", "electrodes"});
    if (el && el->is_array()) {
      std::vector<std::string> ids;
      for (auto& v : *el) {
        if (!v.is_string()) ThrowJsonTypeError({"readout", "electrodes"}, "an array of strings");
        ids.push_back(v.get<std::string>());
      }
      cfg.readout.electrodes = std::move(ids);
    } else {
      cfg.readout.electrodes = std::nullopt;   // resolved after validation
    }
  }

  if (const auto* s = FindSection(root, "source")) {
    cfg.source.energyKeV    = ReadDouble(*s, "source", "energy_keV", cfg.source.energyKeV);
    {
      auto* dl = FindMember(*s, "source_distances_mm", {"source", "source_distances_mm"});
      if (dl && dl->is_array()) {
        cfg.source.fixedDistMm = std::vector<double>{};
        for (auto& v : *dl) cfg.source.fixedDistMm->push_back(v.get<double>());
      } else {
        cfg.source.fixedDistMm = std::nullopt;  // random per event
      }
    }
    auto* xpList = FindMember(*s, "x_positions_cm", {"source", "x_positions_cm"});
    if (xpList && xpList->is_array()) {
      cfg.source.fixedXCmList = std::vector<double>{};
      for (auto& v : *xpList)
        cfg.source.fixedXCmList->push_back(v.get<double>());
    } else {
      cfg.source.fixedXCmList = std::nullopt;
    }
  }

  if (const auto* g = FindSection(root, "gas")) {
    cfg.gas.gas1       = ReadString(*g, "gas", "gas1",               cfg.gas.gas1);
    cfg.gas.frac1      = ReadDouble(*g, "gas", "gas1_fraction_pct",  cfg.gas.frac1);
    cfg.gas.gas2       = ReadString(*g, "gas", "gas2",               cfg.gas.gas2);
    cfg.gas.ionSpecies = ReadString(*g, "gas", "ion_species",        cfg.gas.ionSpecies);
    cfg.gas.temperatureK  = ReadDouble(*g, "gas", "temperature_K",       cfg.gas.temperatureK);
    cfg.gas.pressureTorr  = ReadDouble(*g, "gas", "pressure_Torr",       cfg.gas.pressureTorr);
    cfg.gas.enablePenning = ReadBool  (*g, "gas", "enable_penning",       cfg.gas.enablePenning);
    cfg.gas.nCollisions         = ReadInt   (*g, "gas", "n_magboltz_collisions",  cfg.gas.nCollisions);
    cfg.gas.maxElectronEnergyEV = ReadDouble(*g, "gas", "max_electron_energy_eV", cfg.gas.maxElectronEnergyEV);
    cfg.gas.transportMaxEnergyEV = ReadDouble(*g, "gas", "transport_max_energy_eV",
                                              cfg.gas.transportMaxEnergyEV);
    cfg.gas.nFieldPoints        = ReadInt   (*g, "gas", "n_field_points",         cfg.gas.nFieldPoints);
    cfg.gas.eFieldMinVcm        = ReadDouble(*g, "gas", "e_field_min_vcm",        cfg.gas.eFieldMinVcm);
    cfg.gas.eFieldMaxVcm        = ReadDouble(*g, "gas", "e_field_max_vcm",        cfg.gas.eFieldMaxVcm);
    cfg.gas.wValueEV            = ReadDouble(*g, "gas", "w_value_eV",             cfg.gas.wValueEV);
  }

  if (const auto* s = FindSection(root, "simulation")) {
    cfg.simulation.nEvents          = ReadSizeT (*s, "simulation", "n_events",          cfg.simulation.nEvents);
    cfg.simulation.maxAvalancheSize = ReadSizeT (*s, "simulation", "max_avalanche_size", cfg.simulation.maxAvalancheSize);
    cfg.simulation.timeWindowNs     = ReadDouble(*s, "simulation", "time_window_ns",     cfg.simulation.timeWindowNs);
    cfg.simulation.timeStepNs       = ReadDouble(*s, "simulation", "time_step_ns",       cfg.simulation.timeStepNs);
    cfg.simulation.enableIonDrift   = ReadBool  (*s, "simulation", "enable_ion_drift",   cfg.simulation.enableIonDrift);
    cfg.simulation.storeDriftLines  = ReadBool  (*s, "simulation", "store_drift_lines",  cfg.simulation.storeDriftLines);
    cfg.simulation.ionMaxStepUm     = ReadDouble(*s, "simulation", "ion_max_step_um",    cfg.simulation.ionMaxStepUm);
    cfg.simulation.ionTimeWindowNs  = ReadDouble(*s, "simulation", "ion_time_window_ns", cfg.simulation.ionTimeWindowNs);
    cfg.simulation.maxIonsDrifted   = ReadSizeT (*s, "simulation", "max_ions_drifted",   cfg.simulation.maxIonsDrifted);
    cfg.simulation.randomSeed       = ReadInt   (*s, "simulation", "random_seed",        cfg.simulation.randomSeed);
  }

  if (const auto* a = FindSection(root, "amplifier")) {
    cfg.amplifier.enable            = ReadBool  (*a, "amplifier", "enable",             cfg.amplifier.enable);
    cfg.amplifier.gainDb            = ReadDouble(*a, "amplifier", "gain_db",            cfg.amplifier.gainDb);
    cfg.amplifier.inputImpedanceOhm = ReadDouble(*a, "amplifier", "input_impedance_ohm", cfg.amplifier.inputImpedanceOhm);
    cfg.amplifier.bandwidthHighHz   = ReadDouble(*a, "amplifier", "bandwidth_high_hz",  cfg.amplifier.bandwidthHighHz);
    cfg.amplifier.outputSampleNs    = ReadDouble(*a, "amplifier", "output_sample_ns",   cfg.amplifier.outputSampleNs);
  }

  // ── Validation ───────────────────────────────────────────────────────────────
  auto& gm = cfg.geometry;
  auto checkPlate = [&gm](const PlateConfig& p, const char* name) {
    const std::string s = std::string("geometry.") + name + ".";
    if (p.holeDiameterUm <= 0.)
      throw std::runtime_error(s + "hole_diameter_um must be positive");
    if (p.holeDiameterUm >= gm.holePitchUm)
      throw std::runtime_error(s + "hole_diameter_um must be smaller than geometry.hole_pitch_um");
    if (p.plateThicknessUm <= 0.)
      throw std::runtime_error(s + "plate_thickness_um must be positive");
    if (p.copperThicknessUm < 0.)
      throw std::runtime_error(s + "copper_thickness_um must be >= 0");
    if (p.rimUm < 0.)
      throw std::runtime_error(s + "rim_um must be >= 0");
    // The copper opening is hole + rim; it must still fit inside the cell.
    if (p.holeDiameterUm + 2. * p.rimUm >= gm.holePitchUm)
      throw std::runtime_error(s + "hole_diameter_um + 2*rim_um must be smaller than "
                                   "geometry.hole_pitch_um (copper openings would merge)");
    if (p.dielectric != "fr4" && p.dielectric != "kapton")
      throw std::runtime_error(s + "dielectric_material must be 'fr4' or 'kapton'");
  };

  if (gm.holePitchUm <= 0.) throw std::runtime_error("geometry.hole_pitch_um must be positive");
  checkPlate(gm.thgem1, "thgem1");
  checkPlate(gm.thgem2, "thgem2");
  if (gm.wireDiameterUm <= 0.) throw std::runtime_error("geometry.wire_diameter_um must be positive");
  if (gm.holesPerWire < 1) throw std::runtime_error("geometry.holes_per_wire must be >= 1");
  if (gm.wireDiameterUm >= gm.holesPerWire * gm.holePitchUm)
    throw std::runtime_error("geometry.wire_diameter_um must be smaller than the wire pitch "
                             "(holes_per_wire * hole_pitch_um)");
  if (gm.driftGapMm    <= 0.) throw std::runtime_error("geometry.drift_gap_mm must be positive");
  if (gm.transferGapMm <= 0.) throw std::runtime_error("geometry.transfer_gap_mm must be positive");
  if (gm.anodeEnabled && gm.inductionGapMm <= 0.)
    throw std::runtime_error("geometry.induction_gap_mm must be positive when the anode is enabled");
  if (gm.targetElementSizeUm <= 0.) throw std::runtime_error("geometry.target_element_size_um must be positive");
  if (gm.minElements < 1 || gm.maxElements < gm.minElements)
    throw std::runtime_error("geometry.min_elements/max_elements invalid (need 1 <= min <= max)");
  if (gm.periodicCopies < 0) throw std::runtime_error("geometry.periodic_copies must be >= 0");
  if (gm.holeSectors < 2) throw std::runtime_error("geometry.hole_sectors must be >= 2");
  if (gm.gridNx < 4 || gm.gridNy < 4 || gm.gridNz < 4)
    throw std::runtime_error("geometry.grid_nx/grid_ny/grid_nz must be >= 4");

  if (cfg.fields.deltaVThgem1V <= 0.) throw std::runtime_error("fields.delta_v_thgem1_V must be positive");
  if (cfg.fields.deltaVThgem2V <= 0.) throw std::runtime_error("fields.delta_v_thgem2_V must be positive");
  if (cfg.fields.eDriftKvcm     < 0.) throw std::runtime_error("fields.e_drift_kvcm must be >= 0");
  if (cfg.fields.eTransferKvcm  < 0.) throw std::runtime_error("fields.e_transfer_kvcm must be >= 0");
  if (cfg.fields.eInductionKvcm < 0.) throw std::runtime_error("fields.e_induction_kvcm must be >= 0");

  // Resolve the readout list: an explicit list is validated against the geometry,
  // an absent one falls back to the single collecting electrode.
  if (!cfg.readout.electrodes.has_value()) {
    cfg.readout.electrodes = std::vector<std::string>{
        gm.anodeEnabled ? std::string(kElecAnode) : std::string(kElec2Bot)};
  }
  auto& ids = *cfg.readout.electrodes;
  if (ids.empty())
    throw std::runtime_error("readout.electrodes must name at least one electrode");
  for (const auto& id : ids) {
    if (!IsKnownElectrode(id, gm.anodeEnabled)) {
      std::string msg = "readout.electrodes contains unknown electrode '" + id + "'. Valid: ";
      for (const auto& v : kAllElectrodeIds) msg += v + " ";
      if (!gm.anodeEnabled) msg += "(but 'anode' needs geometry.anode_enabled = true)";
      throw std::runtime_error(msg);
    }
  }
  std::sort(ids.begin(), ids.end());
  if (std::adjacent_find(ids.begin(), ids.end()) != ids.end())
    throw std::runtime_error("readout.electrodes contains a duplicate entry");
  // Restore the physical top-to-bottom order; sorting above was only for the
  // duplicate check, and the stack order is what makes plots readable.
  std::vector<std::string> ordered;
  for (const auto& canonical : kAllElectrodeIds)
    if (std::find(ids.begin(), ids.end(), canonical) != ids.end()) ordered.push_back(canonical);
  ids = std::move(ordered);

  if (cfg.source.fixedDistMm.has_value() && cfg.source.fixedDistMm->empty())
    throw std::runtime_error("source.source_distances_mm must not be empty when set");
  if (cfg.gas.frac1 <= 0. || cfg.gas.frac1 >= 100.)
    throw std::runtime_error("gas.gas1_fraction_pct must be in (0, 100)");
  if (cfg.gas.temperatureK     <= 0.)  throw std::runtime_error("gas.temperature_K must be positive");
  if (cfg.gas.pressureTorr     <= 0.)  throw std::runtime_error("gas.pressure_Torr must be positive");
  if (cfg.gas.transportMaxEnergyEV <= 0.)
    throw std::runtime_error("gas.transport_max_energy_eV must be positive");
  // n_events == 0 is legal: it means "field only" — solve, sample, dump the
  // maps and stop before any transport, exactly as --field-only does.
  if (cfg.simulation.timeWindowNs <= 0.) throw std::runtime_error("simulation.time_window_ns must be positive");
  if (cfg.simulation.timeStepNs   <= 0.) throw std::runtime_error("simulation.time_step_ns must be positive");
  if (cfg.simulation.randomSeed   <  0)  throw std::runtime_error("simulation.random_seed must be >= 0");

  return cfg;
}
// ─── Gas setup ────────────────────────────────────────────────────────────────

static void ExportGasProps(MediumMagboltz& gas, const std::string& outPath,
                           const std::string& ionMobFile = "") {
  std::vector<double> efields, bfields, angles;
  gas.GetFieldGrid(efields, bfields, angles);

  std::ofstream f(outPath);
  if (!f) {
    std::cerr << "  Warning: could not write gas properties to " << outPath << "\n";
    return;
  }
  if (!ionMobFile.empty()) {
    const auto sep = ionMobFile.find_last_of("/\\");
    const std::string base = (sep == std::string::npos)
                             ? ionMobFile : ionMobFile.substr(sep + 1);
    f << "# ion_mobility: " << base << "\n";
  }
  f << "e_field_Vcm,vd_cm_per_us,alpha_per_cm,eta_per_cm,"
       "dl_sqrtcm,dt_sqrtcm,v_ion_cm_per_us,mu_ion_cm2_per_Vus\n";

  for (double E : efields) {
    double vx = 0, vy = 0, vz = 0;
    gas.ElectronVelocity(E, 0, 0, 0, 0, 0, vx, vy, vz);
    double alpha = 0, eta = 0, dl = 0, dt = 0;
    gas.ElectronTownsend(E, 0, 0, 0, 0, 0, alpha);
    gas.ElectronAttachment(E, 0, 0, 0, 0, 0, eta);
    gas.ElectronDiffusion(E, 0, 0, 0, 0, 0, dl, dt);

    double v_ion = 0, mu_ion = 0;
    double vix = 0, viy = 0, viz = 0;
    if (gas.IonVelocity(E, 0, 0, 0, 0, 0, vix, viy, viz)) {
      v_ion  = std::abs(vix) * 1.e3;
      mu_ion = (E > 0.) ? v_ion / E : 0.;
    }

    f << std::scientific << std::setprecision(6)
      << E       << ","
      << vx * 1.e3 << ","
      << alpha   << ","
      << eta     << ","
      << dl      << ","
      << dt      << ","
      << v_ion   << ","
      << mu_ion  << "\n";
  }
  std::cout << "  Gas properties exported to: " << outPath << "\n";
}

std::string DriftStatusToString(const int st) {
  switch (st) {
    case Garfield::StatusAlive: return "alive";
    case Garfield::StatusLeftDriftArea: return "left drift area";
    case Garfield::StatusTooManySteps: return "too many steps";
    case Garfield::StatusCalculationAbandoned: return "calculation abandoned";
    case Garfield::StatusLeftDriftMedium: return "left drift medium";
    case Garfield::StatusAttached: return "attached";
    case Garfield::StatusSharpKink: return "sharp kink";
    case Garfield::StatusRecombined: return "recombined";
    case Garfield::StatusHitPlane: return "hit plane";
    case Garfield::StatusBelowTransportCut: return "below transport cut";
    case Garfield::StatusOutsideTimeWindow: return "outside time window";
    default: return "status " + std::to_string(st);
  }
}

std::string SetupGas(MediumMagboltz& gas, const GasConfig& cfg,
                     const bool requireIonMobility) {
  gas.SetTemperature(cfg.temperatureK);
  gas.SetPressure(cfg.pressureTorr);

  // Gas tables and their _props.csv sidecars live in gas/ (keeps the project root tidy).
  EnsureDirectory("gas");
  const std::string gasFile = (fs::path("gas") / DeriveGasFileName(cfg)).string();

  if (fs::exists(gasFile)) {
    std::cout << "  Loading gas table from: " << gasFile << "\n";
    gas.LoadGasFile(gasFile);
  } else {
    std::cout << "  Gas file not found: " << gasFile << "\n"
              << "  Running Magboltz for " << cfg.nFieldPoints
              << " field points from " << static_cast<int>(cfg.eFieldMinVcm)
              << " to " << static_cast<int>(cfg.eFieldMaxVcm) << " V/cm ...\n";
    gas.SetMaxElectronEnergy(cfg.maxElectronEnergyEV);   // EFINAL of the generated table
    gas.SetFieldGrid(cfg.eFieldMinVcm, cfg.eFieldMaxVcm, cfg.nFieldPoints, /*logspacing=*/true);
    gas.GenerateGasTable(cfg.nCollisions, /*verbose=*/false);
    gas.WriteGasFile(gasFile);
    std::cout << "  Gas table saved to: " << gasFile << "\n";
  }

  // Cap the microscopic collision-rate table well below the transport-table EFINAL.
  // AvalancheMicroscopic draws every step from the *maximum* rate over the whole energy
  // grid and rejects the surplus as null collisions, so an oversized ceiling costs a
  // proportional number of wasted steps.  Re-run after LoadGasFile: SetMaxElectronEnergy
  // only forces the rate table to be rebuilt; the loaded transport tables are untouched.
  // If an electron ever exceeds the ceiling Garfield raises it automatically.
  gas.SetMaxElectronEnergy(cfg.transportMaxEnergyEV);
  std::cout << "  Collision-rate ceiling: " << cfg.transportMaxEnergyEV
            << " eV (table EFINAL " << cfg.maxElectronEnergyEV << " eV)"
            << ", null-collision rate = " << gas.GetElectronNullCollisionRate(0) << " /ns\n";

  if (cfg.enablePenning) {
    if (!gas.EnablePenningTransfer())
      std::cerr << "  Warning: Penning transfer could not be enabled.\n";
    else
      std::cout << "  Penning transfer enabled.\n";
  }

  const char* garfieldInstall = std::getenv("GARFIELD_INSTALL");
  std::string loadedMob;
  std::string ionUpper = cfg.ionSpecies;
  std::transform(ionUpper.begin(), ionUpper.end(), ionUpper.begin(), ::toupper);
  if (garfieldInstall) {
    const std::string mobFile = std::string(garfieldInstall) +
                                "/share/Garfield/Data/IonMobility_"
                                + ionUpper + "+_" + ionUpper + ".txt";
    if (fs::exists(mobFile)) {
      gas.LoadIonMobility(mobFile);
      std::cout << "  " << ionUpper << "+ ion mobility loaded.\n";
      loadedMob = mobFile;
    } else {
      std::cerr << "  Warning: IonMobility_" << ionUpper << "+_" << ionUpper
                << ".txt not found at " << mobFile << "\n";
    }
  } else {
    std::cerr << "  Warning: GARFIELD_INSTALL not set; ion mobility not loaded.\n";
  }

  if (requireIonMobility && loadedMob.empty()) {
    throw std::runtime_error(
        "simulation.enable_ion_drift=true requires an ion mobility table for "
        + ionUpper + "+. Set GARFIELD_INSTALL so Garfield++ can find "
        + "share/Garfield/Data/IonMobility_" + ionUpper + "+_" + ionUpper
        + ".txt, or disable simulation.enable_ion_drift.");
  }

  const std::string propsFile = gasFile.substr(0, gasFile.size() - 4) + "_props.csv";
  ExportGasProps(gas, propsFile, loadedMob);
  return loadedMob;
}


// ─── Double-THGEM geometry (neBEM) ────────────────────────────────────────────

// One plate's computed dimensions [cm] and potentials [V].
struct PlateGeom {
  double rHoleCm   = 0.;   // dielectric hole radius
  double rCuCm     = 0.;   // copper opening radius (= rHole + rim)
  double tDielCm   = 0.;
  double tCuCm     = 0.;
  double epsDiel   = 4.6;
  double offXCm    = 0.;   // hole-lattice stagger
  double offYCm    = 0.;
  double zCen      = 0.;   // dielectric mid-plane
  double zDielHalf = 0.;
  double zTopCuTop = 0.;   // outer surface of the top copper
  double zBotCuBot = 0.;   // outer surface of the bottom copper
  double vTop      = 0.;
  double vBot      = 0.;
  // Copies of the shared lattice parameters, so InPlate() is a pure function of
  // one plate.
  double pitchCm   = 0.;
  double latShiftCm = 0.;
  // The hole polygon neBEM meshes, echoed so a drawing can show what was solved
  // rather than an idealised circle.
  int    sectors   = 4;
};

// Computed cell dimensions [cm] and derived electrode potentials [V].
struct DthgemGeom {
  double pitchCm   = 0.;   // hole lattice pitch, x and y
  double cellXCm   = 0.;   // periodic cell x-period = holesPerWire × pitch
  double cellYCm   = 0.;   // periodic cell y-period = pitch
  int    nHolesX   = 1;    // holes per cell in x
  double latShiftCm = 0.;  // hole-lattice shift (half a pitch when the wire is
                           // asked to sit between holes rather than over one)
  double rWireCm   = 0.;
  double zWire     = 0.;
  double vWire     = 0.;
  PlateGeom p1, p2;
  bool   anodeOn   = true;
  double zAnode    = 0.;
  double vAnode    = 0.;
  double dDriftCm = 0., dTransferCm = 0., dIndCm = 0.;
  double zMin = 0.;        // bottom of the modelled volume (anode, or plate-2 bottom Cu)
  double zMax = 0.;        // top of the modelled volume (= zWire)

  // x of hole m (0 … nHolesX−1) on a plate with lattice offset offXCm.  The
  // canonical lattice is centred on the cell, so every hole box lies strictly
  // inside one period and the boxes tile it exactly.
  double HoleX(int m, double offXCm) const {
    return (m - 0.5 * (nHolesX - 1)) * pitchCm + latShiftCm + offXCm;
  }
};

// Shortest signed offset of `d` under a period — i.e. the distance to the
// nearest lattice point, in (−period/2, +period/2].
double WrapToCell(double d, double period) {
  if (period <= 0.) return d;
  d = std::fmod(d, period);
  if (d >  0.5 * period) d -= period;
  if (d < -0.5 * period) d += period;
  return d;
}

// Owns the media, solids, geometry and neBEM component of the unit cell.
// Lives for the whole run (neBEM references the geometry during field lookups).
class DthgemDetector {
 public:
  DthgemDetector(const GeometryConfig& g, const FieldConfig& f, MediumMagboltz& gas) {
    geom_ = ComputeGeom(g, f);
    diel1_.SetDielectricConstant(geom_.p1.epsDiel);
    diel2_.SetDielectricConstant(geom_.p2.epsDiel);

    const double hy  = geom_.cellYCm / 2.0;   // cell half-width in y
    const double hxCell = geom_.cellXCm / 2.0;
    const auto sec = static_cast<std::size_t>(g.holeSectors);

    // Wire cathode: one wire per cell at x = 0, running along y.  Its half-length
    // is half the cell, so the periodic copies concatenate into a continuous
    // wire.  neBEM meshes a SolidWire as a line-charge primitive (Solid::IsWire),
    // which is what makes a 50 µm conductor affordable next to millimetre plates.
    auto wire = std::make_unique<SolidWire>(0., 0., geom_.zWire, geom_.rWireCm, hy,
                                            0., 1., 0.);
    wire->SetBoundaryPotential(geom_.vWire);
    wire->SetLabel(kElecWire);
    geo_.AddSolid(wire.get(), &cu_);
    solids_.push_back(std::move(wire));

    AddPlate(geom_.p1, sec, diel1_, kElec1Top, kElec1Bot);
    AddPlate(geom_.p2, sec, diel2_, kElec2Top, kElec2Bot);

    // Anode readout plate one induction gap below plate 2.  Labelled so neBEM
    // solves its true Shockley–Ramo weighting field (1 V here, 0 V on all
    // others).  With the anode disabled there is no plate: plate 2's bottom
    // copper is the reference electrode and the volume ends at its surface.
    if (geom_.anodeOn) {
      auto anode = std::make_unique<SolidBox>(0., 0., geom_.zAnode, hxCell, hy, 0.);
      anode->SetBoundaryPotential(geom_.vAnode);
      anode->SetLabel(kElecAnode);
      geo_.AddSolid(anode.get(), &cu_);
      solids_.push_back(std::move(anode));
    }

    // The gas fills all space not occupied by a solid.
    geo_.SetMedium(&gas);

    // neBEM solver: one periodic cell tiled in x and y.  Translation (not
    // mirror) periodicity, because a staggered second plate or a wire sitting
    // between holes leaves the cell without a mirror plane.
    nebem_.SetGeometry(&geo_);
    nebem_.SetTargetElementSize(g.targetElementSizeUm * 1.e-4);
    nebem_.SetMinMaxNumberOfElements(static_cast<std::size_t>(g.minElements),
                                     static_cast<std::size_t>(g.maxElements));
    nebem_.SetPeriodicityX(geom_.cellXCm);
    nebem_.SetPeriodicityY(geom_.cellYCm);
    const auto pc = static_cast<std::size_t>(g.periodicCopies);
    nebem_.SetPeriodicCopies(pc, pc, 0);
    // Performance: evaluate full elements only for the central cell / first ring,
    // and cheap primitive-averaged properties for the more distant periodic
    // copies.  Without this neBEM evaluates every element for every field call
    // (the default), which makes the field-map sampling intractably slow.  The
    // near field — inside the holes, where the avalanche lives — is unaffected.
    nebem_.SetPrimAfter(1);
    nebem_.SetWtFldPrimAfter(1);
    nebem_.UseLUInversion();
  }

  bool Initialise() { return nebem_.Initialise(); }
  ComponentNeBem3d& Component() { return nebem_; }
  const DthgemGeom& Geom() const { return geom_; }

  // True if (x, y, z) is in the gas, i.e. not inside a conductor or dielectric.
  // Used to tag absorbing nodes when sampling the transport grid (ComponentGrid
  // carries no material information of its own).
  //
  // This is an explicit analytic test rather than a GeometrySimple::GetMedium
  // lookup, because GeometrySimple only knows the solids at their *literal*
  // positions.  The field is periodic and the sampled grid covers one cell, so
  // a staggered plate — or a hole lattice shifted to put the wire between holes
  // — puts material across the cell edge where no literal solid sits, and the
  // lookup would report gas inside copper.  Wrapping to the nearest lattice
  // point is correct for any offset, and is also far cheaper than a solid walk
  // over the millions of nodes a sampling pass visits.
  bool InGas(const double x, const double y, const double z) const {
    const auto& g = geom_;
    // Wire (infinite along y, one per cell in x).
    const double dzw = z - g.zWire;
    if (std::abs(dzw) <= g.rWireCm) {
      const double dxw = WrapToCell(x, g.cellXCm);
      if (dxw * dxw + dzw * dzw <= g.rWireCm * g.rWireCm) return false;
    }
    if (InPlate(g.p1, x, y, z)) return false;
    if (InPlate(g.p2, x, y, z)) return false;
    // The bounding electrode planes are zero-thickness patches; flag the node
    // layer that lands on them so the grid has no gas there.
    if (g.anodeOn && z <= g.zAnode) return false;
    return true;
  }

 private:
  // Inside plate `p`'s copper or dielectric?  Material everywhere in the plate's
  // z-band except within the hole radius of the nearest lattice point.
  static bool InPlate(const PlateGeom& p, const double x, const double y, const double z) {
    if (z > p.zTopCuTop || z < p.zBotCuBot) return false;
    const double dx = WrapToCell(x - p.offXCm - p.latShiftCm, p.pitchCm);
    const double dy = WrapToCell(y - p.offYCm, p.pitchCm);
    const double r2 = dx * dx + dy * dy;
    // Copper faces use the etched-back opening; the dielectric uses the drilled hole.
    const bool inCopper = (z >= p.zDielHalf + p.zCen) || (z <= p.zCen - p.zDielHalf);
    const double rOpen = inCopper ? p.rCuCm : p.rHoleCm;
    return r2 >= rOpen * rOpen;
  }

  // Emit one plate's three solids (top Cu / dielectric / bottom Cu) as a row of
  // hole cells tiling the periodic cell in x.
  void AddPlate(const PlateGeom& p, const std::size_t sec, MediumPlastic& diel,
                const char* labelTop, const char* labelBot) {
    const double hx = geom_.pitchCm / 2.0;   // one hole cell, not the whole periodic cell
    const double hy = geom_.pitchCm / 2.0;
    const double rCu = p.rCuCm;
    const double zTopCu = p.zCen + p.zDielHalf + p.tCuCm / 2.0;
    const double zBotCu = p.zCen - p.zDielHalf - p.tCuCm / 2.0;
    for (int m = 0; m < geom_.nHolesX; ++m) {
      const double xc = geom_.HoleX(m, p.offXCm);
      const double yc = p.offYCm;
      if (p.tCuCm > 0.) {
        auto topCu = std::make_unique<SolidHole>(xc, yc, zTopCu, rCu, rCu, hx, hy,
                                                 p.tCuCm / 2.0);
        topCu->SetSectors(sec);
        topCu->SetBoundaryPotential(p.vTop);
        topCu->SetLabel(labelTop);
        geo_.AddSolid(topCu.get(), &cu_);
        solids_.push_back(std::move(topCu));

        auto botCu = std::make_unique<SolidHole>(xc, yc, zBotCu, rCu, rCu, hx, hy,
                                                 p.tCuCm / 2.0);
        botCu->SetSectors(sec);
        botCu->SetBoundaryPotential(p.vBot);
        botCu->SetLabel(labelBot);
        geo_.AddSolid(botCu.get(), &cu_);
        solids_.push_back(std::move(botCu));
      }
      auto foil = std::make_unique<SolidHole>(xc, yc, p.zCen, p.rHoleCm, p.rHoleCm,
                                              hx, hy, p.zDielHalf);
      foil->SetSectors(sec);
      foil->SetBoundaryDielectric();
      geo_.AddSolid(foil.get(), &diel);
      solids_.push_back(std::move(foil));
    }
  }

  static DthgemGeom ComputeGeom(const GeometryConfig& g, const FieldConfig& f) {
    DthgemGeom o;
    o.pitchCm    = g.holePitchUm * 1.e-4;
    o.nHolesX    = g.holesPerWire;
    o.cellXCm    = o.nHolesX * o.pitchCm;
    o.cellYCm    = o.pitchCm;
    // Where the canonical lattice (m − (N−1)/2)·p already puts a hole depends on
    // the parity of N: odd N has a hole at x = 0 (under the wire), even N has them
    // at ±p/2 (between wires).  So the half-pitch shift has to follow that parity,
    // or `wire_between_holes` means the opposite of what it says for even N.
    const bool evenN = (o.nHolesX % 2 == 0);
    o.latShiftCm = (g.wireBetweenHoles != evenN) ? 0.5 * o.pitchCm : 0.;
    o.rWireCm    = g.wireDiameterUm * 0.5e-4;
    o.anodeOn    = g.anodeEnabled;
    o.dDriftCm    = g.driftGapMm    * 0.1;
    o.dTransferCm = g.transferGapMm * 0.1;
    o.dIndCm      = g.anodeEnabled ? g.inductionGapMm * 0.1 : 0.;

    auto fillPlate = [&o, &g](const PlateConfig& c) {
      PlateGeom p;
      p.rHoleCm   = c.holeDiameterUm * 0.5e-4;
      p.rCuCm     = p.rHoleCm + c.rimUm * 1.e-4;
      p.tDielCm   = c.plateThicknessUm  * 1.e-4;
      p.tCuCm     = c.copperThicknessUm * 1.e-4;
      p.epsDiel   = DielectricEpsR(c.dielectric);
      p.offXCm    = c.offsetXUm * 1.e-4;
      p.offYCm    = c.offsetYUm * 1.e-4;
      p.zDielHalf = p.tDielCm / 2.0;
      p.pitchCm   = o.pitchCm;
      p.latShiftCm = o.latShiftCm;
      p.sectors   = g.holeSectors;
      return p;
    };
    o.p1 = fillPlate(g.thgem1);
    o.p2 = fillPlate(g.thgem2);

    // ── z stack, anchored at the bottom ──────────────────────────────────────
    o.zAnode        = 0.;
    o.p2.zBotCuBot  = o.zAnode + o.dIndCm;
    o.p2.zCen       = o.p2.zBotCuBot + o.p2.tCuCm + o.p2.zDielHalf;
    o.p2.zTopCuTop  = o.p2.zCen + o.p2.zDielHalf + o.p2.tCuCm;
    o.p1.zBotCuBot  = o.p2.zTopCuTop + o.dTransferCm;
    o.p1.zCen       = o.p1.zBotCuBot + o.p1.tCuCm + o.p1.zDielHalf;
    o.p1.zTopCuTop  = o.p1.zCen + o.p1.zDielHalf + o.p1.tCuCm;
    o.zWire         = o.p1.zTopCuTop + o.dDriftCm;
    o.zMin          = o.anodeOn ? o.zAnode : o.p2.zBotCuBot;
    o.zMax          = o.zWire;

    // ── Physics fields → electrode potentials ────────────────────────────────
    // The bottom-most electrode is the 0 V reference and electrons drift −z
    // toward it.
    const double eDriftVcm    = f.eDriftKvcm     * 1000.0;
    const double eTransferVcm = f.eTransferKvcm  * 1000.0;
    const double eIndVcm      = f.eInductionKvcm * 1000.0;
    o.vAnode   = 0.0;
    o.p2.vBot  = o.anodeOn ? (o.vAnode - eIndVcm * o.dIndCm) : 0.0;
    o.p2.vTop  = o.p2.vBot - f.deltaVThgem2V;
    o.p1.vBot  = o.p2.vTop - eTransferVcm * o.dTransferCm;
    o.p1.vTop  = o.p1.vBot - f.deltaVThgem1V;
    o.vWire    = o.p1.vTop - eDriftVcm * o.dDriftCm;
    return o;
  }

  MediumConductor cu_;
  MediumPlastic   diel1_, diel2_;
  GeometrySimple  geo_;
  ComponentNeBem3d nebem_;
  std::vector<std::unique_ptr<Solid>> solids_;
  DthgemGeom geom_;
};

// ─── Field maps and validation ────────────────────────────────────────────────

// The reference hole axis: plate 1's hole nearest x = 0.  All on-axis profiles
// and the map slices are taken through it.  With a staggered second plate no
// single line passes through both plates' holes — that is inherent to the
// geometry, and the reason the maps also carry a y–z slice.
void PlateHoleAxis(const DthgemGeom& g, const PlateGeom& p, double& x, double& y) {
  x = g.HoleX(0, p.offXCm);
  for (int m = 1; m < g.nHolesX; ++m) {
    const double xm = g.HoleX(m, p.offXCm);
    if (std::abs(xm) < std::abs(x)) x = xm;
  }
  y = p.offYCm;
}

// The reference axis for the maps and profiles: plate 1's hole nearest x = 0.
void ReferenceHoleAxis(const DthgemGeom& g, double& xRef, double& yRef) {
  PlateHoleAxis(g, g.p1, xRef, yRef);
}

// Sample the solved field on two slices through the reference hole axis — x–z
// (across the wires) and y–z (along them) — plus the on-axis profile, and write
// them to the ROOT file for the GUI's E-Field tab.  Unlike the single-plate
// sibling the two slices are not equivalent: the wires break the x/y symmetry.
void DumpFieldMap(Garfield::Component& cmp, const DthgemGeom& g, TDirectory* dir) {
  if (!dir) return;
  double xRef = 0., yRef = 0., x2 = 0., y2 = 0.;
  ReferenceHoleAxis(g, xRef, yRef);
  PlateHoleAxis(g, g.p2, x2, y2);
  const double xLo = xRef - g.cellXCm, xHi = xRef + g.cellXCm;   // two cells (periodicity)
  const double yLo = yRef - g.cellYCm, yHi = yRef + g.cellYCm;
  const double zLo = g.zMin, zHi = g.zMax;

  TH2D hMag("h_field_mag", "|E| (x-z through the hole axis);x [cm];z [cm]",
            kMapNx, xLo, xHi, kMapNz, zLo, zHi);
  TH2D hPot("h_potential", "Potential (x-z);x [cm];z [cm]",
            kMapNx, xLo, xHi, kMapNz, zLo, zHi);
  TH2D hEz("h_field_ez", "E_{z} (x-z);x [cm];z [cm]",
           kMapNx, xLo, xHi, kMapNz, zLo, zHi);
  TH2D hEx("h_field_ex", "E_{x} (x-z);x [cm];z [cm]",
           kMapNx, xLo, xHi, kMapNz, zLo, zHi);
  TH2D hMagYz("h_field_mag_yz", "|E| (y-z along the wire);y [cm];z [cm]",
              kMapNy, yLo, yHi, kMapNz, zLo, zHi);
  TH2D hPotYz("h_potential_yz", "Potential (y-z);y [cm];z [cm]",
              kMapNy, yLo, yHi, kMapNz, zLo, zHi);
  hMag.SetDirectory(nullptr);   hPot.SetDirectory(nullptr);
  hEz.SetDirectory(nullptr);    hEx.SetDirectory(nullptr);
  hMagYz.SetDirectory(nullptr); hPotYz.SetDirectory(nullptr);

  std::vector<double> axZ, axE, axV, axEz;
  axZ.reserve(kMapNz); axE.reserve(kMapNz); axV.reserve(kMapNz); axEz.reserve(kMapNz);
  // A staggered second plate has its holes elsewhere in x, so the plate-1 axis
  // runs through its dielectric.  Dump a second set of profiles on plate 2's own
  // hole axis; when the plates are aligned the two simply coincide.
  std::vector<double> ax2E, ax2V, ax2Ez;
  ax2E.reserve(kMapNz); ax2V.reserve(kMapNz); ax2Ez.reserve(kMapNz);

  for (int iz = 0; iz < kMapNz; ++iz) {
    const double z = zLo + (iz + 0.5) * (zHi - zLo) / kMapNz;
    for (int ix = 0; ix < kMapNx; ++ix) {
      const double x = xLo + (ix + 0.5) * (xHi - xLo) / kMapNx;
      double ex = 0, ey = 0, ez = 0, v = 0;
      int status = 0;
      Garfield::Medium* m = nullptr;
      cmp.ElectricField(x, yRef, z, ex, ey, ez, v, m, status);
      hMag.SetBinContent(ix + 1, iz + 1,
                         std::sqrt(ex * ex + ey * ey + ez * ez) / 1000.0);  // kV/cm
      hPot.SetBinContent(ix + 1, iz + 1, v);
      hEz.SetBinContent(ix + 1, iz + 1, ez / 1000.0);   // kV/cm, signed
      hEx.SetBinContent(ix + 1, iz + 1, ex / 1000.0);
    }
    for (int iy = 0; iy < kMapNy; ++iy) {
      const double y = yLo + (iy + 0.5) * (yHi - yLo) / kMapNy;
      double ex = 0, ey = 0, ez = 0, v = 0;
      int status = 0;
      Garfield::Medium* m = nullptr;
      cmp.ElectricField(xRef, y, z, ex, ey, ez, v, m, status);
      hMagYz.SetBinContent(iy + 1, iz + 1,
                           std::sqrt(ex * ex + ey * ey + ez * ez) / 1000.0);
      hPotYz.SetBinContent(iy + 1, iz + 1, v);
    }
    // On-axis profile through the reference hole.
    double ex = 0, ey = 0, ez = 0, v = 0; int status = 0;
    Garfield::Medium* m = nullptr;
    cmp.ElectricField(xRef, yRef, z, ex, ey, ez, v, m, status);
    axZ.push_back(z);
    axE.push_back(std::sqrt(ex * ex + ey * ey + ez * ez) / 1000.0);
    axEz.push_back(ez / 1000.0);
    axV.push_back(v);

    cmp.ElectricField(x2, y2, z, ex, ey, ez, v, m, status);
    ax2E.push_back(std::sqrt(ex * ex + ey * ey + ez * ez) / 1000.0);
    ax2Ez.push_back(ez / 1000.0);
    ax2V.push_back(v);
  }

  const int n = static_cast<int>(axZ.size());
  TGraph gAxisE(n, axZ.data(), axE.data());
  gAxisE.SetName("g_axis_field");
  gAxisE.SetTitle("On-axis |E|;z [cm];|E| [kV/cm]");
  TGraph gAxisEz(n, axZ.data(), axEz.data());
  gAxisEz.SetName("g_axis_ez");
  gAxisEz.SetTitle("On-axis E_{z};z [cm];E_{z} [kV/cm]");
  TGraph gAxisV(n, axZ.data(), axV.data());
  gAxisV.SetName("g_axis_potential");
  gAxisV.SetTitle("On-axis potential;z [cm];V [V]");
  TGraph gAxisE2(n, axZ.data(), ax2E.data());
  gAxisE2.SetName("g_axis_field_p2");
  gAxisE2.SetTitle("|E| on the THGEM 2 hole axis;z [cm];|E| [kV/cm]");
  TGraph gAxisEz2(n, axZ.data(), ax2Ez.data());
  gAxisEz2.SetName("g_axis_ez_p2");
  gAxisEz2.SetTitle("E_{z} on the THGEM 2 hole axis;z [cm];E_{z} [kV/cm]");
  TGraph gAxisV2(n, axZ.data(), ax2V.data());
  gAxisV2.SetName("g_axis_potential_p2");
  gAxisV2.SetTitle("Potential on the THGEM 2 hole axis;z [cm];V [V]");

  dir->cd();
  hMag.Write("h_field_mag");
  hPot.Write("h_potential");
  hEz.Write("h_field_ez");
  hEx.Write("h_field_ex");
  hMagYz.Write("h_field_mag_yz");
  hPotYz.Write("h_potential_yz");
  gAxisE.Write("g_axis_field");
  gAxisEz.Write("g_axis_ez");
  gAxisV.Write("g_axis_potential");
  gAxisE2.Write("g_axis_field_p2");
  gAxisEz2.Write("g_axis_ez_p2");
  gAxisV2.Write("g_axis_potential_p2");
  std::cout << "  Field maps dumped (" << kMapNx << "x" << kMapNz << " x-z, "
            << kMapNy << "x" << kMapNz << " y-z, on-axis profiles).\n";
}

// Field-surface estimate at a cathode wire (Sauli 1977 eq. 2.3): the drift-gap
// voltage divided by the wire's capacitance per unit length.  Only an estimate —
// it assumes a wire plane between two ground planes — but it is the right order
// of magnitude and answers the question the Magboltz table cares about: does the
// tabulated field range reach the largest field an electron will ever see?
double WireSurfaceFieldVcm(const DthgemGeom& g) {
  const double sCm = g.cellXCm;                 // wire pitch
  const double rCm = g.rWireCm;
  const double dV  = std::abs(g.vWire - g.p1.vTop);
  const double cap = std::log(sCm / (2. * M_PI * rCm)) + M_PI * g.dDriftCm / sCm;
  if (cap <= 0. || rCm <= 0.) return 0.;
  return dV / (rCm * cap);
}

// Walk the reference hole axis and check the field is physically sane before any
// charge is transported.  The dominant failure mode of a periodic neBEM solve is
// a *reversed* on-axis field in one of the gaps: the tiled wire and anode patches
// only approximate infinite structures, and a truncated periodic sum flips the
// sign mid-gap, trapping every drifting charge.  It is silent, and it wastes
// hours downstream, so it is checked explicitly and loudly.
//
// Sign convention: the bottom electrode is the 0 V reference and the wire is the
// most negative, so the potential falls with z and E_z = -dV/dz is POSITIVE
// everywhere in the gas.  Electrons (charge -e) are pushed to -z, toward the
// readout.  Returns false if any gap is reversed.
std::size_t ValidateField(Garfield::Component& cmp, const DthgemGeom& g,
                          const GasConfig& gas, const FieldConfig& f,
                          const GeometryConfig& gc) {
  double xRef = 0., yRef = 0., x2 = 0., y2 = 0.;
  ReferenceHoleAxis(g, xRef, yRef);
  PlateHoleAxis(g, g.p2, x2, y2);

  // Each zone is sampled on an axis that is actually *gas* there.  A staggered
  // second plate has its holes somewhere else in x, so the plate-1 axis runs
  // through plate 2's dielectric — sampling the hole field there would report a
  // meaningless (and, since the field inside a foil is weak and can point either
  // way, spuriously "reversed") result.
  // `appliedKvcm` / `key` are set for the *gaps*, whose field is dialled in
  // directly.  A hole is driven by its plate's dV, not by a field key, so it
  // carries none — a reversal there is never a "you asked for zero field" case.
  struct Zone {
    const char* name; double zLo, zHi, x, y;
    double appliedKvcm; const char* key;
  };
  std::vector<Zone> zones;
  if (g.anodeOn)
    zones.push_back({"induction", g.zAnode, g.p2.zBotCuBot, x2, y2,
                     f.eInductionKvcm, "fields.e_induction_kvcm"});
  zones.push_back({"THGEM2 hole", g.p2.zBotCuBot, g.p2.zTopCuTop, x2,   y2, -1., nullptr});
  zones.push_back({"transfer",    g.p2.zTopCuTop, g.p1.zBotCuBot, xRef, yRef,
                   f.eTransferKvcm, "fields.e_transfer_kvcm"});
  zones.push_back({"THGEM1 hole", g.p1.zBotCuBot, g.p1.zTopCuTop, xRef, yRef, -1., nullptr});
  zones.push_back({"drift",       g.p1.zTopCuTop, g.zWire,        xRef, yRef,
                   f.eDriftKvcm, "fields.e_drift_kvcm"});

  const bool staggered = (std::abs(x2 - xRef) > 1e-9 || std::abs(y2 - yRef) > 1e-9);
  std::cout << "\n  Field validation on the THGEM 1 hole axis (x = "
            << FormatNumber(xRef, 5) << " cm, y = " << FormatNumber(yRef, 5) << " cm)";
  if (staggered)
    std::cout << ", THGEM 2 on its own axis (x = " << FormatNumber(x2, 5)
              << " cm, y = " << FormatNumber(y2, 5) << " cm)";
  std::cout << ":\n";
  std::size_t warnings = 0;
  double peakOverall = 0.;
  // Gaps whose reversal is explained by their own applied field being ~0.
  std::vector<Zone> starvedGaps, otherReversed;
  constexpr int kSamples = 60;
  for (const auto& z : zones) {
    // Inset by 2 % of the zone so a sample never lands exactly on a conductor.
    const double pad = 0.02 * (z.zHi - z.zLo);
    double ezMin = 1e30, ezMax = -1e30, ePeak = 0., vLo = 0., vHi = 0.;
    for (int i = 0; i < kSamples; ++i) {
      const double zz = z.zLo + pad +
                        (z.zHi - z.zLo - 2. * pad) * i / (kSamples - 1.);
      double ex = 0, ey = 0, ez = 0, v = 0; int status = 0;
      Garfield::Medium* m = nullptr;
      cmp.ElectricField(z.x, z.y, zz, ex, ey, ez, v, m, status);
      ezMin = std::min(ezMin, ez);
      ezMax = std::max(ezMax, ez);
      ePeak = std::max(ePeak, std::sqrt(ex * ex + ey * ey + ez * ez));
      if (i == 0) vLo = v;
      if (i == kSamples - 1) vHi = v;
    }
    peakOverall = std::max(peakOverall, ePeak);
    const bool reversed  = ezMin <= 0.;
    const bool vFalling  = vHi < vLo;   // potential must fall as z rises
    std::cout << "    " << std::setw(12) << std::left << z.name << std::right
              << "  Ez " << std::setw(9) << FormatNumber(ezMin / 1000., 3)
              << " .. " << std::setw(9) << FormatNumber(ezMax / 1000., 3) << " kV/cm"
              << "   peak |E| " << std::setw(8) << FormatNumber(ePeak / 1000., 2) << " kV/cm"
              << "   dV " << std::setw(9) << FormatNumber(vHi - vLo, 1) << " V";
    if (reversed || !vFalling) {
      std::cout << "   <-- REVERSED";
      ++warnings;
      // A gap with no potential across it is reversed *by construction*: the
      // neighbouring hole fields are the only thing acting there.
      constexpr double kStarvedKvcm = 0.05;
      if (z.key && z.appliedKvcm >= 0. && z.appliedKvcm < kStarvedKvcm)
        starvedGaps.push_back(z);
      else
        otherReversed.push_back(z);
    }
    std::cout << "\n";
  }

  const double eWire = WireSurfaceFieldVcm(g);
  std::cout << "    wire surface (estimate)  |E| ~ "
            << FormatNumber(eWire / 1000., 2) << " kV/cm\n";

  const double needed = std::max(peakOverall, eWire);
  if (needed > gas.eFieldMaxVcm) {
    std::cout << "\n  WARNING: the largest field in the detector ("
              << FormatNumber(needed / 1000., 1) << " kV/cm) exceeds the Magboltz "
              << "table ceiling gas.e_field_max_vcm = "
              << FormatNumber(gas.eFieldMaxVcm / 1000., 1) << " kV/cm.\n"
              << "           Transport there is extrapolated; raise e_field_max_vcm to "
              << "at least " << FormatNumber(1.5 * needed / 1000., 0)
              << " kV/cm (a new gas table will be generated).\n";
    ++warnings;
  }
  for (const Zone& z : starvedGaps) {
    std::cout << "\n  WARNING: the on-axis field is reversed in the " << z.name
              << " gap, whose applied\n           field " << z.key << " is "
              << FormatNumber(z.appliedKvcm, 3) << " kV/cm.  With no potential across "
                 "the gap the\n           neighbouring hole fields are the only thing "
                 "acting there, so they reverse it\n           near the boundary.  That "
                 "is the configuration, not the solve: raise\n           "
              << z.key << " to sweep charge through the gap.\n";
  }
  if (!otherReversed.empty()) {
    std::cout << "\n  WARNING: the on-axis field is reversed in:";
    for (const Zone& z : otherReversed) std::cout << " " << z.name;
    std::cout << ".\n           With a field applied across it that is almost always too "
                 "few periodic\n           copies: raise geometry.periodic_copies (currently "
              << gc.periodicCopies << ") and re-run.\n";
  }
  if (warnings == 0) {
    std::cout << "  Field validation passed: E_z > 0 in every gap, potential falls "
                 "monotonically toward the wire.\n";
  }
  return warnings;
}

// Estimate how long an electron needs to cross the whole stack, from just below
// the wire plane to the bottom electrode, by integrating dz / v_drift(|E|).  This
// is precisely the quantity simulation.time_window_ns has to cover, and getting it
// wrong is silent: every primary ends as StatusOutsideTimeWindow in the drift gap
// and the run reports no avalanche at all, which reads like a broken field rather
// than a too-short window.
//
// A wire cathode makes this easy to underestimate twice over.  "e_drift_kvcm" is
// the gap *average*, while the local field sags well below it in the bulk of the
// gap; and the field is strongly non-uniform across the cell — weakest at the
// corners, far from both a wire and a hole, where it can be several times smaller
// than on the hole axis.  So the drift gap is scanned at several lateral positions
// and the slowest one is taken; below the first plate the charge is inside the
// funnel and the hole axes are representative.
//
// Ignores diffusion and the sideways path into a hole, so it remains a lower bound.
struct TransitEstimate {
  double axisNs  = 0.;   // hole axis, all the way down
  double worstNs = 0.;   // slowest lateral start in the drift gap, then the axis
};

TransitEstimate EstimateTransitTimeNs(Garfield::Component& cmp, const DthgemGeom& g,
                                      MediumMagboltz& gas) {
  double xRef = 0., yRef = 0., x2 = 0., y2 = 0.;
  ReferenceHoleAxis(g, xRef, yRef);
  PlateHoleAxis(g, g.p2, x2, y2);

  // Time to fall from zHi to zLo along a fixed (x, y), or along the per-plate hole
  // axes when `followAxes` is set.
  auto integrate = [&](double x, double y, double zHi, double zLo,
                       bool followAxes) {
    const int steps = 1200;
    const double dz = (zHi - zLo) / steps;
    double t = 0.;
    for (int i = 0; i < steps; ++i) {
      const double z = zHi - (i + 0.5) * dz;
      double px = x, py = y;
      if (followAxes) {
        const bool onP2 = (z <= g.p2.zTopCuTop);
        px = onP2 ? x2 : xRef;
        py = onP2 ? y2 : yRef;
      }
      double ex = 0, ey = 0, ez = 0, v = 0; int status = 0;
      Garfield::Medium* m = nullptr;
      cmp.ElectricField(px, py, z, ex, ey, ez, v, m, status);
      double vx = 0., vy = 0., vz = 0.;
      if (!gas.ElectronVelocity(ex, ey, ez, 0., 0., 0., vx, vy, vz)) continue;
      const double speed = std::sqrt(vx * vx + vy * vy + vz * vz);   // cm/ns
      if (speed <= 0.) continue;
      t += dz / speed;
    }
    return t;
  };

  TransitEstimate out;
  out.axisNs = integrate(0., 0., g.zMax, g.zMin, /*followAxes=*/true);

  // Below the first plate every path is in the funnel; only the drift gap differs.
  const double tBelow = integrate(0., 0., g.p1.zTopCuTop, g.zMin, /*followAxes=*/true);
  const double hx = g.cellXCm / 2.0, hy = g.cellYCm / 2.0;
  const std::array<std::pair<double, double>, 5> probes{{
      {xRef, yRef},                    // on the hole axis
      {hx, hy}, {hx, 0.}, {0., hy},    // cell edges and the corner
      {0.5 * hx, 0.5 * hy},
  }};
  double slowestDrift = 0.;
  for (const auto& [px, py] : probes) {
    slowestDrift = std::max(
        slowestDrift,
        integrate(px, py, g.zMax, g.p1.zTopCuTop, /*followAxes=*/false));
  }
  out.worstNs = slowestDrift + tBelow;
  return out;
}

// ─── Electrode weighting fields (true neBEM solve, sampled to the grid) ───────
// Each read-out electrode's Shockley-Ramo weighting field (1 V on it, 0 V on the
// others) is solved by neBEM, sampled onto the transport grid via
// ComponentGrid::SaveWeightingField, and used both for the induced signal and for
// the Weighting Field display.  ComponentGrid holds one weighting field per
// instance, so there is one grid per electrode.

// Write one electrode's weighting map (x-z slice through the reference hole axis)
// into the run's ROOT file for the GUI's Weighting Field tab, read back from its
// loaded grid.
void DumpWeightingMap(TDirectory* dir, const std::string& id,
                      Garfield::Component& wgrid, const DthgemGeom& g) {
  if (!dir) return;
  double xRef = 0., yRef = 0.;
  ReferenceHoleAxis(g, xRef, yRef);
  const double xLo = xRef - g.cellXCm, xHi = xRef + g.cellXCm;
  const double zLo = g.zMin, zHi = g.zMax;

  TH2D hW(("h_wpot_" + id).c_str(),
          (id + " weighting potential (neBEM);x [cm];z [cm]").c_str(),
          kMapNx, xLo, xHi, kMapNz, zLo, zHi);
  TH2D hWE(("h_wfield_mag_" + id).c_str(),
           (id + " |E_{w}| (neBEM);x [cm];z [cm]").c_str(),
           kMapNx, xLo, xHi, kMapNz, zLo, zHi);
  hW.SetDirectory(nullptr);
  hWE.SetDirectory(nullptr);

  std::vector<double> axZ, axW;
  axZ.reserve(kMapNz);
  axW.reserve(kMapNz);

  for (int iz = 0; iz < kMapNz; ++iz) {
    const double z = zLo + (iz + 0.5) * (zHi - zLo) / kMapNz;
    for (int ix = 0; ix < kMapNx; ++ix) {
      const double x = xLo + (ix + 0.5) * (xHi - xLo) / kMapNx;
      double wx = 0., wy = 0., wz = 0.;
      wgrid.WeightingField(x, yRef, z, wx, wy, wz, id);      // label ignored by the grid
      hW.SetBinContent(ix + 1, iz + 1, wgrid.WeightingPotential(x, yRef, z, id));
      hWE.SetBinContent(ix + 1, iz + 1, std::sqrt(wx * wx + wy * wy + wz * wz));
    }
    axZ.push_back(z);
    axW.push_back(wgrid.WeightingPotential(xRef, yRef, z, id));
  }

  TGraph gAxisW(static_cast<int>(axZ.size()), axZ.data(), axW.data());
  gAxisW.SetName(("g_axis_wpot_" + id).c_str());
  gAxisW.SetTitle((id + " on-axis weighting potential;z [cm];W").c_str());

  dir->cd();
  hW.Write();
  hWE.Write();
  gAxisW.Write();
}

// ─── neBEM -> ComponentGrid sampling and caching ──────────────────────────────

// Sample the neBEM field onto the grid nodes and write a ComponentGrid "xyz"
// cache file with a trailing in-solid flag (1 = gas, 0 = inside copper/dielectric
// -> absorbing).  The flag is what lets electrons terminate on the electrodes:
// ComponentGrid has no material map, so without it charges drift through metal.
void SampleFieldToFile(ComponentNeBem3d& cmp, const DthgemDetector& det,
                       const DthgemGeom& g, const GeometryConfig& gc,
                       const std::string& file) {
  // Write atomically via a temp file + rename: an interrupted or crashing sample
  // must never leave a truncated file that looks like a valid cache on the next run.
  const std::string tmp = file + ".part";
  {
    std::ofstream out(tmp);
    if (!out) throw std::runtime_error("Cannot write field cache: " + tmp);
    out << std::setprecision(8);
    const int NX = gc.gridNx, NY = gc.gridNy, NZ = gc.gridNz;
    const double hx = g.cellXCm / 2.0, hy = g.cellYCm / 2.0;
    const double dx = 2. * hx / std::max(NX - 1, 1);
    const double dy = 2. * hy / std::max(NY - 1, 1);
    const double dz = (g.zMax - g.zMin) / std::max(NZ - 1, 1);
    const std::size_t total =
        static_cast<std::size_t>(NX) * static_cast<std::size_t>(NY) *
        static_cast<std::size_t>(NZ);
    std::size_t done = 0, nextPct = 10, nNonFinite = 0;
    for (int i = 0; i < NX; ++i) {
      const double x = -hx + i * dx;
      for (int j = 0; j < NY; ++j) {
        const double y = -hy + j * dy;
        for (int k = 0; k < NZ; ++k) {
          const double z = g.zMin + k * dz;
          double ex = 0, ey = 0, ez = 0, v = 0; int status = 0;
          Garfield::Medium* m = nullptr;
          cmp.ElectricField(x, y, z, ex, ey, ez, v, m, status);
          const int flag = det.InGas(x, y, z) ? 1 : 0;
          // A node landing on the wire axis sits on the 1/r singularity of
          // neBEM's line-charge primitive and comes back non-finite.  Such a
          // node is *inside* the conductor (InGas already flags it absorbing),
          // so zero is the right field there — and a bare "nan" in the file
          // makes ComponentGrid::LoadData reject the whole cache.
          if (!std::isfinite(ex) || !std::isfinite(ey) ||
              !std::isfinite(ez) || !std::isfinite(v)) {
            ex = ey = ez = 0.;
            if (!std::isfinite(v)) v = 0.;
            ++nNonFinite;
          }
          out << x << ' ' << y << ' ' << z << ' '
              << ex << ' ' << ey << ' ' << ez << ' ' << v << ' ' << flag << '\n';
          if (++done * 100 >= nextPct * total) {
            std::cout << "    sampling " << nextPct << "%\n";
            nextPct += 10;
          }
        }
      }
    }
    out.flush();
    if (!out) throw std::runtime_error("Write error while sampling field cache: " + tmp);
    if (nNonFinite > 0) {
      std::cout << "    " << nNonFinite << " node(s) on a conductor singularity "
                   "(wire axis) zeroed and marked absorbing.\n";
    }
  }  // close the stream before renaming
  fs::rename(tmp, file);
}

// Replace any non-finite token (nan / inf) in a whitespace-separated numeric file
// with 0, in place.  Needed for the files ComponentGrid::SaveWeightingField writes:
// a grid node landing exactly on the wire axis sits on the 1/r singularity of
// neBEM's line-charge primitive and is sampled as "nan", which then makes
// ComponentGrid::LoadData reject the *whole* file.  Such a node is inside the
// conductor, where the weighting field is zero and no charge ever reaches, so
// zeroing it is both correct and local.  (The transport-field sampler guards the
// same case inline; this is the version for a file Garfield wrote itself.)
// Returns the number of tokens scrubbed.
std::size_t ScrubNonFinite(const std::string& file) {
  std::ifstream in(file);
  if (!in) throw std::runtime_error("Cannot read for scrubbing: " + file);
  const std::string tmp = file + ".part";
  std::ofstream out(tmp);
  if (!out) throw std::runtime_error("Cannot write while scrubbing: " + tmp);

  std::size_t nFixed = 0;
  std::string line, token;
  while (std::getline(in, line)) {
    if (line.find_first_of("nNiI") == std::string::npos) {   // fast path: no nan/inf
      out << line << '\n';
      continue;
    }
    std::istringstream ls(line);
    bool first = true;
    while (ls >> token) {
      // Match the literal spelling rather than round-tripping through operator>>:
      // libc++'s numeric extraction *rejects* "nan"/"inf" instead of parsing them,
      // so a parse-then-isfinite test silently passes them straight through.
      std::string lower = token;
      std::transform(lower.begin(), lower.end(), lower.begin(),
                     [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      if (lower.find("nan") != std::string::npos ||
          lower.find("inf") != std::string::npos) { token = "0"; ++nFixed; }
      if (!first) out << ' ';
      out << token;
      first = false;
    }
    out << '\n';
  }
  out.flush();
  if (!out) throw std::runtime_error("Write error while scrubbing: " + tmp);
  out.close();
  in.close();
  fs::rename(tmp, file);
  return nFixed;
}

// Count the lines in a file.  Used to detect a truncated field cache: a short
// file is not rejected by ComponentGrid::LoadElectricField (it silently leaves the
// missing nodes at zero, which would run the avalanche in a bogus ~zero field), so
// the node count must be validated against the grid before the cache is trusted.
std::size_t CountFileLines(const std::string& file) {
  std::ifstream in(file);
  std::size_t n = 0;
  std::string line;
  while (std::getline(in, line)) ++n;
  return n;
}

// The geometry half of a cache key: everything that changes the *shape* of the
// problem.  Shared by the transport-field and weighting-field keys so the two
// can never disagree about which geometry they describe.
std::string GeometryKey(const GeometryConfig& g) {
  auto I = [](double v) {
    return std::to_string(static_cast<long long>(std::llround(v)));
  };
  auto plate = [&I](const PlateConfig& p) {
    std::ostringstream s;
    s << "h" << I(p.holeDiameterUm) << "t" << I(p.plateThicknessUm)
      << "c" << I(p.copperThicknessUm) << "_" << p.dielectric;
    if (p.rimUm    != 0.) s << "_rim" << I(p.rimUm);
    if (p.offsetXUm != 0. || p.offsetYUm != 0.)
      s << "_off" << I(p.offsetXUm) << "x" << I(p.offsetYUm);
    return s.str();
  };
  std::ostringstream ss;
  ss << "p" << I(g.holePitchUm)
     << "_n" << g.holesPerWire << (g.wireBetweenHoles ? "b" : "o")
     << "_w" << I(g.wireDiameterUm)
     << "_A" << plate(g.thgem1)
     << "_B" << plate(g.thgem2)
     << "_dg" << FileSafeNumber(g.driftGapMm)
     << "_tg" << FileSafeNumber(g.transferGapMm);
  if (g.anodeEnabled) ss << "_ig" << FileSafeNumber(g.inductionGapMm);
  else                ss << "_noanode";
  ss << "_g" << g.gridNx << "x" << g.gridNy << "x" << g.gridNz
     << "_s" << g.holeSectors << "_pc" << g.periodicCopies;
  return ss.str();
}

// Cache filename for the sampled transport field, keyed by the geometry *and* the
// applied fields (mirrors the .gas caching): identical parameters reuse the neBEM
// sample instead of re-solving.
std::string DeriveFieldCacheName(const GeometryConfig& g, const FieldConfig& f) {
  auto I = [](double v) {
    return std::to_string(static_cast<long long>(std::llround(v)));
  };
  std::ostringstream ss;
  ss << "dthgem_field_" << GeometryKey(g)
     << "_dV" << I(f.deltaVThgem1V) << "-" << I(f.deltaVThgem2V)
     << "_Ed" << FileSafeNumber(f.eDriftKvcm)
     << "_Et" << FileSafeNumber(f.eTransferKvcm)
     << "_Ei" << FileSafeNumber(f.eInductionKvcm)
     << "_v1.txt";
  return ss.str();
}

// Cache filename for one electrode's sampled weighting field.  Keyed by the
// geometry and mesh *only* — a Shockley-Ramo weighting field depends on the
// electrode shapes, not on the applied voltages — so an entire dV scan reuses a
// single solve.
std::string DeriveWeightingCacheName(const GeometryConfig& g, const std::string& id) {
  auto I = [](double v) {
    return std::to_string(static_cast<long long>(std::llround(v)));
  };
  std::ostringstream ss;
  ss << "dthgem_wpot_" << id << "_" << GeometryKey(g)
     << "_e" << I(g.targetElementSizeUm)
     << "_n" << g.minElements << "-" << g.maxElements
     << "_v1.txt";
  return ss.str();
}

// ─── Sensor setup ─────────────────────────────────────────────────────────────

// One weighting grid per read-out electrode, each holding that electrode's neBEM
// weighting field sampled onto the transport grid.
void SetupSensor(Sensor& sensor, ComponentGrid& grid,
                 const std::vector<std::unique_ptr<ComponentGrid>>& wgrids,
                 const std::vector<std::string>& ids,
                 const DthgemGeom& g, const SimulationConfig& sim, int gridNz) {
  sensor.AddComponent(&grid);            // transport field + drift medium
  for (std::size_t e = 0; e < ids.size(); ++e) {
    sensor.AddElectrode(wgrids[e].get(), ids[e]);
  }

  const std::size_t nBins =
      static_cast<std::size_t>(std::round(sim.timeWindowNs / sim.timeStepNs));
  sensor.SetTimeWindow(0., sim.timeStepNs, nBins);

  // Wide in x/y (periodicity supplies the field for any cell), bounded in z to
  // the bottom electrode -> wire plane span: charges are collected when they
  // leave in z.  Several cells of lateral room let the avalanche and diffusion
  // spread, as in the Garfield GEM examples.
  //
  // Inset the z-bounds by one transport-grid cell so a charge is collected the
  // moment it reaches the last cell in front of an electrode.  With zmin exactly
  // at the anode the trilinear field in that final cell is too weak to push the
  // electron across the boundary, so it would otherwise hover ~one cell above
  // the anode and diffuse sideways along it for the whole time window --
  // producing spurious "anode-slide" drift lines (and StatusOutsideTimeWindow
  // fates) instead of a clean collection.  AvalancheMicroscopic stops a charge
  // when a step lands outside the area (StatusLeftDriftArea); raising zmin a
  // cell makes the bottom electrode absorb on contact.
  //
  // The same inset at the top is what keeps charge off the wires: the wire is
  // thinner than a grid cell, so no grid node ever falls inside it and the
  // in-solid flag cannot stop a charge there.  Terminating one cell below the
  // wire plane instead is exact for electrons (which drift away from the
  // cathode) and approximate for back-drifting ions.
  const double xy      = kSensorSpanCells * std::max(g.cellXCm, g.cellYCm);
  const double zMargin = (g.zMax - g.zMin) / std::max(1, gridNz - 1);
  sensor.SetArea(-xy, -xy, g.zMin + zMargin, xy, xy, g.zMax - zMargin);
}


// ─── Front-end amplifier (ported from tgc_sim) ────────────────────────────────
// One-pole RC low-pass, applied in place: y[k] = b·y[k−1] + (1−b)·x[k], b = e^{−Δt/τ}.
void ApplyOnePoleLowPass(std::vector<double>& x, const double dtNs, const double tauNs) {
  if (tauNs <= 0.) return;
  const double b = std::exp(-dtNs / tauNs);
  double y = 0.;
  for (auto& s : x) { y = b * y + (1. - b) * s; s = y; }
}

// Centred boxcar average over a finite acquisition aperture (no-op if window ≤ Δt).
void ApplyBoxcarAverage(std::vector<double>& x, const double dtNs, const double windowNs) {
  if (windowNs <= dtNs || x.empty()) return;
  const std::size_t nWin =
      std::max<std::size_t>(1, static_cast<std::size_t>(std::llround(windowNs / dtNs)));
  if (nWin <= 1) return;
  std::vector<double> prefix(x.size() + 1, 0.);
  for (std::size_t i = 0; i < x.size(); ++i) prefix[i + 1] = prefix[i] + x[i];
  const std::size_t left = (nWin - 1) / 2, right = nWin / 2;
  std::vector<double> y(x.size(), 0.);
  for (std::size_t i = 0; i < x.size(); ++i) {
    const std::size_t lo = i > left ? i - left : 0;
    const std::size_t hi = std::min(x.size() - 1, i + right);
    y[i] = (prefix[hi + 1] - prefix[lo]) / static_cast<double>(hi + 1 - lo);
  }
  x.swap(y);
}

// Pass a binned induced current i [fC/ns ≡ µA] through the transimpedance amplifier and
// return the output voltage [mV].  The CIVIDEC C2-TCT follows the input current within its
// band (no differentiation): apply the intrinsic upper-bandwidth low-pass, the gain·R_in
// (I→V) scale, then an optional output aperture.  A conductive readout pad has no input-cap
// current sink, so (unlike a resistive readout) there is no extra input low-pass.
std::vector<double> AmplifierOutputMv(const std::vector<double>& iFcNs, const double dtNs,
                                      const AmplifierConfig& amp) {
  const double gain = std::pow(10., amp.gainDb / 20.);          // dB → linear voltage gain
  const double tauLpHighNs = 1e9 / (2. * M_PI * amp.bandwidthHighHz);
  const double mvPerFcPerNs = gain * amp.inputImpedanceOhm * 1e-3;  // i[µA]·gain·R → mV
  std::vector<double> v(iFcNs);
  ApplyOnePoleLowPass(v, dtNs, tauLpHighNs);
  for (auto& s : v) s *= mvPerFcPerNs;
  ApplyBoxcarAverage(v, dtNs, amp.outputSampleNs);
  return v;
}

// ─── Per-distance simulation loop ─────────────────────────────────────────────

// Everything one read-out electrode needs for a run: the per-event current
// buffers, the tree branches, the profiles and the accumulated charges.  The
// readout set is a config knob, so these are built from the resolved electrode
// list instead of being spelled out once per electrode.
struct ElectrodeChannel {
  std::string id;
  std::vector<double> buf, bufE, bufI;                  // raw [fC/ns], this event
  std::vector<float>  sig, sigE, sigI, amp, ampInt;     // tree branch payloads
  float               charge = 0.f;                     // integrated charge [fC]
  std::vector<double> charges;                          // over events, for the summary
  std::unique_ptr<TH1D>     hCharge;
  std::unique_ptr<TProfile> pSig, pSigE, pSigI, pAmp, pAmpInt;
  // The bottom-most electrode *collects* the avalanche, so its raw integral is
  // negative; negate it for a conventionally positive collected charge.  Every
  // other electrode sees a bipolar induced signal whose net charge is ~0 and is
  // kept as-is.
  bool collecting = false;
};

DistanceSummary RunDistancePoint(const Config& cfg, const DthgemGeom& g,
                                 std::optional<double> distOptMm,
                                 Sensor& sensor, TDirectory* distDir,
                                 std::optional<double> fixedXCm = std::nullopt) {
  const auto& sim = cfg.simulation;
  const auto& ids = *cfg.readout.electrodes;

  const double halfXCm = g.cellXCm / 2.0;
  const double halfYCm = g.cellYCm / 2.0;
  const double driftGapMm = g.dDriftCm * 10.0;
  double xRef = 0., yRef = 0.;
  ReferenceHoleAxis(g, xRef, yRef);

  const std::size_t nBins =
      static_cast<std::size_t>(std::round(sim.timeWindowNs / sim.timeStepNs));

  // ── Histograms ──────────────────────────────────────────────────────────────
  TH1D hNprimary("h_n_primary_electrons",
                 "Primary electrons per event;N_{e,primary};Events", 400, -0.5, 399.5);
  TH1D hAvalSize("h_avalanche_size",
                 "Total avalanche size;N_{e,total};Events", 200, 0., 0.);
  TH1D hGain1("h_gain_thgem1", "THGEM 1 gain;G_{1};Events", 200, 0., 0.);
  TH1D hGain2("h_gain_thgem2", "THGEM 2 gain;G_{2};Events", 200, 0., 0.);
  TH1D hTransfer("h_transfer_efficiency",
                 "Charge transferred into THGEM 2;#epsilon_{transfer};Events",
                 110, 0., 1.1);
  for (TH1* h : std::initializer_list<TH1*>{&hNprimary, &hAvalSize, &hGain1,
                                            &hGain2, &hTransfer})
    h->SetDirectory(nullptr);

  auto MkProf = [&](const std::string& name, const std::string& title) {
    auto p = std::make_unique<TProfile>(name.c_str(), title.c_str(),
                                        static_cast<int>(nBins), 0., sim.timeWindowNs);
    p->SetDirectory(nullptr);
    return p;
  };

  // ── Per-event signal tree ────────────────────────────────────────────────────
  TTree signalTree("t_signals", "Per-event signal waveforms");
  signalTree.SetDirectory(nullptr);

  std::vector<std::unique_ptr<ElectrodeChannel>> chans;
  chans.reserve(ids.size());
  // The bottom-most read-out electrode in the stack is the collecting one.
  const std::string collectingId = g.anodeOn ? kElecAnode : kElec2Bot;
  for (const auto& id : ids) {
    auto ch = std::make_unique<ElectrodeChannel>();
    ch->id = id;
    ch->collecting = (id == collectingId);
    ch->buf.assign(nBins, 0.);  ch->bufE.assign(nBins, 0.); ch->bufI.assign(nBins, 0.);
    ch->sig.assign(nBins, 0.f); ch->sigE.assign(nBins, 0.f); ch->sigI.assign(nBins, 0.f);
    ch->amp.assign(nBins, 0.f); ch->ampInt.assign(nBins, 0.f);
    ch->charges.reserve(sim.nEvents);
    ch->hCharge = std::make_unique<TH1D>(
        ("h_" + id + "_charge").c_str(),
        ("Induced charge on " + id + ";Q [fC];Events").c_str(), 200, 0., 0.);
    ch->hCharge->SetDirectory(nullptr);
    ch->pSig    = MkProf("p_" + id + "_signal",
                         "Mean " + id + " signal;t [ns];#LTi#GT [fC/ns]");
    ch->pSigE   = MkProf("p_" + id + "_electron",
                         "Mean " + id + " e^{-} signal;t [ns];#LTi_{e}#GT [fC/ns]");
    ch->pSigI   = MkProf("p_" + id + "_ion",
                         "Mean " + id + " ion signal;t [ns];#LTi_{ion}#GT [fC/ns]");
    ch->pAmp    = MkProf("p_" + id + "_amp",
                         "Mean " + id + " amplifier output;t [ns];#LTV#GT [mV]");
    ch->pAmpInt = MkProf("p_" + id + "_amp_int",
                         "Integrated " + id + " amp output;t [ns];#LT#int V dt#GT [mV ns]");
    chans.push_back(std::move(ch));
  }

  int evtId = 0;
  float evtGain1 = 0.f, evtGain2 = 0.f, evtTransfer = 0.f;
  int   evtBorn1 = 0, evtBorn2 = 0, evtEnter2 = 0;
  signalTree.Branch("event", &evtId, "event/I");
  for (auto& ch : chans) {
    signalTree.Branch((ch->id + "_charge_fC").c_str(), &ch->charge,
                      (ch->id + "_charge_fC/F").c_str());
    signalTree.Branch(ch->id.c_str(),               &ch->sig);
    signalTree.Branch((ch->id + "_e").c_str(),      &ch->sigE);
    signalTree.Branch((ch->id + "_i").c_str(),      &ch->sigI);
    signalTree.Branch((ch->id + "_amp").c_str(),    &ch->amp);
    signalTree.Branch((ch->id + "_amp_int").c_str(), &ch->ampInt);
  }
  // Cascade diagnostics, per event.
  signalTree.Branch("gain_thgem1",    &evtGain1,    "gain_thgem1/F");
  signalTree.Branch("gain_thgem2",    &evtGain2,    "gain_thgem2/F");
  signalTree.Branch("transfer_eff",   &evtTransfer, "transfer_eff/F");
  signalTree.Branch("n_born_thgem1",  &evtBorn1,    "n_born_thgem1/I");
  signalTree.Branch("n_born_thgem2",  &evtBorn2,    "n_born_thgem2/I");
  signalTree.Branch("n_entered_thgem2", &evtEnter2, "n_entered_thgem2/I");

  // ── 3D track branches ────────────────────────────────────────────────────────
  std::vector<float> primaryX, primaryY, primaryZ;
  std::vector<float> cloudX,   cloudY,   cloudZ;
  std::vector<float> avalX,    avalY,    avalZ;
  std::vector<int>   avalNpts;
  std::vector<float> ionX,     ionY,     ionZ;
  std::vector<int>   ionNpts;
  signalTree.Branch("primary_x", &primaryX);
  signalTree.Branch("primary_y", &primaryY);
  signalTree.Branch("primary_z", &primaryZ);
  signalTree.Branch("cloud_x",   &cloudX);
  signalTree.Branch("cloud_y",   &cloudY);
  signalTree.Branch("cloud_z",   &cloudZ);
  signalTree.Branch("aval_x",    &avalX);
  signalTree.Branch("aval_y",    &avalY);
  signalTree.Branch("aval_z",    &avalZ);
  signalTree.Branch("aval_npts", &avalNpts);
  signalTree.Branch("ion_x",     &ionX);
  signalTree.Branch("ion_y",     &ionY);
  signalTree.Branch("ion_z",     &ionZ);
  signalTree.Branch("ion_npts",  &ionNpts);
  // The avalanche drift-line branches can reach hundreds of kB per event.  With the
  // default 32 kB basket they spill into several baskets, and uproot (used by the GUI)
  // mis-parses the multi-basket TObjArrayOfTBaskets that ROOT then embeds in the TTree.
  // A large basket keeps each branch in a single basket, which uproot reads fine.
  signalTree.SetBasketSize("*", 24 * 1024 * 1024);

  // ── Transport objects ────────────────────────────────────────────────────────
  const int nPrimary = std::max(1,
      static_cast<int>(std::round(cfg.source.energyKeV * 1.e3 / cfg.gas.wValueEV)));

  AvalancheMicroscopic aval(&sensor);
  if (sim.maxAvalancheSize > 0) aval.EnableAvalancheSizeLimit(sim.maxAvalancheSize);
  if (sim.storeDriftLines) aval.EnableDriftLines(true);
  // Compute each electrode's induced signal from its neBEM weighting *potential*
  // (Q per step = q·ΔW), not the weighting field: the potential is smooth on the
  // sampled grid, so the signals and their integrals are accurate for all electrodes.
  aval.UseWeightingPotential(true);
  // Bound the *transport* in time.  Sensor::SetTimeWindow only bins the induced signal;
  // without this an electron that drifts slowly (or stalls) is tracked indefinitely.
  // Charges still in flight at the end of the window end as StatusOutsideTimeWindow.
  aval.SetTimeWindow(0., sim.timeWindowNs);

  // Ion drift uses AvalancheMC (Monte-Carlo drift) rather than DriftLineRKF: the
  // RKF integrator has no step-count or time bound, so a single ion near a field
  // stagnation point loops indefinitely (hang) with unbounded path storage (OOM).
  // AvalancheMC steps by a fixed distance (bounds a normal ion by geometry) and
  // honours a time window (SetTimeWindow), the backstop that terminates a trapped ion.
  std::optional<AvalancheMC> ionDrift;
  if (sim.enableIonDrift) {
    ionDrift.emplace(&sensor);
    ionDrift->EnableDriftLines(true);        // populate EndPoint::path for the 3D view
    ionDrift->UseWeightingPotential(true);   // signal from the weighting potential (as above)
    if (sim.ionMaxStepUm > 0.) ionDrift->SetDistanceSteps(sim.ionMaxStepUm * 1.e-4);
    ionDrift->SetTimeWindow(0., sim.ionTimeWindowNs);
    std::cout << "  Ion drift: AvalancheMC, " << sim.ionMaxStepUm
              << " um steps, " << sim.ionTimeWindowNs << " ns time window.\n";
  }

  std::vector<double> primaryCounts, avalancheSizes;
  std::vector<double> gains1, gains2, transfers, born1s, born2s;

  std::size_t nInteracted = 0;
  const std::size_t progressStep = std::max<std::size_t>(1, sim.nEvents / 10);
  const std::string distLabel = distOptMm.has_value()
      ? FormatNumber(*distOptMm) + " mm" : "random";

  // Where a charge ended, in stack terms.  Collection efficiency and attachment
  // are the two loss channels a cascade lives or dies by, and in a two-stage
  // stack the *stage* a charge was lost in is the thing worth knowing.
  auto inHole = [](const PlateGeom& p, double x, double y) {
    const double dx = WrapToCell(x - p.offXCm - p.latShiftCm, p.pitchCm);
    const double dy = WrapToCell(y - p.offYCm, p.pitchCm);
    return std::hypot(dx, dy) < p.rHoleCm;
  };
  auto classifyZone = [&g, &inHole](double x, double y, double z) -> std::string {
    if (z > g.p1.zTopCuTop) return "drift";
    if (z >= g.p1.zBotCuBot) return inHole(g.p1, x, y) ? "thgem1-hole" : "thgem1-plate";
    if (z > g.p2.zTopCuTop) return "transfer";
    if (z >= g.p2.zBotCuBot) return inHole(g.p2, x, y) ? "thgem2-hole" : "thgem2-plate";
    return g.anodeOn ? "induction" : "below-stack";
  };

  std::size_t nMultiplied = 0;
  std::map<std::string, int> primaryFate;

  // ── Event loop ───────────────────────────────────────────────────────────────
  auto tEvent = std::chrono::steady_clock::now();
  for (std::size_t ev = 0; ev < sim.nEvents; ++ev) {
    sensor.ClearSignal();

    // Start position: (x, y) within the periodic cell, z at the configured height
    // above THGEM 1's top-copper surface (the same reference as the single-plate
    // sibling, so the two are directly comparable).  A fixed x pins y to the
    // reference hole row, so a scan in x crosses the hole and the wire in one line.
    const double x0 = fixedXCm.has_value()
                          ? *fixedXCm
                          : gRandom->Uniform(-halfXCm, halfXCm);
    const double y0 = fixedXCm.has_value()
                          ? yRef
                          : gRandom->Uniform(-halfYCm, halfYCm);

    const double heightMm = distOptMm.has_value()
                                ? *distOptMm
                                : gRandom->Uniform(0., driftGapMm);
    double z0 = g.p1.zTopCuTop + heightMm * 0.1;   // mm → cm above THGEM 1
    z0 = std::max(g.p1.zTopCuTop + 1.e-4, std::min(g.zWire - 1.e-4, z0));

    // Transport one representative electron and scale by nPrimary: the mean
    // per-electrode charge is exactly linear in the number of primaries, and
    // tracking all ~215 of them would cost that factor in runtime for nothing.
    ++nInteracted;
    hNprimary.Fill(nPrimary);
    primaryCounts.push_back(static_cast<double>(nPrimary));

    aval.AvalancheElectron(x0, y0, z0, 0., 0.1);  // 0.1 eV ≈ thermal
    int ne = 0, ni = 0;
    aval.GetAvalancheSize(ne, ni);
    const int totalAvalElectrons = ne * nPrimary;
    hAvalSize.Fill(static_cast<double>(totalAvalElectrons));
    avalancheSizes.push_back(static_cast<double>(totalAvalElectrons));

    const std::size_t nEp = aval.GetNumberOfElectronEndpoints();

    // Fate of this event's primary electron (endpoint 0 is track 0, the primary).
    if (ne > 1) ++nMultiplied;
    if (nEp > 0) {
      double fx0, fy0, fz0, ft0, fe0, fx1, fy1, fz1, ft1, fe1; int fst;
      aval.GetElectronEndpoint(0, fx0, fy0, fz0, ft0, fe0,
                                  fx1, fy1, fz1, ft1, fe1, fst);
      ++primaryFate[DriftStatusToString(fst) + " @ " + classifyZone(fx1, fy1, fz1)];
    }

    // ── Cascade diagnostics ──────────────────────────────────────────────────
    // Where each secondary was *born* says which stage multiplied it; a track
    // that starts above THGEM 2 and ends at or below its top copper is charge
    // transferred into the second stage.  Together these separate a poor total
    // gain into "stage 1 is weak" and "the transfer gap loses the charge".
    evtBorn1 = evtBorn2 = evtEnter2 = 0;
    for (std::size_t i = 0; i < nEp; ++i) {
      double bx, by, bz, bt, be, ex, ey, ez, et, ee; int st;
      aval.GetElectronEndpoint(i, bx, by, bz, bt, be, ex, ey, ez, et, ee, st);
      if (i > 0) {   // endpoint 0 is the primary, not a multiplication product
        if (bz <= g.p1.zTopCuTop && bz >= g.p1.zBotCuBot) ++evtBorn1;
        else if (bz <= g.p2.zTopCuTop && bz >= g.p2.zBotCuBot) ++evtBorn2;
      }
      if (bz > g.p2.zTopCuTop && ez <= g.p2.zTopCuTop) ++evtEnter2;
    }
    const double gain1 = 1.0 + evtBorn1;
    const double transferEff = gain1 > 0. ? evtEnter2 / gain1 : 0.;
    const double gain2 = evtEnter2 > 0
                             ? (evtEnter2 + evtBorn2) / static_cast<double>(evtEnter2)
                             : 0.;
    evtGain1 = static_cast<float>(gain1);
    evtGain2 = static_cast<float>(gain2);
    evtTransfer = static_cast<float>(transferEff);
    hGain1.Fill(gain1);
    if (evtEnter2 > 0) hGain2.Fill(gain2);
    hTransfer.Fill(std::min(1.1, transferEff));
    gains1.push_back(gain1);
    if (evtEnter2 > 0) gains2.push_back(gain2);
    transfers.push_back(transferEff);
    born1s.push_back(evtBorn1);
    born2s.push_back(evtBorn2);

    // Primary electron drift line (track 0).
    primaryX.clear(); primaryY.clear(); primaryZ.clear();
    {
      const std::size_t nPts = aval.GetNumberOfElectronDriftLinePoints(0);
      primaryX.reserve(nPts); primaryY.reserve(nPts); primaryZ.reserve(nPts);
      for (std::size_t ip = 0; ip < nPts; ++ip) {
        double px, py, pz, pt;
        aval.GetElectronDriftLinePoint(px, py, pz, pt, ip, /*track=*/0);
        primaryX.push_back(static_cast<float>(px));
        primaryY.push_back(static_cast<float>(py));
        primaryZ.push_back(static_cast<float>(pz));
      }
    }

    // Avalanche cloud: start positions of secondary electron tracks.
    cloudX.clear(); cloudY.clear(); cloudZ.clear();
    {
      const std::size_t nSec   = nEp > 0 ? nEp - 1 : 0;
      const std::size_t stride = (nSec > kMaxDispCloudPts && kMaxDispCloudPts > 0)
                                  ? nSec / kMaxDispCloudPts : 1;
      cloudX.reserve(std::min(nSec, kMaxDispCloudPts));
      for (std::size_t i = 1; i < nEp; i += stride) {
        double x0c, y0c, z0c, t0c, e0c, x1c, y1c, z1c, t1c, e1c; int stc;
        aval.GetElectronEndpoint(i, x0c, y0c, z0c, t0c, e0c,
                                    x1c, y1c, z1c, t1c, e1c, stc);
        cloudX.push_back(static_cast<float>(x0c));
        cloudY.push_back(static_cast<float>(y0c));
        cloudZ.push_back(static_cast<float>(z0c));
      }
    }

    // Avalanche-electron transport: full drift lines of a strided, capped sample of
    // the secondary electrons (requires store_drift_lines; otherwise these are just
    // endpoints, like the primary line above).  Stored as concatenated points with a
    // per-track length list, exactly like the ion paths, for the 3D transport view.
    avalX.clear(); avalY.clear(); avalZ.clear(); avalNpts.clear();
    {
      const std::size_t nSec   = nEp > 0 ? nEp - 1 : 0;
      const std::size_t stride = (nSec > kMaxDispElectronPaths && kMaxDispElectronPaths > 0)
                                  ? nSec / kMaxDispElectronPaths : 1;
      constexpr std::size_t kMaxPtsPerPath = 64;   // subsample: smooth line, small file
      for (std::size_t i = 1; i < nEp; i += stride) {
        const std::size_t nPts = aval.GetNumberOfElectronDriftLinePoints(i);
        if (nPts == 0) { avalNpts.push_back(0); continue; }
        const std::size_t pStride = std::max<std::size_t>(1, nPts / kMaxPtsPerPath);
        int written = 0;
        for (std::size_t ip = 0; ip < nPts; ip += pStride) {
          double ax, ay, az, at;
          aval.GetElectronDriftLinePoint(ax, ay, az, at, ip, i);
          avalX.push_back(static_cast<float>(ax));
          avalY.push_back(static_cast<float>(ay));
          avalZ.push_back(static_cast<float>(az));
          ++written;
        }
        // Always include the true endpoint so the line reaches its collection point.
        if ((nPts - 1) % pStride != 0) {
          double ax, ay, az, at;
          aval.GetElectronDriftLinePoint(ax, ay, az, at, nPts - 1, i);
          avalX.push_back(static_cast<float>(ax));
          avalY.push_back(static_cast<float>(ay));
          avalZ.push_back(static_cast<float>(az));
          ++written;
        }
        avalNpts.push_back(written);
      }
    }

    // Back-drift the avalanche ions from where they were created; AvalancheMC adds
    // the Ramo-induced current to the sensor and (for the first kMaxDispIonPaths)
    // the drift-line path is extracted for 3D display.  Only the first
    // sim.maxIonsDrifted are transported (0 = all): ions drift away from the
    // readout and induce ~nothing on it, so this bounds the high-gain runtime
    // without changing the signal.  DriftIon clears its ion container each call,
    // so GetIons() holds exactly the ion just drifted (with its full trajectory).
    ionX.clear(); ionY.clear(); ionZ.clear(); ionNpts.clear();
    if (sim.enableIonDrift) {
      const std::size_t nIons = (sim.maxIonsDrifted > 0)
          ? std::min(nEp, sim.maxIonsDrifted) : nEp;
      for (std::size_t i = 0; i < nIons; ++i) {
        double xi0, yi0, zi0, ti0, ei0, xi1, yi1, zi1, ti1, ei1; int st;
        aval.GetElectronEndpoint(i, xi0, yi0, zi0, ti0, ei0,
                                    xi1, yi1, zi1, ti1, ei1, st);
        const bool ok = ionDrift->DriftIon(xi0, yi0, zi0, ti0);
        const auto& ions = ionDrift->GetIons();
        if (!ok || ions.empty()) {
          const int driftStatus =
              ions.empty() ? Garfield::StatusCalculationAbandoned : ions.front().status;
          std::ostringstream msg;
          msg << "Ion drift failed for event " << ev << ", height " << distLabel
              << ", ion " << i << "/" << nEp
              << " from (" << xi0 << ", " << yi0 << ", " << zi0 << ") cm"
              << " at t=" << ti0 << " ns; end status "
              << DriftStatusToString(driftStatus) << " (" << driftStatus << "). "
              << "Ensure GARFIELD_INSTALL exposes an ion mobility table for "
              << cfg.gas.ionSpecies << "+ or disable simulation.enable_ion_drift.";
          throw std::runtime_error(msg.str());
        }
        if (i < kMaxDispIonPaths) {
          const auto& path = ions.front().path;
          ionNpts.push_back(static_cast<int>(path.size()));
          for (const auto& pt : path) {
            ionX.push_back(static_cast<float>(pt.x));
            ionY.push_back(static_cast<float>(pt.y));
            ionZ.push_back(static_cast<float>(pt.z));
          }
        }
      }
    }

    // Bin the induced current [fC/ns] on each read-out electrode, from its neBEM
    // weighting potential, and shape it through the front-end amplifier.
    for (auto& ch : chans) {
      double raw = 0.;
      for (std::size_t k = 0; k < nBins; ++k) {
        ch->buf[k]  = sensor.GetSignal(ch->id, k);
        ch->bufE[k] = sensor.GetElectronSignal(ch->id, k);
        ch->bufI[k] = sensor.GetIonSignal(ch->id, k);
        raw += ch->buf[k];
        const double t = (static_cast<double>(k) + 0.5) * sim.timeStepNs;
        ch->pSig->Fill(t,  ch->buf[k]  * nPrimary);
        ch->pSigE->Fill(t, ch->bufE[k] * nPrimary);
        ch->pSigI->Fill(t, ch->bufI[k] * nPrimary);
        ch->sig[k]  = static_cast<float>(ch->buf[k]  * nPrimary);
        ch->sigE[k] = static_cast<float>(ch->bufE[k] * nPrimary);
        ch->sigI[k] = static_cast<float>(ch->bufI[k] * nPrimary);
      }
      const double sign = ch->collecting ? -1.0 : 1.0;
      const double q = sign * raw * sim.timeStepNs * nPrimary;   // [fC]
      ch->charge = static_cast<float>(q);
      ch->charges.push_back(q);
      ch->hCharge->Fill(q);

      if (cfg.amplifier.enable) {
        std::vector<double> i(nBins);
        for (std::size_t k = 0; k < nBins; ++k) i[k] = ch->buf[k] * nPrimary;
        const auto v = AmplifierOutputMv(i, sim.timeStepNs, cfg.amplifier);
        double cum = 0.;
        for (std::size_t k = 0; k < nBins; ++k) {
          cum += v[k] * sim.timeStepNs;
          ch->amp[k]    = static_cast<float>(v[k]);
          ch->ampInt[k] = static_cast<float>(cum);
          const double t = (static_cast<double>(k) + 0.5) * sim.timeStepNs;
          ch->pAmp->Fill(t, v[k]);
          ch->pAmpInt->Fill(t, cum);
        }
      }
    }

    evtId = static_cast<int>(ev);
    signalTree.Fill();

    if (ev == 0) {
      const double dt =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - tEvent).count();
      std::cout << "  [timing] first event: " << FormatNumber(dt, 2) << " s"
                << " (" << ne << " e- tracked)\n";
    }

    if ((ev + 1) % progressStep == 0 || ev + 1 == sim.nEvents) {
      std::cout << "  height=" << distLabel << ": "
                << (ev + 1) << "/" << sim.nEvents << " events processed\n";
    }
  }

  // Primary-electron fate summary (diagnostic): multiply fraction + where/why each
  // primary ended, so a run that "shows no avalanche" can be read as collection loss
  // (on a plate), attachment, or something anomalous (e.g. outside time window).
  std::cout << "  [fate] multiplied " << nMultiplied << "/" << sim.nEvents
            << " events; primary endpoint:";
  for (const auto& [label, cnt] : primaryFate) {
    std::cout << " {" << label << ": " << cnt << "}";
  }
  std::cout << "\n";
  std::cout << "  [cascade] <G1> = " << FormatNumber(Mean(gains1), 2)
            << ", <transfer> = " << FormatNumber(Mean(transfers), 3)
            << ", <G2> = " << FormatNumber(Mean(gains2), 2)
            << ", <total e-> = " << FormatNumber(Mean(avalancheSizes), 1) << "\n";

  // ── Write histograms ─────────────────────────────────────────────────────────
  if (distDir) {
    distDir->cd();
    hNprimary.Write("h_n_primary_electrons");
    hAvalSize.Write("h_avalanche_size");
    hGain1.Write("h_gain_thgem1");
    hGain2.Write("h_gain_thgem2");
    hTransfer.Write("h_transfer_efficiency");
    for (auto& ch : chans) {
      ch->hCharge->Write();
      ch->pSig->Write();
      ch->pSigE->Write();
      ch->pSigI->Write();
      ch->pAmp->Write();
      ch->pAmpInt->Write();
    }
    signalTree.Write("t_signals");
  }

  // ── Build summary ─────────────────────────────────────────────────────────────
  DistanceSummary s;
  s.distanceMm          = distOptMm;
  s.xPositionCm         = fixedXCm;
  s.nEvents             = sim.nEvents;
  s.nInteracted         = nInteracted;
  s.interactionFraction = sim.nEvents > 0
                              ? static_cast<double>(nInteracted) / static_cast<double>(sim.nEvents)
                              : 0.;
  for (auto& ch : chans) {
    ElectrodeStats es;
    es.id           = ch->id;
    es.meanChargeFC = Mean(ch->charges);
    es.rmsChargeFC  = Rms(ch->charges, es.meanChargeFC);
    es.semChargeFC  = Sem(es.rmsChargeFC, ch->charges.size());
    s.electrodes.push_back(std::move(es));
  }
  s.meanPrimaryElectrons = Mean(primaryCounts);
  s.meanAvalancheSize    = Mean(avalancheSizes);
  s.rmsAvalancheSize     = Rms(avalancheSizes, s.meanAvalancheSize);
  s.semAvalancheSize     = Sem(s.rmsAvalancheSize, avalancheSizes.size());
  s.meanBornThgem1       = Mean(born1s);
  s.meanBornThgem2       = Mean(born2s);
  s.meanGain1            = Mean(gains1);
  s.meanGain2            = Mean(gains2);
  s.meanTransferEff      = Mean(transfers);
  return s;
}

// ─── Summary graphs ───────────────────────────────────────────────────────────

void WriteSummaryGraphs(const std::vector<DistanceSummary>& sums,
                        TDirectory* summaryDir, const fs::path& pngPath) {
  if (sums.empty()) return;
  const std::size_t n = sums.size();
  std::vector<double> x(n), xe(n, 0.);

  for (std::size_t i = 0; i < n; ++i)
    x[i] = sums[i].distanceMm.value_or(static_cast<double>(i));

  std::vector<TGraphErrors> graphs;
  auto MakeGraph = [&](const std::string& name, const std::string& title,
                       const std::vector<double>& y, const std::vector<double>& ye,
                       int marker) {
    TGraphErrors g(static_cast<int>(n), x.data(), y.data(), xe.data(), ye.data());
    g.SetName(name.c_str());
    g.SetTitle(title.c_str());
    g.SetMarkerStyle(marker);
    g.SetLineWidth(2);
    if (summaryDir) { summaryDir->cd(); g.Write(); }
    graphs.push_back(std::move(g));
  };

  // One charge graph per read-out electrode, in stack order, then the cascade
  // diagnostics.  The electrode set is a config knob, so the panel count follows it.
  const std::size_t nElec = sums.front().electrodes.size();
  for (std::size_t e = 0; e < nElec; ++e) {
    std::vector<double> q(n), qe(n);
    for (std::size_t i = 0; i < n; ++i) {
      q[i]  = sums[i].electrodes[e].meanChargeFC;
      qe[i] = sums[i].electrodes[e].semChargeFC;
    }
    const std::string& id = sums.front().electrodes[e].id;
    MakeGraph("g_" + id + "_charge",
              "Mean " + id + " charge;Drift-gap height [mm];Q [fC]",
              q, qe, 20 + static_cast<int>(e % 6));
  }
  {
    std::vector<double> gain(n), gainE(n), g1(n), g2(n), tr(n), zero(n, 0.);
    for (std::size_t i = 0; i < n; ++i) {
      gain[i]  = sums[i].meanAvalancheSize;
      gainE[i] = sums[i].semAvalancheSize;
      g1[i]    = sums[i].meanGain1;
      g2[i]    = sums[i].meanGain2;
      tr[i]    = sums[i].meanTransferEff;
    }
    MakeGraph("g_avalanche_size",
              "Mean avalanche size;Drift-gap height [mm];N_{e,total}", gain, gainE, 22);
    MakeGraph("g_gain_thgem1",
              "THGEM 1 gain;Drift-gap height [mm];G_{1}", g1, zero, 23);
    MakeGraph("g_gain_thgem2",
              "THGEM 2 gain;Drift-gap height [mm];G_{2}", g2, zero, 24);
    MakeGraph("g_transfer_efficiency",
              "Transfer efficiency;Drift-gap height [mm];#epsilon_{transfer}", tr, zero, 25);
  }

  const int nPads = static_cast<int>(graphs.size());
  const int nCols = std::min(4, std::max(1, nPads));
  const int nRows = (nPads + nCols - 1) / nCols;
  TCanvas canvas("c_dthgem_summary", "Double-THGEM summary", 600 * nCols, 500 * nRows);
  canvas.Divide(nCols, nRows);
  for (int i = 0; i < nPads; ++i) {
    canvas.cd(i + 1);
    graphs[static_cast<std::size_t>(i)].Draw("APL");
  }
  EnsureDirectory(pngPath.parent_path());
  canvas.SaveAs(pngPath.string().c_str());
}

// ─── CSV summary ─────────────────────────────────────────────────────────────

void WriteSummaryCsv(const fs::path& path, const std::vector<DistanceSummary>& sums) {
  std::ofstream f(path);
  if (!f) throw std::runtime_error("Cannot write CSV: " + path.string());
  if (sums.empty()) return;

  f << "source_distance_mm,x_position_cm,n_events,n_interacted,interaction_fraction";
  for (const auto& e : sums.front().electrodes)
    f << ",mean_" << e.id << "_charge_fC"
      << ",rms_"  << e.id << "_charge_fC"
      << ",sem_"  << e.id << "_charge_fC";
  f << ",mean_primary_electrons,mean_avalanche_size,rms_avalanche_size,"
       "sem_avalanche_size,mean_gain_thgem1,mean_gain_thgem2,mean_transfer_eff,"
       "mean_born_thgem1,mean_born_thgem2\n";

  f << std::fixed << std::setprecision(6);
  for (const auto& s : sums) {
    if (s.distanceMm) f << *s.distanceMm; else f << "random";
    f << ',';
    if (s.xPositionCm.has_value()) f << *s.xPositionCm;
    f << ','
      << s.nEvents             << ','
      << s.nInteracted         << ','
      << s.interactionFraction;
    for (const auto& e : s.electrodes)
      f << ',' << e.meanChargeFC << ',' << e.rmsChargeFC << ',' << e.semChargeFC;
    f << ',' << s.meanPrimaryElectrons
      << ',' << s.meanAvalancheSize
      << ',' << s.rmsAvalancheSize
      << ',' << s.semAvalancheSize
      << ',' << s.meanGain1
      << ',' << s.meanGain2
      << ',' << s.meanTransferEff
      << ',' << s.meanBornThgem1
      << ',' << s.meanBornThgem2 << '\n';
  }
}

// ─── Config echo ──────────────────────────────────────────────────────────────

json PlateToJson(const PlateConfig& p) {
  return {
    {"hole_diameter_um",    p.holeDiameterUm},
    {"plate_thickness_um",  p.plateThicknessUm},
    {"copper_thickness_um", p.copperThicknessUm},
    {"rim_um",              p.rimUm},
    {"dielectric_material", p.dielectric},
    {"offset_x_um",         p.offsetXUm},
    {"offset_y_um",         p.offsetYUm}
  };
}

json PlateGeomToJson(const PlateGeom& p) {
  return {
    {"sectors",         p.sectors},
    {"z_cen_cm",        p.zCen},
    {"z_top_cu_top_cm", p.zTopCuTop},
    {"z_bot_cu_bot_cm", p.zBotCuBot},
    {"z_diel_half_cm",  p.zDielHalf},
    {"r_hole_cm",       p.rHoleCm},
    {"r_cu_cm",         p.rCuCm},
    {"off_x_cm",        p.offXCm},
    {"off_y_cm",        p.offYCm},
    {"v_top",           p.vTop},
    {"v_bot",           p.vBot}
  };
}

json ConfigToJson(const Config& cfg, const DthgemGeom& g) {
  json jSrc = {{"energy_keV", cfg.source.energyKeV}};
  jSrc["source_distances_mm"] = cfg.source.fixedDistMm.has_value()
                                     ? json(*cfg.source.fixedDistMm) : json(nullptr);
  jSrc["x_positions_cm"] = cfg.source.fixedXCmList.has_value()
                               ? json(*cfg.source.fixedXCmList) : json(nullptr);

  // The hole lattice, echoed so the GUI's overlays and 3D view do not have to
  // re-derive it (and drift out of sync with the C++).
  std::vector<double> holeX1, holeX2;
  for (int m = 0; m < g.nHolesX; ++m) {
    holeX1.push_back(g.HoleX(m, g.p1.offXCm));
    holeX2.push_back(g.HoleX(m, g.p2.offXCm));
  }

  return {
    {"geometry", {
      {"hole_pitch_um",          cfg.geometry.holePitchUm},
      {"wire_diameter_um",       cfg.geometry.wireDiameterUm},
      {"holes_per_wire",         cfg.geometry.holesPerWire},
      {"wire_between_holes",     cfg.geometry.wireBetweenHoles},
      {"drift_gap_mm",           cfg.geometry.driftGapMm},
      {"transfer_gap_mm",        cfg.geometry.transferGapMm},
      {"induction_gap_mm",       cfg.geometry.inductionGapMm},
      {"anode_enabled",          cfg.geometry.anodeEnabled},
      {"thgem1",                 PlateToJson(cfg.geometry.thgem1)},
      {"thgem2",                 PlateToJson(cfg.geometry.thgem2)},
      {"target_element_size_um", cfg.geometry.targetElementSizeUm},
      {"min_elements",           cfg.geometry.minElements},
      {"max_elements",           cfg.geometry.maxElements},
      {"periodic_copies",        cfg.geometry.periodicCopies},
      {"hole_sectors",           cfg.geometry.holeSectors},
      {"grid_nx",                cfg.geometry.gridNx},
      {"grid_ny",                cfg.geometry.gridNy},
      {"grid_nz",                cfg.geometry.gridNz}
    }},
    {"fields", {
      {"e_drift_kvcm",     cfg.fields.eDriftKvcm},
      {"delta_v_thgem1_V", cfg.fields.deltaVThgem1V},
      {"e_transfer_kvcm",  cfg.fields.eTransferKvcm},
      {"delta_v_thgem2_V", cfg.fields.deltaVThgem2V},
      {"e_induction_kvcm", cfg.fields.eInductionKvcm}
    }},
    {"readout", {
      {"electrodes", cfg.readout.electrodes.has_value()
                         ? json(*cfg.readout.electrodes) : json(nullptr)}
    }},
    // Derived electrode potentials [V] and cell geometry [cm], echoed for the GUI.
    {"derived", {
      {"v_wire",       g.vWire},
      {"v_thgem1_top", g.p1.vTop},
      {"v_thgem1_bot", g.p1.vBot},
      {"v_thgem2_top", g.p2.vTop},
      {"v_thgem2_bot", g.p2.vBot},
      {"v_anode",      g.anodeOn ? g.vAnode : g.p2.vBot},
      {"anode_enabled", g.anodeOn},
      {"z_wire_cm",    g.zWire},
      {"z_anode_cm",   g.zAnode},
      {"z_min_cm",     g.zMin},
      {"z_max_cm",     g.zMax},
      {"r_wire_cm",    g.rWireCm},
      {"pitch_cm",     g.pitchCm},
      {"cell_x_cm",    g.cellXCm},
      {"cell_y_cm",    g.cellYCm},
      {"n_holes_x",    g.nHolesX},
      {"lattice_shift_cm", g.latShiftCm},
      {"hole_x_thgem1_cm", holeX1},
      {"hole_x_thgem2_cm", holeX2},
      {"wire_x_cm",    std::vector<double>{0.0}},   // one wire per cell, at the cell centre
      {"thgem1",       PlateGeomToJson(g.p1)},
      {"thgem2",       PlateGeomToJson(g.p2)}
    }},
    {"source", jSrc},
    {"gas", {
      {"gas1",                   cfg.gas.gas1},
      {"gas1_fraction_pct",      cfg.gas.frac1},
      {"gas2",                   cfg.gas.gas2},
      {"ion_species",            cfg.gas.ionSpecies},
      {"temperature_K",          cfg.gas.temperatureK},
      {"pressure_Torr",          cfg.gas.pressureTorr},
      {"enable_penning",         cfg.gas.enablePenning},
      {"n_magboltz_collisions",  cfg.gas.nCollisions},
      {"max_electron_energy_eV", cfg.gas.maxElectronEnergyEV},
      {"transport_max_energy_eV", cfg.gas.transportMaxEnergyEV},
      {"n_field_points",         cfg.gas.nFieldPoints},
      {"e_field_min_vcm",        cfg.gas.eFieldMinVcm},
      {"e_field_max_vcm",        cfg.gas.eFieldMaxVcm},
      {"w_value_eV",             cfg.gas.wValueEV}
    }},
    {"simulation", {
      {"n_events",           cfg.simulation.nEvents},
      {"max_avalanche_size", cfg.simulation.maxAvalancheSize},
      {"time_window_ns",     cfg.simulation.timeWindowNs},
      {"time_step_ns",       cfg.simulation.timeStepNs},
      {"enable_ion_drift",   cfg.simulation.enableIonDrift},
      {"store_drift_lines",  cfg.simulation.storeDriftLines},
      {"ion_max_step_um",    cfg.simulation.ionMaxStepUm},
      {"ion_time_window_ns", cfg.simulation.ionTimeWindowNs},
      {"max_ions_drifted",   cfg.simulation.maxIonsDrifted},
      {"random_seed",        cfg.simulation.randomSeed}
    }},
    {"amplifier", {
      {"enable",              cfg.amplifier.enable},
      {"gain_db",             cfg.amplifier.gainDb},
      {"input_impedance_ohm", cfg.amplifier.inputImpedanceOhm},
      {"bandwidth_high_hz",   cfg.amplifier.bandwidthHighHz},
      {"output_sample_ns",    cfg.amplifier.outputSampleNs}
    }}
  };
}

std::string BuildRunFolderName(const Config& cfg) {
  std::time_t now = std::time(nullptr);
  std::tm tm_local = *std::localtime(&now);
  std::ostringstream ss;
  ss << std::put_time(&tm_local, "%y%m%d_%H-%M__")
     << "dV" << static_cast<int>(cfg.fields.deltaVThgem1V)
     << "-"  << static_cast<int>(cfg.fields.deltaVThgem2V)
     << "V__";
  if (cfg.simulation.nEvents == 0) ss << "field";      // field-only run
  else                             ss << "n" << cfg.simulation.nEvents;
  return ss.str();
}

} // namespace

// ─── main ─────────────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
  try {
    std::cout << std::unitbuf;   // stream the log to the GUI in real time

    gROOT->SetBatch(true);
    gStyle->SetOptStat(1110);
    TH1::AddDirectory(false);
    TH1::StatOverflows(true);
    const auto opts = ParseCli(argc, argv);
    Config cfg = LoadConfig(opts.configPath);

    const auto seed = static_cast<UInt_t>(cfg.simulation.randomSeed);
    gRandom->SetSeed(seed);
    // AvalancheMicroscopic and AvalancheMC draw from Garfield's own engine, not
    // ROOT's gRandom, so both must be seeded for a reproducible run.  SetEngine
    // copies the engine by value — seed it first.
    Garfield::RandomEngineRoot rngEngine;
    rngEngine.SetSeed(seed);
    Garfield::Random::SetEngine(rngEngine);

    if (opts.singleDistanceMm)
      cfg.source.fixedDistMm = std::vector<double>{*opts.singleDistanceMm};

    // Field-only: solve, sample, dump the maps, and stop before any transport.
    // Reachable two ways — the CLI flag, and n_events: 0 in the config, which is
    // how the GUI asks for it.
    const bool fieldOnly = opts.fieldOnly || cfg.simulation.nEvents == 0;

    const fs::path runDir = opts.outDir /
        (opts.runName.empty() ? BuildRunFolderName(cfg) : opts.runName);
    EnsureDirectory(runDir);

    const auto& gc = cfg.geometry;
    auto plateLine = [](const PlateConfig& p) {
      std::ostringstream s;
      s << "hole " << p.holeDiameterUm << " um dia, " << p.plateThicknessUm << " um "
        << p.dielectric << " + 2x" << p.copperThicknessUm << " um Cu";
      if (p.rimUm != 0.) s << ", rim " << p.rimUm << " um";
      if (p.offsetXUm != 0. || p.offsetYUm != 0.)
        s << ", offset (" << p.offsetXUm << ", " << p.offsetYUm << ") um";
      return s.str();
    };
    std::string elecList;
    for (const auto& id : *cfg.readout.electrodes)
      elecList += (elecList.empty() ? "" : ", ") + id;

    std::cout << "Double-THGEM Garfield++ simulation (two THGEMs + wire cathode)\n"
              << "  config  : " << opts.configPath << "\n"
              << "  output  : " << runDir << "\n"
              << "  cell    : pitch " << gc.holePitchUm << " um, "
              << gc.holesPerWire << " hole(s) per wire -> wire pitch "
              << gc.holesPerWire * gc.holePitchUm << " um"
              << (gc.wireBetweenHoles ? " (wire between holes)" : " (wire over a hole)") << "\n"
              << "  wire    : " << gc.wireDiameterUm << " um diameter\n"
              << "  THGEM 1 : " << plateLine(gc.thgem1) << "\n"
              << "  THGEM 2 : " << plateLine(gc.thgem2) << "\n"
              << "  gaps    : drift " << gc.driftGapMm << " mm, transfer "
              << gc.transferGapMm << " mm"
              << (gc.anodeEnabled
                      ? ", induction " + FormatNumber(gc.inductionGapMm) + " mm"
                      : ", no anode (THGEM 2 bottom Cu is the reference)") << "\n"
              << "  fields  : dV1 " << cfg.fields.deltaVThgem1V << " V, dV2 "
              << cfg.fields.deltaVThgem2V << " V, E_drift "
              << cfg.fields.eDriftKvcm << " kV/cm, E_transfer "
              << cfg.fields.eTransferKvcm << " kV/cm, E_ind "
              << cfg.fields.eInductionKvcm << " kV/cm\n"
              << "  readout : " << elecList << "\n"
              << "  gas     : " << cfg.gas.gas1 << ":" << cfg.gas.gas2 << " "
              << static_cast<int>(cfg.gas.frac1) << ":"
              << static_cast<int>(100. - cfg.gas.frac1) << ", "
              << cfg.gas.temperatureK << " K, " << cfg.gas.pressureTorr << " Torr\n"
              << "  source  : " << cfg.source.energyKeV << " keV, "
              << (cfg.source.fixedDistMm.has_value()
                    ? std::to_string(cfg.source.fixedDistMm->size()) + " height point(s)"
                    : "random height")
              << "\n  events  : "
              << (cfg.simulation.nEvents == 0
                    ? std::string("0 (field only)")
                    : std::to_string(cfg.simulation.nEvents) + " per point")
              << "\n";
    if (fieldOnly)
      std::cout << "  mode    : field only ("
                << (opts.fieldOnly ? "--field-only" : "n_events = 0")
                << ") — solve and dump the maps, no transport\n";

    using Clock = std::chrono::steady_clock;
    auto secsSince = [](Clock::time_point t0) {
      return std::chrono::duration<double>(Clock::now() - t0).count();
    };

    // Gas (shared across all height points).  In --field-only mode the gas is
    // still needed: it is the drift medium the ComponentGrid is given, and its
    // tabulated field range is what the field validation is checked against.
    std::cout << "\nSetting up gas...\n";
    auto tGas = Clock::now();
    MediumMagboltz gas(cfg.gas.gas1, cfg.gas.frac1,
                       cfg.gas.gas2, 100. - cfg.gas.frac1);
    SetupGas(gas, cfg.gas, cfg.simulation.enableIonDrift && !fieldOnly);
    std::cout << "  [timing] gas setup: " << FormatNumber(secsSince(tGas), 1) << " s\n";

    // Detector cell + transport field.  neBEM solves the real field; it is sampled
    // once onto a ComponentGrid (fast trilinear interpolation during the
    // avalanche — direct neBEM lookups are ~10^3x too slow) and cached by
    // geometry/fields so repeat runs skip the solve entirely.
    DthgemDetector detector(cfg.geometry, cfg.fields, gas);
    const DthgemGeom& g = detector.Geom();
    std::cout << "\n  Electrode potentials: V_wire=" << FormatNumber(g.vWire, 1)
              << " V, V_1top=" << FormatNumber(g.p1.vTop, 1)
              << " V, V_1bot=" << FormatNumber(g.p1.vBot, 1)
              << " V, V_2top=" << FormatNumber(g.p2.vTop, 1)
              << " V, V_2bot=" << FormatNumber(g.p2.vBot, 1) << " V";
    if (g.anodeOn) std::cout << ", V_anode=" << FormatNumber(g.vAnode, 1) << " V";
    std::cout << "\n  Stack z [cm]: wire " << FormatNumber(g.zWire, 4)
              << " | THGEM1 " << FormatNumber(g.p1.zTopCuTop, 4) << ".."
              << FormatNumber(g.p1.zBotCuBot, 4)
              << " | THGEM2 " << FormatNumber(g.p2.zTopCuTop, 4) << ".."
              << FormatNumber(g.p2.zBotCuBot, 4)
              << " | bottom " << FormatNumber(g.zMin, 4) << "\n";

    const auto& ids = *cfg.readout.electrodes;

    ComponentGrid grid;
    const double hx = g.cellXCm / 2.0, hy = g.cellYCm / 2.0;
    grid.SetMesh(static_cast<std::size_t>(gc.gridNx),
                 static_cast<std::size_t>(gc.gridNy),
                 static_cast<std::size_t>(gc.gridNz),
                 -hx, hx, -hy, hy, g.zMin, g.zMax);
    // One-cell mesh tiled with *translation* periodicity, so charges diffusing
    // past a cell edge re-enter the neighbouring cell instead of being lost
    // (charges are collected only in z).  Translation, not mirror: a staggered
    // second plate or a wire sitting between holes leaves the cell without a
    // mirror plane, and mirroring it would fabricate a geometry that is not
    // the one neBEM solved.
    grid.EnablePeriodicityX();
    grid.EnablePeriodicityY();

    // Sampled neBEM field caches live in field_cache/ (generated; gitignored).
    EnsureDirectory("field_cache");
    const std::string fieldCache =
        (fs::path("field_cache") / DeriveFieldCacheName(gc, cfg.fields)).string();
    // One weighting grid per read-out electrode, keyed by geometry alone (a
    // weighting field does not depend on the applied voltages), so a whole dV
    // scan reuses one solve.
    std::vector<std::string> wCaches;
    std::vector<std::unique_ptr<ComponentGrid>> wgrids;
    for (const auto& id : ids) {
      wCaches.push_back((fs::path("field_cache") /
                         DeriveWeightingCacheName(gc, id)).string());
      auto wg = std::make_unique<ComponentGrid>();
      wg->SetMesh(static_cast<std::size_t>(gc.gridNx),
                  static_cast<std::size_t>(gc.gridNy),
                  static_cast<std::size_t>(gc.gridNz),
                  -hx, hx, -hy, hy, g.zMin, g.zMax);
      wg->EnablePeriodicityX();
      wg->EnablePeriodicityY();
      wgrids.push_back(std::move(wg));
    }

    const std::size_t expectNodes = static_cast<std::size_t>(gc.gridNx) *
                                    static_cast<std::size_t>(gc.gridNy) *
                                    static_cast<std::size_t>(gc.gridNz);
    auto tField = Clock::now();
    bool haveField = false;
    if (fs::exists(fieldCache)) {
      std::cout << "\nLoading cached transport field from: " << fieldCache << "\n";
      const std::size_t nLines = CountFileLines(fieldCache);
      if (nLines == expectNodes &&
          grid.LoadElectricField(fieldCache, "xyz",
                                 /*withPotential=*/true, /*withFlag=*/true)) {
        haveField = true;
      } else {
        std::cout << "  Cached field is incomplete or unreadable (" << nLines << "/"
                  << expectNodes << " nodes) — deleting and regenerating.\n";
        std::error_code ec;
        fs::remove(fieldCache, ec);
      }
    }
    std::vector<bool> haveW(ids.size(), false);
    bool haveAllW = true;
    for (std::size_t e = 0; e < ids.size(); ++e) {
      if (fs::exists(wCaches[e]) &&
          wgrids[e]->LoadWeightingField(wCaches[e], "xyz", /*withPotential=*/true)) {
        haveW[e] = true;
      } else {
        haveAllW = false;
      }
    }
    if (haveField && haveAllW)
      std::cout << "Loaded cached electrode weighting fields (" << elecList << ").\n";

    // A single neBEM solve serves the transport field and every weighting field,
    // so initialise if *any* is missing.  (On a pure cache hit neBEM is never
    // initialised, which is why each weighting field needs its own cache.)
    if (!haveField || !haveAllW) {
      std::cout << (haveField
        ? "\nTransport field was cached but an electrode weighting field is not — "
          "solving neBEM once to build it...\n"
        : "\nSolving the field with neBEM and sampling the transport grid "
          "(one-time; cached)...\n");
      auto tSolve = Clock::now();
      if (!detector.Initialise())
        throw std::runtime_error("neBEM Initialise() failed — try a coarser mesh "
                                 "(larger target_element_size_um / fewer periodic_copies).");
      std::cout << "  neBEM solved (" << detector.Component().GetNumberOfElements()
                << " boundary elements) in " << FormatNumber(secsSince(tSolve), 1) << " s.\n";
      // Validate against the neBEM solution itself, before the grid can blur it.
      ValidateField(detector.Component(), g, cfg.gas, cfg.fields, gc);
      if (!haveField) {
        std::cout << "  Sampling transport grid (" << expectNodes
                  << " nodes; be patient)...\n";
        SampleFieldToFile(detector.Component(), detector, g, gc, fieldCache);
        if (!grid.LoadElectricField(fieldCache, "xyz",
                                    /*withPotential=*/true, /*withFlag=*/true))
          throw std::runtime_error("Failed to load freshly sampled transport field: "
                                   + fieldCache);
      }
      for (std::size_t e = 0; e < ids.size(); ++e) {
        if (haveW[e]) continue;
        std::cout << "  Sampling " << ids[e] << " weighting field onto the grid...\n";
        if (!wgrids[e]->SaveWeightingField(&detector.Component(), ids[e],
                                           wCaches[e], "xyz"))
          throw std::runtime_error("Failed to sample the " + ids[e] +
                                   " weighting field.");
        const std::size_t nFixed = ScrubNonFinite(wCaches[e]);
        if (nFixed > 0)
          std::cout << "    " << nFixed << " value(s) on a conductor singularity "
                       "(wire axis) zeroed.\n";
        if (!wgrids[e]->LoadWeightingField(wCaches[e], "xyz", /*withPotential=*/true))
          throw std::runtime_error("Failed to load the freshly sampled " + ids[e] +
                                   " weighting field: " + wCaches[e]);
      }
    }
    grid.SetMedium(&gas);   // must follow SetMesh(): SetMesh() calls Reset().
    std::cout << "  [timing] transport + weighting fields: "
              << FormatNumber(secsSince(tField), 1) << " s\n";

    // Re-validate on the interpolated grid: this is the field the avalanche will
    // actually see, and a solve that was fine can still be degraded by too coarse
    // a mesh.
    // Exit status: 0 = clean, 2 = the run completed and wrote its output but the
    // field validation flagged something, 1 = a genuine error (thrown).  The grid
    // pass decides it, because that is the field the avalanche actually sees.
    const std::size_t gridWarnings = ValidateField(grid, g, cfg.gas, cfg.fields, gc);

    const auto tTransit = EstimateTransitTimeNs(grid, g, gas);
    std::cout << "    full-stack electron transit time ~ "
              << FormatNumber(tTransit.axisNs, 0) << " ns on the hole axis, "
              << FormatNumber(tTransit.worstNs, 0) << " ns from the slowest corner "
              << "of the cell;\n                                   "
              << "simulation.time_window_ns = "
              << FormatNumber(cfg.simulation.timeWindowNs, 0) << " ns\n";
    if (cfg.simulation.timeWindowNs < tTransit.worstNs) {
      std::cout << "\n  WARNING: the time window is shorter than the worst-case transit "
                   "time.  Primaries released\n"
                   "           high in the drift gap, away from a hole, will end as "
                   "'outside time window'\n"
                   "           before reaching THGEM 1 and will not multiply.  Raise "
                   "simulation.time_window_ns\n"
                   "           to at least "
                << FormatNumber(1.2 * tTransit.worstNs, 0)
                << " ns, or release the source closer to the plate\n"
                   "           (source.source_distances_mm).\n";
    }

    Sensor sensor;
    SetupSensor(sensor, grid, wgrids, ids, g, cfg.simulation, gc.gridNz);

    // ROOT output.
    TFile rootFile((runDir / "dthgem_sim.root").string().c_str(), "RECREATE");
    if (rootFile.IsZombie())
      throw std::runtime_error("Failed to create ROOT file in " + runDir.string());

    TDirectory* summaryDir = rootFile.mkdir("summary");
    TDirectory* fieldDir   = rootFile.mkdir("field");
    auto tDump = Clock::now();
    DumpFieldMap(grid, g, fieldDir);
    for (std::size_t e = 0; e < ids.size(); ++e)
      DumpWeightingMap(fieldDir, ids[e], *wgrids[e], g);
    std::cout << "  [timing] field-map dump: " << FormatNumber(secsSince(tDump), 1) << " s\n";

    if (fieldOnly) {
      rootFile.Write();
      rootFile.Close();
      WriteJsonFile(runDir / "run_config.json", ConfigToJson(cfg, g));
      std::cout << "\nField only: field and weighting maps written to " << runDir << "\n";
      return gridWarnings == 0 ? 0 : 2;
    }

    std::vector<DistanceSummary> allSummaries;

    std::vector<std::optional<double>> dList;
    if (cfg.source.fixedDistMm.has_value() && !cfg.source.fixedDistMm->empty()) {
      for (double d : *cfg.source.fixedDistMm) dList.push_back(d);
    } else {
      dList.push_back(std::nullopt);
    }
    std::vector<std::optional<double>> xList;
    if (cfg.source.fixedXCmList.has_value() && !cfg.source.fixedXCmList->empty()) {
      for (double x : *cfg.source.fixedXCmList) xList.push_back(x);
    } else {
      xList.push_back(std::nullopt);
    }

    for (const auto& dOpt : dList) {
      for (const auto& xOpt : xList) {
        std::string label = dOpt.has_value() ? FormatNumber(*dOpt) + " mm" : "random";
        if (xOpt.has_value()) label += "  x=" + FormatNumber(*xOpt * 10.0) + " mm";
        std::cout << "\n--- Drift-gap height: " << label << " ---\n";

        std::string tag = dOpt.has_value()
            ? "dist_" + FileSafeNumber(*dOpt) + "mm" : "dist_rnd";
        if (xOpt.has_value())
          tag += "_x" + FileSafeNumber(*xOpt * 10.0) + "mm";
        TDirectory* distDir = rootFile.mkdir(tag.c_str());
        if (!distDir) throw std::runtime_error("Failed to create ROOT dir: " + tag);

        DistanceSummary summary = RunDistancePoint(cfg, g, dOpt, sensor, distDir, xOpt);
        allSummaries.push_back(summary);

        for (const auto& e : summary.electrodes)
          std::cout << "  <Q_" << e.id << "> = " << FormatNumber(e.meanChargeFC)
                    << " fC  +/-" << FormatNumber(e.semChargeFC) << " (SEM)\n";
        std::cout << "  <avalanche size> = "
                  << FormatNumber(summary.meanAvalancheSize, 0) << " electrons\n";
      }
    }

    WriteSummaryGraphs(allSummaries, summaryDir, runDir / "summary" / "dthgem_summary.png");
    rootFile.Write();
    rootFile.Close();

    WriteSummaryCsv(runDir / "summary.csv", allSummaries);
    WriteJsonFile(runDir / "run_config.json", ConfigToJson(cfg, g));

    std::cout << "\nDone. Results written to " << runDir << "\n";
    return 0;

  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}
