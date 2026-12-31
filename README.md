# Krops — Oil-Palm VARI, Zoning & Fertilizer Pipeline

End-to-end machine learning, agronomic weather rules, and packaging repository for oil-palm drone analysis, spatial zoning, VARI canopy health scoring, and budget-aware fertilizer recommendations.

## Repository Structure

```text
.
├── Notebook/                # Active R&D notebook, v2 engine script, Core ML v0.2 model, and sample drone images
├── integration/             # Production Python package (krops_vari), v2 services, and unit/golden tests
├── weather/                 # Agronomic weather rules (L5/L6/L8/L9), NASA POWER & WeatherKit clients, docs & notebooks
├── apps/
│   └── ios-yolo-demo/       # Swift iOS demo app for on-device Core ML YOLO palm detection
├── docs/
│   ├── references/          # Reference papers (fertilizer baseline methodology)
│   └── assets/              # Project screenshots and visual assets
├── Scripts/                 # macOS Apple Silicon standalone VariEngine bundler
├── archive/                 # Legacy notebooks, UT1 milestone, older v0.1 model, and Sentinel-2 feasibility study
└── .github/workflows/       # CI/CD build & release workflow for VariEngine
```

## Notebook Pipeline Flow (`Notebook/notebook_iteration_2_clean.ipynb`)

The main research notebook runs **top-to-bottom** to turn a WebODM RGB drone orthomosaic and a farmer's profile/fertilizer submission into spatial management zones, VARI canopy health diagnostics, variable-rate fertilizer supplements, and a budget-aware annual NPK purchase plan.

```mermaid
flowchart TD
    IN["Inputs: RGB Image,<br/>YOLO Model & JSON"] --> W["Weather L6<br/>Flight Confidence"]
    IN --> S1["Step 1: ExG<br/>Vegetation Mask"]
    S1 --> S2["Step 2: Tiled YOLO<br/>Palm Detection"]
    S2 --> S34["Steps 3–4: Tree VARI,<br/>Zoning & Confidence"]
    W --> S34
    S34 --> S5["Step 5: Zone VARI<br/>& Fertilizer Boost"]
    S5 --> S610["Steps 6–10: Heatmaps,<br/>Q1–Q4 & Zone Crops"]
    S5 --> S1112["Steps 11–12: CSVs,<br/>JSON & Preview"]
    S1112 --> P2["Part 2 (A–E): Annual<br/>NPK Gap Analysis"]
    P2 --> REC["Final Recap: Budget<br/>Fit & Q1–Q4 Summary"]
```

### Inputs
* **Drone orthomosaic**: `Notebook/sample_images/webodm_flight_3rd.jpeg` (configurable via `IMAGE_PATH`).
* **Object detection model**: `Notebook/krops_model_v0.2_yolo26l.mlpackage` (Core ML YOLO26L).
* **Farm & fertilizer profile**: `Notebook/user_submission_request.json` (farm area, coordinates, planting year/month, soil type, annual budget per hectare, harvest history, and fertilizer history).
* **Optional flight weather**: `FLIGHT_START_WIB` / `FLIGHT_END_WIB` + WeatherKit (`.env`) or NASA POWER fallback.

#### `user_submission_request.json` Format
Represents the form fields submitted from the farm/profile UI screens. The notebook reads it from the working directory (`Notebook/user_submission_request.json`) to supply farm metadata, current nutrient supply, and budget constraints:

```json
{
  "farm": {
    "name": "Kebun Pak Sutrisno",
    "areaHa": 2.0,
    "perimeterM": 800,
    "year": 2016,
    "soil": "Mineral",
    "latitude": null,
    "longitude": null,
    "plantingMonth": null
  },
  "month": 10,
  "fertilizerHistory": {
    "freq": 2,
    "fertilizers": [
      {
        "name": "Dolomite",
        "bagKg": 50,
        "id": "A01C2E47-5D6B-4B95-9D31-6A1C8217D045",
        "dosePerTree": 1.0
      },
      {
        "name": "NPK",
        "composition": { "N": 15, "P": 15, "K": 15, "Mg": 0 },
        "bagKg": 50,
        "id": "D828E19B-7B72-4E11-A35D-B1B7D2F9C304",
        "dosePerTree": 0.5
      }
    ]
  },
  "harvest": {
    "freq": 2,
    "weightKg": 800
  },
  "fertilizerBudgetRp": 5000000
}
```

| Field | Type / Unit | How the Notebook Uses It |
|---|---|---|
| `farm.name` | `string` | Farm display name recorded in output JSON/reports. |
| `farm.areaHa` | `float` (ha) | Total farm area; converts farm-wide product totals to `kg/ha/year` and scales `fertilizerBudgetRp` to total farm annual budget (`areaHa × fertilizerBudgetRp`). Defaults to `1.0` if omitted. |
| `farm.perimeterM` | `number` (m) | Optional farm perimeter metadata stored in the farm profile. |
| `farm.year` / `farm.plantingMonth` | `int` / `int \| null` | Planting year (and optional month) used to derive palm age and select age-adjusted NPK multipliers. |
| `farm.soil` | `string` | Soil type (e.g. `"Mineral"`, `"Gambut"`) stored in the farm profile and output metadata. |
| `farm.latitude` / `farm.longitude` | `float \| null` | Farm coordinates (decimal degrees); required alongside flight times for weather-based L6 flight confidence (WeatherKit / NASA POWER). |
| `month` | `int` (1–12) | Review month for the assessment. |
| `fertilizerHistory.freq` | `int` (rounds/year) | Annual application frequency shared across submitted fertilizers. |
| `fertilizerHistory.fertilizers[]` | `array` | List of products the farmer currently applies. Each item has `name`, `dosePerTree` (kg/palm/round), `bagKg` (kg/bag for bag equivalents), optional `id`, and optional `composition` (`N`, `P`, `K`, `Mg` in label oxide form `N–P₂O₅–K₂O–MgO`). Annual mass is calculated as `dosePerTree × freq × detected_trees`. |
| `harvest.freq` / `harvest.weightKg` | `int` / `number` (kg) | Farmer's harvest frequency and fresh fruit bunch (FFB) weight per harvest, carried into profile metadata. |
| `fertilizerBudgetRp` | `number` (Rp/ha/year) | Annual fertilizer budget **per hectare**; multiplied by `farm.areaHa` to cap whole-farm NPK blend + zone supplement recommendations. |

### Part 1 — Image Segmentation, Zoning, VARI & Variable-Rate Boost
1. **Configuration & Weather Flight Confidence (L6)**
   * Loads `user_submission_request.json` and computes the four-factor flight confidence score (`sun elevation × cloud cover × pre-flight rain × 30-day rainfall P30`) when flight times and coordinates are provided; otherwise falls back to the unassessed default (`0.60`) and flags the run.
2. **Step 1 — ExG Vegetation Mask**
   * Computes Excess Green (ExG) thresholding to isolate green palm canopy pixels from bare soil, ground cover, and shadows.
3. **Step 2 — Tiled Palm Detection & Filtering**
   * Slices large orthomosaics into overlapping `1920×1080` tiles (`10%` overlap), runs Core ML YOLO detection (`640×640` input), merges coordinates with NMS (`IOU_THRESHOLD = 0.45`), and filters out border-clipped or geometrically extreme boxes using median palm dimensions.
4. **Steps 3–4 — Tree VARI, Spatial Zoning & Zone Confidence**
   * Calculates ExG-masked canopy VARI — `(G − R) / (G + R − B)` — for each detected palm.
   * Groups palms into spatial management zones targeting a `3×3` grid (`9` trees/zone), merging isolated single-tree slivers into adjacent zones, and estimates zone ground area (`9 m × 9 m = 0.0081 ha` per palm by default).
   * Scores each zone's confidence from tree count, leaf-pixel ratio, and L6 flight confidence; zones meeting the reference threshold (`≥ 0.70`) establish the field baseline.
5. **Step 5 — Zone VARI & Fertilizer Boost (`Bᵢ`)**
   * Evaluates each zone's mean VARI against the reference `P25–P95` range to compute an adaptive boost factor `Bᵢ` (automatically switching to a uniform blanket boost when `P95 − P25 ≤ 0.03`).
   * Scales configured maximum annual elemental Mg (`6 kg/ha/yr`) and N (`44 kg/ha/yr`) supplement rates by `Bᵢ` and zone confidence.
6. **Steps 6–8 — Per-Tree Heatmaps & VARI Quartiles (Q1–Q4)**
   * Pools valid ExG-masked tree VARI pixels to compute shared `Q1–Q4` quartile cutoffs.
   * Renders dimmed per-tree VARI heatmap tiles + a tiled montage, exports untouched RGB tree crops grouped into `Q1`–`Q4` folders, and paints single-quartile tree colors back onto the full field image.
7. **Steps 9–10 — Zone Overlays & Crops**
   * Produces zone-colored overlays, plain zone masks, white separator boundary maps (with and without `Z1/Z2/...` centroid labels), and per-zone base/ExG crops.
8. **Steps 11–12 — Tables, CSV/JSON Exports & Pipeline Preview**
   * Converts elemental Mg and N targets into commercial product mass and 50 kg bag equivalents (Kieserite/Dolomite for Mg with separate base vs. supplement columns; Urea/ZA for N), writes `oil_palm_zones_vari.json` and CSV summaries, plots the `P25–P95` VARI distribution, and builds a combined pipeline stage preview.

### Part 2 — Annual NPK/NPKMg Comparison & Budget-Constrained Yield Fit
* **A–B. Fertilizer History & Oxide-to-Elemental Conversion**: Reads the farmer's submitted NPK/NPKMg and standalone products (`dosePerTree × frequency × detected trees ÷ areaHa`), parses bag labels (`N–P₂O₅–K₂O–MgO`), and converts oxides to elemental `N`, `P`, `K`, and `Mg` (`kg/ha/year`).
* **C–E. Baseline Gap Analysis & Standalone Top-Ups**: Compares current annual nutrient supply against agronomic baselines; routes shortfalls to standalone top-up options (Urea/ZA, SP-36, KCl/MOP, Kieserite/Dolomite) or compound blends (illustrated with PUSRI `NPK 13-6-27-4+0.65B`), and appends field-wide recommendations to `oil_palm_zones_vari.json`.
* **Final Overview (Yield-Tier Budget Fit)**: Anchors on the farmer's current NPK blend across standard oil-palm yield targets (**5, 10, 15, 20, and 25 ton/ha**), applies age-adjusted multipliers (capped by budget + configurable margin), rounds to whole 50 kg bags, adds zone Mg/Urea supplement costs, and selects the highest yield tier fitting the farm's annual budget.
* **Assessment Recap**: Summarizes detected tree counts per VARI quartile (`Q1–Q4`) alongside whole-farm and per-hectare `N, P, K, Mg` supply versus baseline.

### Generated Outputs (`Notebook/outputs/`, gitignored)
* **Data**: `oil_palm_zones_vari.json`, `user_fertilizer_summary.json`, `oil_palm_zone_vari_summary.csv`, `oil_palm_zone_fertilizer_product_mass.csv`, `flight_confidence_factors.json`.
* **Visuals & Crops**: ExG masks, Core ML detections, zone overlays & white separators, `oil_palm_vari_distribution.png`, `oil_palm_pipeline_stages.jpg`, `oil_palm_field_tree_vari_quartiles.jpg`, `oil_palm_tree_vari_heatmap_montage.png`, plus per-tree (`oil_palm_tree_vari_heatmaps/`, `oil_palm_tree_crops_by_vari_quartile/`) and per-zone (`oil_palm_zone_base_crops/`, `oil_palm_zone_exg_crops/`) crop folders.

---

## Quick Start

### 1. Active Research Notebook (`Notebook/`)
Open `Notebook/notebook_iteration_2_clean.ipynb` and run top-to-bottom. Sample drone orthomosaics are stored in `Notebook/sample_images/` and generated outputs are written to `Notebook/outputs/` (gitignored).

### 2. Backend Package (`integration/`)
See [`integration/README.md`](integration/README.md) for installation, CLI usage, and running tests:
```bash
cd integration && python -m unittest discover -s tests
```

### 3. Weather Rules (`weather/`)
Run weather unit tests:
```bash
cd weather && python -m unittest discover -s tests
```

### 4. iOS Demo App (`apps/ios-yolo-demo/`)
Open `apps/ios-yolo-demo/YOLO26Demo.xcodeproj` in Xcode to build and run the on-device Core ML palm detector.

---

## Glossary

### Imaging & Computer Vision
| Term | Meaning |
|---|---|
| **Orthomosaic** | A single, geometrically corrected aerial map stitched together from many overlapping drone photos. |
| **WebODM** | Open-source photogrammetry software (OpenDroneMap) used to stitch raw drone flights into RGB orthomosaics. |
| **ExG (Excess Green Index)** | A color-based vegetation index (`2G − R − B`) thresholded to separate green palm foliage from bare soil, weeds, and shadows. |
| **VARI (Visible Atmospherically Resistant Index)** | An RGB canopy-greenness index — `(G − R) / (G + R − B)` — used here as a proxy for relative canopy health across palms and zones. |
| **Core ML (`.mlpackage`)** | Apple's on-device machine learning model format used to run the YOLO palm detector on macOS and iOS. |
| **YOLO (YOLO26L)** | "You Only Look Once" object-detection neural network trained to locate individual oil-palm crowns in drone imagery. |
| **NMS & IoU** | **Non-Maximum Suppression** merges duplicate overlapping detection boxes across tiled crops whenever their **Intersection over Union (IoU)** exceeds `0.45`. |
| **Q1–Q4 Quartiles** | Four equal-frequency bands (25th, 50th, 75th percentiles) dividing detected trees or pixels from lowest VARI (`Q1`, most stressed) to highest VARI (`Q4`, greenest). |
| **P25–P95 & Boost Factor (`Bᵢ`)** | The 25th–95th percentile range of reference-zone mean VARI. Zones below the upper end receive a proportional fertilizer boost `Bᵢ`; if `P95 − P25 ≤ 0.03`, the field is treated as uniform and receives a blanket boost. |
| **NDRE / SCL** | *(Archived Sentinel-2 study)* **Normalized Difference Red-Edge** satellite vegetation index and **Scene Classification Layer** used to mask clouds and shadows in 20 m satellite imagery. |

### Weather & Confidence Rules
| Term | Meaning |
|---|---|
| **L5 (Water Stress / Balance)** | Agronomic weather rule checking 30-day rainfall (`P30`) and soil water balance to flag drought/water-stress conditions. |
| **L6 (Flight Confidence)** | Four-factor score (`sun elevation × cloud cover × pre-flight rain × P30`) measuring how trustworthy a drone flight's RGB VARI values are. |
| **L8 (Spreading Window)** | Weather rule determining safe days to apply fertilizer based on monthly rainfall gates and short-term rain forecasts. |
| **L9 (Irradiance Check)** | Solar irradiance sanity check for flight illumination conditions. |
| **P30** | Cumulative rainfall over the preceding 30 days (in mm), used in both L5 water stress and L6 flight confidence. |
| **WeatherKit / NASA POWER** | Weather data providers: Apple WeatherKit supplies hourly/daily forecasts and history (requires `.env` keys); NASA POWER provides free historical climate normals and rainfall fallbacks. |
| **WIB** | *Waktu Indonesia Barat* (`Asia/Jakarta`, UTC+7), the timezone used for flight windows and scheduling. |

### Agronomy & Fertilizers
| Term | Meaning |
|---|---|
| **NPK / NPKMg** | Compound fertilizers labeled by their percentage of Nitrogen (`N`), Phosphorus (`P₂O₅`), Potassium (`K₂O`), and optionally Magnesium (`MgO`) — e.g., `13-6-27-4`. |
| **Oxide vs. Elemental Nutrients** | Fertilizer bags list `P`, `K`, and `Mg` as oxides (`P₂O₅`, `K₂O`, `MgO`), whereas agronomic baselines are in pure elemental mass (`P`, `K`, `Mg`). The notebook converts between them (e.g., `Mg = MgO × 24.305 / 40.304`). |
| **Dolomite / Kieserite** | Standalone **Magnesium (Mg)** fertilizers (cheaper ~22% MgO vs. faster-acting ~25.5% MgO); treated as alternatives in zone recommendations. |
| **Urea / ZA** | Standalone **Nitrogen (N)** fertilizers (46% N vs. 21% N). |
| **SP-36 / KCl (MOP)** | Standalone **Phosphorus** (36% P₂O₅) and **Potassium** (Muriate of Potash, ~60% K₂O) fertilizers recommended when elemental P or K gaps are positive. |
| **FFB (Fresh Fruit Bunch)** | Harvested oil-palm fruit bunches (*Tandan Buah Segar / TBS*), measured in kg or ton/ha/year. |
| **Mineral vs. Gambut** | Oil-palm soil categories in Indonesia: standard mineral soils (`Mineral`) versus peatlands (`Gambut`). |
| **Yield Tier (5–25 ton/ha)** | Standard annual FFB yield targets used in Part 2 to map elemental nutrient baselines and find the highest target that fits the farmer's annual budget. |
