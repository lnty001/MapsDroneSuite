# MapsDrone Suite

**Mine survey software for drone photogrammetry, drone LiDAR and terrestrial / underground laser scanners.**

MapsDrone Suite turns drone images and scanner point clouds into the products a mine surveyor needs:
surface plans, DEM / DSM / DTM, orthophotos, contours, stockpile and pit volumes, cut/fill reports,
tunnel profiles and a full accuracy report benchmarked against international standards.

It is built for stockpiles, heap leach pads, waste dumps, tailings dams, water reservoirs and dams,
open pits, mine infrastructure, buildings, underground tunnels and geological exploration trenches.

![Main window](docs/images/main_window_dark.png)

![3D view](docs/images/main_window_3d.png)

![Bench section with measured face and overall angles](docs/images/bench_section.png)

![Canopy height and tree crowns](docs/images/canopy.png)

---

## Features

| Area | What it does |
|---|---|
| **Coordinate systems** | Every EPSG / ESRI system worldwide (PROJ database). Presets for Zimbabwe and southern Africa: **Arc 1950 / UTM 35S (EPSG:20935)** and **Arc 1950 / UTM 36S (EPSG:20936)** on the **Clarke 1880 (Arc)** ellipsoid, WGS 84 UTM 35S/36S, Cape, Hartebeesthoek94. Datum shifts WGS 84 ↔ Arc 1950 use the best PROJ transformation available. |
| **GCP import** | Reads CSV / TXT / XYZ / Excel / gcp_list.txt. **Auto-detects** Name, Easting, Northing, Elevation, X / Y / Z, Lat / Lon and check-point columns from headers *or* from coordinate magnitudes. Handles the southern African **Y = Easting, X = Northing** convention, comma decimals, missing headers. Warns about duplicates, collinear or too few GCPs. |
| **Georeferencing** | Least-squares 2D Helmert, affine, 2nd/3rd-order polynomial, thin-plate spline and **7-parameter 3D Helmert**, with automatic blunder rejection. **Automatic georeferencing** by SIFT feature matching + RANSAC against a reference orthophoto. **Accuracy optimisation** of point clouds and rasters to GCPs, with leave-one-out model selection. Automatic GCP target detection in photos (ArUco and square/cross mats). |
| **Photogrammetry (built-in engine)** | Processes **raw images from any drone** (DJI, Autel, senseFly, Wingtra, Sony/Phase One payloads, any camera with EXIF) into a **dense coloured point cloud (LAZ), DSM, DTM and true orthophoto**, entirely inside MapsDrone. No OpenDroneMap, Docker or other external photogrammetry program. See [Photogrammetry engine](#photogrammetry-engine). Also: EXIF/XMP reader (GNSS, RTK fix status, gimbal, GSD) and a quick mosaic for field checks. |
| **LiDAR & scanners** | LAS/LAZ 1.0-1.4, PLY, E57, XYZ. Statistical noise removal, voxel thinning, **SMRF ground classification** (ASPRS class 2), DSM / DTM, **ICP scan registration**, cloud-to-cloud change, **tunnel profiles with overbreak / underbreak**. |
| **Surfaces** | **TIN** (linear and Clough-Tocher cubic), **IDW**, **ordinary kriging** with automatic variogram fitting (spherical / exponential / gaussian / linear). **Breaklines** honoured by every method. Despike, NaN-aware smoothing, gap filling, slope, hillshade. GeoTIFF (COG-ready) and ESRI ASCII export. |
| **Contours** | From any surface (TIN, IDW, kriging, breaklines). Index / intermediate contours. **Cleaning and smoothing:** spike and pit removal, fragment and tiny-ring removal, spike-vertex removal, Douglas-Peucker, Chaikin or Gaussian smoothing. **Guaranteed no crossing contours**: smoothing is backed off automatically wherever it would make two lines cross, and every set is QC-checked (crossings = 0). DXF (with labels and layers) and GeoJSON export. |
| **Surface analysis** | Slope (degrees / percent, area by class), aspect, profile and plan curvature, position index (TPI), ruggedness (TRI, VRM); **drainage** channels, catchment areas, wetness, **ponding** (depth, volume, spill level), catchment of any point, **flood level**; sections through several surfaces; viewshed. Lines, areas and points are drawn straight on the map. |
| **Canopy** | **Canopy height model** (DSM - DTM), tree count with height, crown diameter and position of every tree, canopy cover and volume, trees per hectare, height classes, clearing / regrowth between surveys, ASPRS vegetation classes 3-4-5 for point clouds. Buildings and plant can be masked out with the orthophoto. |
| **Mine indices** | **Bench face, inter-ramp and overall slope angles**, bench heights and berm widths on any section or all round the pit, checked against design limits; design conformance (under- and over-digging); **stripping ratio** from ground, pit, ore roof and ore floor surfaces; break-even ratio, powder factor, truck loads; **haul road grade**; dam **freeboard**. |
| **Image indices** | RGB: ExG, GLI, VARI, NGRDI, iron oxide ratio, redness, brightness. With near-infrared, red-edge or SWIR bands: NDVI, GNDVI, NDRE, SAVI, NDWI, ferrous iron, clay. Automatic threshold and area. Values are relative inside one survey and are not assays. |
| **Volumes** | **Exact TIN prism** method (triangles split along the base so cut and fill are exact), **grid Simpson** and **grid average** methods computed side by side as a cross-check, **average end area** and **prismoidal** from cross sections. Bases: triangulated toe, best-fit plane, mean toe, lowest point, fixed level, or another surface. Cut/fill between two surveys, **auto-detection of stockpiles**, **elevation-area-capacity curves** for dams, TSFs and reservoirs, tonnage with density and swell factor. |
| **Vectorisation & plans** | Crest and toe lines from slope breaks, stockpile footprints, spot heights, orthophoto classes (water, vegetation, roads). **Surface plan sheets** A4-A0 with coordinate grid, north arrow (top right), legend (bottom left), title block (bottom right), CRS panel and scale bar, following international drafting practice. All layers to **DXF** (AutoCAD / Surpac / Datamine / Vulcan import). |
| **Report** | PDF report: CRS and geodetic parameters (ISO 19111), acquisition, GCP residuals and accuracy to **ASPRS Positional Accuracy Standards Ed. 2 (2023)** and **NSSDA 95%** (FGDC-STD-007.3-1998), surfaces and kriging variogram, contour QC, volumes with method comparison and uncertainty, standards list and sign-off. |
| **GPU** | Detects the installed graphics card at start-up and uses it automatically: **any NVIDIA, AMD or Intel GPU through its normal driver (OpenCL)** for feature matching, dense matching and image work, also in the Windows .exe with nothing extra to install; CuPy / PyTorch (CUDA, ROCm, MPS) when running from source. Falls back to multi-threaded CPU. The status bar shows the active device; File ▸ Options can switch the GPU off. |
| **3D view** | Orbit, pan and zoom dense point clouds (RGB, elevation or classification colours) and DSM/DTM models draped with the orthophoto; vertical exaggeration, top view, snapshots. |
| **Projects** | **File** menu with New, Open, Open recent, Save, Save as, Close, Import, Export, report, project properties, options and Exit (standard shortcuts Ctrl+N/O/S/Shift+S/W/P/Q). A project is one `.mdsproj` file holding every layer, GCPs and volumes; double-click it to open. |
| **Interface** | Office-style ribbon (Home, Photogrammetry, LiDAR & Scans, Surfaces, Contours, Volumes, Analysis, Canopy, Mine Indices, Georeference, Vectorise & Plans, Reports, View), layer tree, properties, results table, log. Two high-contrast themes (**Midnight Mine** dark and **Daylight Survey** light), WCAG AA or better. All heavy jobs run in the background. |

## Photogrammetry engine

MapsDrone has its own photogrammetry engine (`mapsdrone/sfm`). Every processing step is MapsDrone code; general
numerical libraries (NumPy, SciPy, OpenCV image functions, optional CuPy/PyTorch for the GPU) are used inside it the
same way any engineering program uses maths libraries.

| Step | Method |
|---|---|
| Images and cameras | EXIF/XMP GNSS, RTK fix flag, gimbal yaw/pitch; camera database (DJI, Autel, Sony, Phase One...) for sensor size; one camera model per body/lens/size |
| Features | RootSIFT, up to 12,000 per image with CLAHE contrast boost; GPU mutual nearest-neighbour ratio matching (CuPy/PyTorch) or FLANN on CPU; pairs chosen from GNSS neighbours |
| Geometry | Essential-matrix verification (MAGSAC), feature tracks by union-find |
| Structure from motion | **Global SfM** (robust chordal rotation averaging + GNSS positions) for geotagged flights; incremental SfM (PnP + triangulation) for flights without GNSS |
| Bundle adjustment | MapsDrone's own Levenberg-Marquardt adjuster with analytic Jacobians, Schur complement, Huber robust weights, GNSS/RTK camera priors and GCP constraints |
| Lens calibration | Self-calibration of focal length, principal point, radial k1 k2 (k3) and tangential p1 p2, staged to avoid drift |
| GCPs | GCP targets located automatically in every image; control points constrain the adjustment, check points are withheld and reported to ASPRS 2023 |
| GNSS timing lag | Non-RTK drones record the position slightly late, which shifts photos along the flight line (E-W lines show a large E error). MapsDrone measures the lag from the block and corrects it automatically |
| Dense matching | Multi-view plane-sweep NCC, coarse-to-fine, sub-pixel refinement. Times one tile on the GPU (OpenCL) and on the CPU and uses the faster one; only the area covered by photos is matched; progress, time left and Cancel |
| Quality report | `quality_report.pdf` at the end of every job: PASS/CHECK/FAIL checks, overlap map, calibration, GNSS and GCP residuals, previews, stage timing |
| Products | Coloured, classified LAZ point cloud; DSM GeoTIFF; DTM (SMRF ground filter + TIN); **true orthophoto** with z-buffer visibility, exposure balancing and seam feathering (RGBA GeoTIFF); sparse cloud; camera report; processing report (JSON) |

Quality presets: *ultra* (full resolution), *high* (half), *medium* (quarter), *low* (eighth) image scale for dense matching.

**Speed:** a 105-image RTK flight (simulated) processes end to end in about 6.5 minutes on a 4-core CPU without a GPU; dense matching of a 55-million-cell DSM (1.5 cm cells) takes under 4 minutes on that CPU; on a workstation with a graphics card, matching and dense matching run on the GPU. Every run writes `processing_log.txt` next to the products.

**Tested on a simulated RTK survey** (`mapsdrone simulate`, 18 images, known terrain, lens distortion k1 = -0.06):
all images registered, reprojection 0.33 px, self-calibrated k1 = -0.060, GNSS camera residuals 2.6 / 2.7 / 5.3 cm (E/N/Z),
independent check points **RMSE_H 1.2 cm, RMSE_V 0.6 cm**, DSM median bias 3.5 cm at 6 cm GSD
(`tests/test_sfm.py`).

## Volume accuracy

A synthetic cone (r = 20 m, h = 10 m, true volume 4,188.8 m³) is measured within **0.02 %** by all three methods
(`tests/test_core.py::test_cone_volume_all_methods`). A tilted plane cut by a level base gives cut and fill exact to
machine precision (`test_cut_fill_split_exact`).

## Interface (v1.3)

* **Progress card:** one bar from 0 % to 100 % covering the whole job, from reading the photos to the quality report, with stage chips, the current stage's own bar, elapsed time, time left and a Cancel button.
* **Activity log:** time-stamped and colour-coded (info, warnings, errors, finished steps), with Save and Clear.
* **Photos tab:** thumbnails of the imported photos with camera, position, altitude and RTK status; double-click to enlarge.
* **Optimize with GCPs** (Photogrammetry tab): import GCPs after processing and re-adjust camera positions, orientations and lens calibration to them without repeating the matching (the alignment is saved as `alignment.pkl`). Simulated non-RTK flight with a 3 m GNSS timing lag: check points 0.8 cm horizontal, 4.8 cm vertical at 6 cm GSD.
* **Close / Exit on every ribbon tab**, plus collapse-ribbon and exit buttons in the ribbon's top-right corner.

## Map viewer (v1.4.1)

* Large DSMs and orthophotos no longer freeze the window: only the visible part is drawn, at screen resolution (a 63-million-cell DSM pans in about half a second per step instead of 12 s).
* **Mouse:** wheel zooms at the cursor, left- or middle-drag pans, double-click shows the whole site. Keys: + / - zoom, arrows pan, Home = whole site.
* **Map only (F10)** hides the panels and ribbon; **Full screen (F11)**. The window opens maximised.
* **Measure distance** (horizontal and surface distance, height change, bearing) and **Measure area** (m², ha, perimeter) on the View tab.
* Right-click a layer: zoom to layer, opacity, 10 colour ramps, stretch to the visible area (2-98 %), invert, hillshade on/off. Double-click a layer to zoom to it.

## Download (Windows)

Go to **[Releases](https://github.com/lnty001/MapsDroneSuite/releases/latest)** and download either:

- **`MapsDroneSuite-<version>-setup.exe`**: installer with Start-menu and desktop shortcuts, or
- **`MapsDroneSuite-<version>-windows-portable.zip`**: no installation; unzip anywhere and run `MapsDroneSuite.exe`
  (`MapsDroneCLI.exe` is the command-line version).

Releases are built automatically by GitHub Actions (`.github/workflows/release.yml`) whenever the version number in `mapsdrone/__init__.py` changes on `main`.

## Install and run (from source)

**Windows:** install [Python 3.10+](https://www.python.org/downloads/) (tick *Add to PATH*), download this repository and double-click **`MapsDrone.bat`**.
The first start creates a virtual environment and installs everything (and CuPy if an NVIDIA GPU is found).

**Linux / macOS:**

```bash
./run.sh            # GUI
./run.sh demo out/  # end-to-end demo: surfaces, contours, volumes, plan, PDF report
```

**Manual:**

```bash
pip install -r requirements.txt
pip install cupy-cuda12x          # optional, NVIDIA GPU acceleration
python -m mapsdrone               # GUI
```

**Full photogrammetry** runs in MapsDrone itself; nothing else to install. On NVIDIA machines install CuPy (above) or PyTorch with CUDA and feature matching and dense matching run on the GPU.

**Standalone Windows app:** `pip install pyinstaller && pyinstaller mapsdrone.spec`, or run the *CI* workflow manually on GitHub and download the `MapsDroneSuite-windows` artifact.

## Command line

```bash
mapsdrone gpu                                         # detected compute device
mapsdrone crs --search "Arc 1950"                     # search the worldwide CRS registry
mapsdrone gcp control.csv --crs EPSG:20936            # auto-detect GCP columns
mapsdrone surface cloud.laz --method kriging --cell 0.5 -o dtm.tif
mapsdrone surface cloud.laz --product dsm --cell 0.1 -o dsm.tif
mapsdrone contours dtm.tif --interval 1 --smooth 1.5 -o contours.dxf
mapsdrone volume dsm.tif --toe toe.csv --base triangulated --density 1.8
mapsdrone volume this_month.tif --base-dem last_month.tif
mapsdrone lidar scan.laz --denoise --ground --slope 0.5 -o classified.laz
mapsdrone process images/ out/ --quality high --gcp control.csv --crs EPSG:20935
mapsdrone canopy dsm.tif dtm.tif -o chm.tif --trees trees.csv   # canopy height and tree list
mapsdrone terrain dtm.tif slope -o slope.tif          # also aspect, curvature, tpi, tri, roughness, flow, wetness, ponding
mapsdrone index ortho.tif IronOxide -o iron.tif       # or ExG, VARI, NDVI ...
mapsdrone pit dtm.tif --sectors 12                    # bench and wall angles by azimuth
mapsdrone simulate sim/ && mapsdrone process sim/images sim/out --gcp sim/gcps.csv   # self-test on synthetic survey
```

## Typical workflows

**Monthly stockpile survey (drone photogrammetry)**
1. Home ▸ *GCPs* (choose Arc 1950 / UTM 35S or 36S in the CRS box first).
2. Photogrammetry ▸ *Scan images* ▸ *Process images* (GCP targets are found in the photos automatically; check points are reported separately).
3. Georeference ▸ *GCP adjust* to check the accuracy; *Optimise cloud* if needed.
4. Volumes ▸ *Auto-detect piles* or *Stockpile* with a toe polygon; enter density for tonnes.
5. Contours ▸ *Contours*; Vectorise & Plans ▸ *Surface plan*; Reports ▸ *Survey report*.

**Pit / dump reconciliation (LiDAR)**
Import both surveys ▸ LiDAR ▸ *Ground (SMRF)* (slope 0.4-0.7 for pit walls) ▸ *DTM* ▸ Volumes ▸ *Cut / fill 2 surveys*.

**Vegetation clearing or rehabilitation**
Load the DSM, DTM and orthophoto ▸ Canopy ▸ *Canopy model* ▸ *Trees & crowns* ▸ *Canopy statistics*; next survey, *Canopy change*.
Photos do not see the ground under closed canopy; use LiDAR for the DTM there.

**Pit wall check**
Select the DTM ▸ Mine Indices ▸ *Pit sectors* with the design limits ▸ *Bench section* on any wall that is flagged. These are measured angles, not a stability assessment.

**Underground development**
Import scans ▸ *Register (ICP)* ▸ *Tunnel profile* at each station for overbreak / underbreak against the design profile.

**Tailings dam / water reservoir**
Build the basin DTM ▸ Volumes ▸ *Storage curve* for the elevation-area-capacity table.

## Project layout

```
mapsdrone/
  core/crs.py            coordinate systems, Arc 1950 presets, transformations
  core/gcp.py            GCP import with automatic column detection
  core/georef.py         Helmert/affine/polynomial/TPS, blunder rejection, ASPRS/NSSDA statistics, auto georeferencing
  core/photogrammetry.py EXIF/XMP, GSD, quick mosaic, GCP target detection
  sfm/                   built-in photogrammetry engine (features, SfM, bundle adjustment, dense DSM, true ortho)
  core/lidar.py          LAS/LAZ/PLY/E57, denoise, thin, SMRF ground, ICP, tunnel profiles
  core/surface.py        TIN, IDW, kriging, breaklines, DEM/DSM/DTM, despike, smoothing, GeoTIFF
  core/contours.py       contour tracing, cleaning, topology-safe smoothing, DXF/GeoJSON
  core/volume.py         TIN prism, grid Simpson, end-area, stockpiles, cut/fill, storage curves
  core/vectorize.py      crest/toe, stockpile footprints, spot heights, ortho classes
  core/plan.py           plan sheets (PNG/PDF) and DXF
  core/report.py         PDF survey report
  core/gpu.py            GPU detection and array backend
  ui/                    ribbon interface (PySide6)
  cli.py                 command line
tests/                   automated tests (pytest)
```

## Notes on standards

Accuracy is reported as RMSE per the ASPRS Positional Accuracy Standards for Digital Geospatial Data, Edition 2 (2023),
with NSSDA 95 % values for older specifications. ASPRS 2023 asks for independent check points (at least 30 for a full
assessment): mark some GCPs as *Check* in the GCP file (a `Type` column with `Check`) and they are withheld from the
adjustment and reported separately. LiDAR point density is compared to the USGS Lidar Base Specification quality levels.

## Licence

MIT.
