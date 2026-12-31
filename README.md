# The 15-minute city as a percolation problem

This is the code for our paper "The 15-minute city as a percolation problem".

We ask how many residents of a city live within a 15-minute walk of seven everyday needs, and whether the places with
this access form one connected area or many separate islands. A street intersection is occupied when all seven needs can
be reached within a given walking time. When the walking time grows, the occupied intersections form islands that merge
into one large area, as in percolation. The code measures this for 5,830 urban centers in 171 countries, compares the
cities, and tests rules for adding new amenities so that the islands join.

## What is in the folders

| Folder | Content |
|---|---|
| `pipeline/` | From the raw data to the measures of every city: download of the maps, walking distances, percolation curves, null models, and the placement of new amenities. |
| `analysis/` | The tables, figures and numbers of the paper. Every script has its topic in its name and a description at the top. |
| `tests/` | Checks of the main algorithms, and a small artificial data set for trying the code. |
| `extras/` | Code from this project that the paper does not use, such as the comparison with older maps, and the first notebook. |

## Installation

You need Python 3.10 or newer.

```bash
git clone https://github.com/<user>/15-minute-city.git
cd 15-minute-city
pip install -r requirements.txt
```

Two programs are needed in addition:

- **osmium** cuts the cities out of the large map files. It is only needed for `pipeline/`:
  `conda create -y -n osmtools -c conda-forge osmium-tool`. The scripts find it in this environment.
- **A C compiler** (`gcc`, `clang` or `cc`) for three analyses that would be slow in Python. The scripts compile the C
  files by themselves. Without a compiler, two of these analyses use a slower Python version and the simulated city is
  left out.

## Try it without any data

This makes 40 artificial cities, runs all analyses on them, and checks the results. It takes about 15 minutes with two
cores.

```bash
python tests/try_all_analyses.py try_folder
```

The checks of the algorithms take about one minute:

```bash
python tests/test_placement.py
python tests/test_fast_routines.py
```

## Data

All data are open. Make a folder for the data and the results, put the files marked with "by hand" into it, and start all
scripts from this folder. It can also be the folder of this repository, because git ignores the data and the results.

| Data | How | File name |
|---|---|---|
| Urban centers: GHS Urban Centre Database R2024A, [doi:10.2905/1a338be6-7eaf-480c-9664-3a8ade88cbcd](https://doi.org/10.2905/1a338be6-7eaf-480c-9664-3a8ade88cbcd) | by hand | `GHS_UCDB_THEME_GHSL_GLOBE_R2024A.gpkg` and `GHS_UCDB_THEME_SOCIOECONOMIC_GLOBE_R2024A.gpkg` |
| Residents: GHS-POP R2023A, 2020, cells of 100 m, Mollweide, [doi:10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE](https://doi.org/10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE) | by hand | `GHS_POP_E2020_GLOBE_R2023A_54009_100_V1_0.tif` |
| Streets and amenities: [OpenStreetMap](https://www.openstreetmap.org), region files of [Geofabrik](https://download.geofabrik.de/) | downloaded by the pipeline | |
| Public health facilities in sub-Saharan Africa: Maina et al. 2019, [doi:10.1038/s41597-019-0142-2](https://doi.org/10.1038/s41597-019-0142-2) | by hand, optional (Fig. 7b) | any name, given with `--health-list` |
| Commuting: Prieto-Curiel and Ospina 2024, [doi:10.1016/j.envint.2024.108541](https://doi.org/10.1016/j.envint.2024.108541) | downloaded by `commuting.py` | |
| Second map of amenities: [Overture Maps](https://docs.overturemaps.org/guides/places), release 2026-12-16.0 | read from the internet by `overture.py` | |

OpenStreetMap changes every day, so a new download gives slightly different numbers. The paper uses the maps of 20 to 24
October 2026.

## How to run it

In the commands below, `code` is the path of this repository.

**1. The pipeline.** Try two cities first. The full run needs several days, some GB of memory for every worker, and more
than 40 GB of free disk space for the map files (it stops when less is free). The settings, such as the number of
workers, are at the top of `run_pipeline.py`.

```bash
python code/pipeline/run_pipeline.py pilot "Dallas" "Paris"
nohup python code/pipeline/run_pipeline.py all > pipeline.out 2>&1 &
python code/pipeline/run_pipeline.py status
```

**2. The analyses and figures.**

```bash
python code/analysis/run_all.py --workers 10 --pop GHS_POP_E2020_GLOBE_R2023A_54009_100_V1_0.tif
```

This runs all scripts in the right order. With 10 workers it takes about 6 hours, of which 4 hours are for two checks of
the placement rules (`prices` and `missing-amenities`). With `--quick`, the long parts are left out. A single script can
also be started alone, for example `python code/analysis/islands.py`. The analyses compare many cities, so most of the
statistics are left out when only a few cities have been measured.

After a stop, the same command goes on where it was, both in the pipeline and in the analyses.

**3. The results.** The tables go to `Results/analysis/`, the figures to `Results/paper_figures/`. Every script also writes
a file `Results/analysis/summary_<script>.md` with the numbers that are quoted in the text of the paper.

## Which script makes which figure and table

The figures are drawn by `paper_figures.py` from the tables of the other scripts.

| In the paper | Script | Long parts (time with 10 workers) |
|---|---|---|
| Figs. 1 and 2 | `pipeline/` (curves and maps of the example cities) | |
| Fig. 3, Fig. 4a, Tables III, V, VI, IX, XV | `development.py` | |
| Fig. 4b | `pipeline/correlations.py`, `null_models.py` | |
| Fig. 5, Tables XII and XIII | `placement.py` | |
| Fig. 6, Table XVII | `distance.py` | `links` (check of the 95% target) |
| Fig. 7a and b | `sample.py` | |
| Fig. 7c, Tables X and XI | `robustness.py` | `street-interiors` (1 min), `larger-buffer` (15 min) |
| Fig. 8a and b | `supply.py` | |
| Fig. 8c | `supply.py`, `simulated_city.py` | `simulate` (1 min) |
| Fig. 9 | `islands.py`, `simulated_city.py` | `null-models` (8 min), `centers` (3 min) |
| Fig. 10 | `transition.py` | `random-order` (3 min) |
| Table IV | `resident_assignment.py` | |
| Table VII | `commuting.py` | |
| Table VIII | `overture.py` | `cities` (5 min) |
| Table XIV | `placement_tests.py` | `prices` (2 h), `missing-amenities` (2 h), `exact` (15 min) |
| Table XVI, sample sizes | `paper_numbers.py` | |
| Proximity time (Section II B, Appendix C) | `proximity_time.py` | `all` (15 min) |
| Checks of the placement algorithm (Methods, Appendix H) | `placement_tests.py`, `tests/test_placement.py` | `bridges` (30 min), `update-check` (10 min) |

Tables I and II hold definitions. The groups of OpenStreetMap tags behind Table II are at the top of
`pipeline/minuteness.py`.

## Words in the code

| Code | Paper |
|---|---|
| `median_min` | median walk to the farthest need (min); the gap is `E = ln(median_min / 15)` |
| `coverage`, `C15` | coverage *C*(15) |
| `largest_cluster`, `P15` | largest area *P*∞(15) |
| `tau_c_min` | critical time *τ*c (min) |
| `t_target_min` | *t*95 (min) |
| `osm_completeness` | completeness of the map |
| `relocate`, `labels` | relocation null, label null |
| `connector`, `coverage`, `random`, `worst`, `cascade` | the five placement rules |
| `uc`, `urban_centres` | urban center (the GHSL database has the British spelling) |

## License and citation

The code has the MIT license (see `LICENSE`). OpenStreetMap data are © OpenStreetMap contributors and have the Open
Database License. If you use the code, please cite the paper (`CITATION.cff`).
