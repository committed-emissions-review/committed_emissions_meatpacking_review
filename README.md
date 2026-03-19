# Committed Emissions from Meatpacking Plants in the USA

This repository contains the analysis code used to calculate the committed emissions of meatpacking plants in the United States and to model alternative phase-down scenarios.

## Structure
Scripts are designed to be run sequentially, beginning with the initial measurements of meatpacking plants from satellite imagery. Due to data size, measurements have already been translated to a .csv. However, a sample set of polygons is provided for reference (`polygons.zip`).

Scripts should be run in the following order:

1. 1_measurements_capacity.py
2. 2_investments.py  
3. 3_depreciation.py  
4. 4_eat_lancet_budgets.py  
5. 5_iams_sequestration.py  
6. 6_iams_budgets.py  
7. 7_committed_emissions.py  
8. 8_calculate_overshoot.py  
9. 9_phase_down_scenarios.py  

`sample_change_detection.py` contains process for PELT change detection on satellite imagery on a sample plant. Operating this script requires a Google Earth Engine account and authentication and to upload an input file as an asset
`emissions_factors.py` contains emissions parameters used throughout the analysis.

## Notes
- `cattle_emissions.xlsx` was constructed separately in Excel and is included for reference at https://doi.org/10.5281/zenodo.18468574
- Due to file size, filtered IIASA Scenario Explorer scenarios (`4_AR6_USA.csv`) can be downloaded at https://doi.org/10.5281/zenodo.18468574)
- Generative AI tools were used for code assistance; all logic, assumptions, and outputs were manually reviewed and incrementally validated by the author.

## Environment
Python ≥ 3.9  
Dependencies:
pandas
numpy
matplotlib
tqdm
geopandas
shapely
ruptures
earthengine-api
openpyxl
