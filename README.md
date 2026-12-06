# UK Road Collisions Dashboard (COM6103 Assessment 1)

Interactive Streamlit dashboard on DfT STATS19 road collision data (Open Government Licence v3.0).

## Run it
1. Install Python 3.10+.
2. In this folder: `pip install -r requirements.txt`
3. Put the DfT CSVs in the `data/` folder (do not rename them: the filenames must contain
   `collision` and `casualty`):
   - dft-road-casualty-statistics-collision-last-5-years.csv
   - dft-road-casualty-statistics-casualty-last-5-years.csv
4. `streamlit run app.py`  (opens at http://localhost:8501)

Data: https://www.gov.uk/government/statistical-data-sets/road-safety-open-data
The CSVs are git-ignored because they are large; the repo holds code only.
