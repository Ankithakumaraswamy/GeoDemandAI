# GeoDemand AI

**Know where to open before you invest.** GeoDemand AI helps you decide *where* to open a business in
Bengaluru. Pick a business type and any real location (search, current GPS location, or a click on the map).
It measures competition and demand at that exact spot, predicts a success probability with a machine-learning
model, and recommends three better places.

---

## Contents

1. [How it works](#how-it-works)
2. [Requirements](#requirements)
3. [Run in a terminal](#run-in-a-terminal) (Windows · macOS · Linux)
4. [Run in VS Code](#run-in-vs-code)
5. [Run in Jupyter Notebook](#run-in-jupyter-notebook) (the app and the phase 1–5 notebooks)
6. [Using the app](#using-the-app)
7. [Project structure](#project-structure)
8. [Troubleshooting](#troubleshooting)
9. [Data and credits](#data-and-credits)

---

## How it works

| Step | What happens |
|---|---|
| Data | 13,672 Bengaluru businesses in 15 categories, collected from OpenStreetMap with OSMnx |
| Competition score | Businesses of the **same category within 500 m** of the spot (lower is better) |
| Demand score | Businesses of **any category within 1 km** of the spot (higher means a busier area) |
| Model | Random Forest (200 trees, max depth 10) on competition, demand and business type |
| Verdict | **Strong** above 60 % · **Moderate** 30–60 % · **Risky** 30 % or below |

The five notebooks are the full pipeline:

| Notebook | Does | Produces |
|---|---|---|
| `phase1_data_collection.ipynb` | Downloads businesses from OpenStreetMap | `bengaluru_businesses.csv` |
| `phase2_data_cleaning.ipynb` | Cleans the data and draws 6 charts | `bengaluru_clean.csv`, `chart1…6.png` |
| `phase3_features.ipynb` | Computes competition and demand scores | `bengaluru_features.csv` |
| `phase4_model.ipynb` | Trains and evaluates the Random Forest | `geodemand_model.pkl`, `label_encoder.pkl` |
| `phase5_map.ipynb` | Builds a heat map of the best spots | `geodemand_map.html` |

All of these output files are already included, so **the app runs straight away**. You don't have to
re-run the notebooks.

---

## Requirements

- **Python 3.11.** The saved model was trained with scikit-learn 1.2.2, which needs Python 3.11 or older.
  Newer scikit-learn versions cannot open `geodemand_model.pkl`, which is why the versions are pinned.
- **Anaconda or Miniconda** (recommended, makes Python 3.11 easy) or plain Python 3.11.
- **Internet connection** for map tiles, satellite imagery, address search and the 3D views.

| File | Installs |
|---|---|
| `requirements.txt` | Everything the web app needs |
| `requirements-notebooks.txt` | The app **plus** OSMnx, Matplotlib, Seaborn, Jupyter and ipykernel for the notebooks |

---

## Run in a terminal

### Option A: Windows, one click

Double-click **`run_app.bat`**. On the first run it creates a conda environment called `geodemand` and installs
everything, which takes a few minutes. After that it starts the app and opens **http://localhost:8501** in your
browser. Close the black window to stop the app.

### Option B: any system with conda (Anaconda Prompt, PowerShell, macOS/Linux terminal)

```bash
# 1. get the code
git clone https://github.com/Ankithakumaraswamy/GeoDemandAI.git
cd GeoDemandAI

# 2. create the environment (once)
conda create -n geodemand python=3.11 -y
conda activate geodemand
pip install -r requirements.txt

# 3. start the app
streamlit run app.py
```

Open **http://localhost:8501**. Press `Ctrl + C` in the terminal to stop it.
Next time, only run `conda activate geodemand` and `streamlit run app.py`.

### Option C: plain Python 3.11 (no conda)

```bash
python3.11 -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

---

## Run in VS Code

1. **Open the folder:** *File → Open Folder…* and choose the `GeoDemandAI` folder.
2. **Install the extensions** *Python* and *Jupyter* (by Microsoft) if VS Code asks.
3. **Create the environment** once, using Option B or C above. You can do this in the VS Code terminal
   (*Terminal → New Terminal*).
4. **Select the interpreter:** press `Ctrl + Shift + P`, choose **Python: Select Interpreter**, then pick
   **`geodemand`** (Python 3.11). The bottom-right corner of VS Code should now show *3.11 ('geodemand')*.
5. **Run the app** in the VS Code terminal:
   ```bash
   conda activate geodemand      # skip if the terminal already shows (geodemand)
   streamlit run app.py
   ```
   Then `Ctrl + click` the `http://localhost:8501` link.
6. **Notebooks inside VS Code:** open any `phase*.ipynb` or `run_app.ipynb`, click **Select Kernel** (top right)
   and choose **geodemand**. To run notebooks, first install the notebook extras:
   `pip install -r requirements-notebooks.txt`.

> If VS Code shows *"Import could not be resolved"*, the wrong interpreter is selected. Repeat step 4.

---

## Run in Jupyter Notebook

### 1. One-time setup

```bash
conda activate geodemand
pip install -r requirements-notebooks.txt
python -m ipykernel install --user --name geodemand --display-name "Python (geodemand)"
```

### 2. Start Jupyter from the project folder

```bash
cd GeoDemandAI
jupyter notebook          # or: jupyter lab
```

In every notebook choose the **Python (geodemand)** kernel (*Kernel → Change kernel*).

### 3. Start the app from Jupyter

Open **`run_app.ipynb`** and run its cells:

| Cell | Does |
|---|---|
| 1 | Checks the kernel has scikit-learn 1.2.2 |
| 2 | Starts the app in the background and opens http://localhost:8501. The notebook stays usable |
| 3 | Stops the app |

### 4. Re-run the data and model pipeline (optional)

Run the notebooks in order: **phase1 → phase2 → phase3 → phase4 → phase5**, with *Kernel → Restart & Run All*
in each.

> **Note.** Phase 1 downloads *today's* OpenStreetMap data, so the counts can differ slightly from the included
> dataset. Phase 4 overwrites `geodemand_model.pkl`; it uses `random_state=42`, so training on the same data gives
> the same model. Phase 3 checks every pair of businesses and can take several minutes.

---

## Using the app

1. **Landing page:** a 3D scroll story explains the idea. Click **Find My Location**.
2. **Create account / Sign in:** accounts are stored locally in `users.json`, with salted PBKDF2-SHA256
   password hashes. Tick *Remember me* to stay signed in for 30 days.
3. **Onboarding:**
   - **Business:** pick one of the 15 categories, or choose **Other** and describe your idea.
   - **Location:** search an address, press *Use my current location*, or click anywhere on the real map.
   - **About you:** budget, target customers and timeline. These go into the report only; they don't change the score.
4. **Live analysis:** about 5 seconds on a real map while the model runs.
5. **Dashboard:**
   - the success score and verdict
   - a 3D satellite view of the neighbourhood
   - competition, demand and city-wide standing
   - an interactive map
   - comparison charts
   - three better locations
   - insights, plus CSV or printable PDF report downloads

Returning users go straight to their last report.

---

## Project structure

```
GeoDemandAI/
├── app.py                     entry point + page router  (streamlit run app.py)
├── run_app.bat                Windows one-click launcher
├── run_app.ipynb              start / stop the app from Jupyter
├── requirements.txt           app dependencies (pinned for the saved model)
├── requirements-notebooks.txt app + notebook dependencies
├── core/
│   ├── backend.py             loads the dataset and the trained model (original project logic)
│   ├── features.py            competition / demand at any point (same formulas as phase 3) + ranking
│   ├── insights.py            read-only insights for the dashboard
│   ├── geo.py                 address search and reverse geocoding (OpenStreetMap Nominatim)
│   ├── accounts.py            user accounts in users.json
│   └── session.py             session state, navigation, sign in / out
├── views/                     one file per page
│   ├── landing.py  login.py  onboarding.py  loading.py  dashboard.py
│   ├── theme.py               global gold-and-ivory theme
│   └── common.py
├── assets/                    HTML / CSS / JS for the pages (Three.js, Leaflet, deck.gl)
├── .streamlit/config.toml     theme used by the app
├── bengaluru_businesses.csv   raw data (phase 1)
├── bengaluru_clean.csv        cleaned data (phase 2)
├── bengaluru_features.csv     data with scores (phase 3)
├── geodemand_model.pkl        trained Random Forest (phase 4)
├── label_encoder.pkl          business-type encoder (phase 4)
├── geodemand_map.html         heat map (phase 5)
├── chart1…6.png               EDA charts (phase 2)
└── phase1…5_*.ipynb           data and model notebooks
```

`users.json` is created automatically on the first sign-up and is **not** uploaded to GitHub (see `.gitignore`).

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ValueError: node array from the pickle has an incompatible dtype` | Wrong scikit-learn. Activate the `geodemand` environment (scikit-learn 1.2.2) |
| `ModuleNotFoundError` (streamlit, folium…) | Run `pip install -r requirements.txt` inside the activated environment |
| `streamlit: command not found` | Use `python -m streamlit run app.py` |
| Port 8501 already in use | Stop the other app, or run `streamlit run app.py --server.port 8502` |
| Streamlit asks for an e-mail on first run | Just press Enter, or start it with `--server.headless true` |
| *Use my current location* does nothing | Allow location access in the browser. It works on `localhost` and HTTPS sites only |
| Maps or 3D view are blank | Check the internet connection (tiles and 3D libraries load from the web) |
| Jupyter doesn't list *Python (geodemand)* | Re-run the `ipykernel install` command from [Run in Jupyter Notebook](#run-in-jupyter-notebook) |

---

## Data and credits

- Business data © OpenStreetMap contributors (ODbL)
- Map tiles and satellite imagery © Esri, Maxar, Earthstar Geographics
- Address search: OpenStreetMap Nominatim (free, about 1 request per second)
- Built with Python, Pandas, NumPy, scikit-learn, Streamlit, Folium, Plotly, Three.js, Leaflet and deck.gl
