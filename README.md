# GeoDemand AI

**Know where to open before you invest.** GeoDemand AI helps you decide *where* to open a business in
Bengaluru. Pick a business type and any real location (address search, your current GPS position, or a click
on the map). The app measures competition and demand at that exact spot, predicts a success probability with
a machine-learning model, explains the result in plain language, and recommends the three best-scoring sites
**within 1 km** of your spot.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://geodemand-ai.streamlit.app/)

**Live demo:** [https://geodemand-ai.streamlit.app/](https://geodemand-ai.streamlit.app/)

---

## Contents

1. [Live demo](#live-demo)
2. [The business problem](#the-business-problem)
3. [Key features](#key-features)
4. [How it works, end to end](#how-it-works-end-to-end)
5. [Data pipeline (notebooks)](#data-pipeline-notebooks)
6. [The model](#the-model)
7. [How a location is scored](#how-a-location-is-scored)
8. [How the 3 recommendations are chosen](#how-the-3-recommendations-are-chosen)
9. [The dashboard, section by section](#the-dashboard-section-by-section)
10. [Requirements](#requirements)
11. [Run in a terminal](#run-in-a-terminal) (Windows · macOS · Linux)
12. [Run in VS Code](#run-in-vs-code)
13. [Run in Jupyter Notebook](#run-in-jupyter-notebook)
14. [Using the app](#using-the-app)
15. [Project structure](#project-structure)
16. [Settings you can change](#settings-you-can-change)
17. [Accounts and privacy](#accounts-and-privacy)
18. [Limitations](#limitations)
19. [Troubleshooting](#troubleshooting)
20. [Change log](#change-log)
21. [Data and credits](#data-and-credits)

---

## Live demo

Try the deployed app here, no installation needed: **[https://geodemand-ai.streamlit.app/](https://geodemand-ai.streamlit.app/)**

1. Click **Find My Location** on the landing page and create a free account.
2. Pick a business type, then search an address, use your GPS position or click on the map.
3. Read the success probability, the plain-language summary and the 3 best nearby sites within 1 km.

**Notes about the hosted demo**
- It runs on the free Streamlit Community Cloud. If nobody has used it for a while it goes to sleep, and you
  may see a *"Yes, get this app back up!"* button. Click it and wait about a minute.
- Accounts on the demo are kept in temporary storage and can be reset when the app restarts. If sign-in fails,
  create a new account.
- Covers Bengaluru only (about 12.84-13.13° N, 77.46-77.77° E).

---

## The business problem

Choosing a location is the most expensive decision a new shop makes, and the hardest to undo. Founders usually
decide on gut feel, a few site visits, or a broker's word. GeoDemand AI gives a quick, data-backed first opinion
before any money is spent:

- **Is there demand here?** How much business activity already surrounds the spot.
- **Is it already crowded?** How many shops of the same kind are within walking distance.
- **How does it compare?** Where this spot ranks against every mapped location in Bengaluru.
- **Is there a better spot nearby?** The three strongest sites within 1 km, so the advice stays in the
  neighbourhood the founder already chose.

It is a screening tool: it narrows the options and tells you what to check on the ground.

---

## Key features

| Feature | What you get |
|---|---|
| Any real location | Address search (OpenStreetMap), browser GPS, or click anywhere on the map |
| Success probability | A Random Forest prediction with a **Strong / Moderate / Risky** verdict |
| Score cards | Competition, demand, city-wide standing and upside, each ranked against the whole city |
| Plain-language summary | 4–5 lines under the score cards: score, demand, competition, neighbourhood mix and the next step |
| 3 nearby recommendations | The best-scoring sites **within 1 km**, with distance from your pin, ready to re-analyse in one click |
| Interactive map | Your pin, the 500 m and 1 km circles, competitors, recommendations, density and opportunity heat maps |
| 3D neighbourhood view | Satellite terrain with nearby businesses and competitors |
| Comparison charts | Radar and bar charts of your spot against the recommendations |
| Deeper insights | What drives the model, the business mix within 1 km, nearest competitors |
| Exports | CSV and a printable report (save as PDF from the browser) |
| Accounts | Sign up / sign in, "remember me" for 30 days, last search restored on return |

---

## How it works, end to end

```mermaid
flowchart LR
    subgraph Offline["Offline: notebooks (run once)"]
        A[OpenStreetMap<br/>via OSMnx] --> B[phase1<br/>14,342 businesses]
        B --> C[phase2<br/>clean: 13,672]
        C --> D[phase3<br/>competition + demand scores]
        D --> E[phase4<br/>train Random Forest]
        E --> F[(geodemand_model.pkl<br/>label_encoder.pkl)]
        D --> G[(bengaluru_features.csv)]
    end
    subgraph App["Online: Streamlit app"]
        H[User picks business<br/>+ location] --> I[core/features.py<br/>score the exact point]
        G --> I
        F --> I
        I --> J[Prediction + verdict]
        I --> K[Top 3 within 1 km]
        J --> L[Dashboard + summary<br/>+ exports]
        K --> L
    end
```

**App flow:** Landing page → Sign in / Create account → Onboarding (business → location → about you) →
5-second live analysis → Dashboard. Returning users go straight to the dashboard with their last search.

---

## Data pipeline (notebooks)

All outputs are already included, so **the app runs straight away**. Re-running the notebooks is optional.

| Notebook | What it does | Produces |
|---|---|---|
| `phase1_data_collection.ipynb` | Downloads 15 business categories for Bengaluru from OpenStreetMap with OSMnx (14,342 rows) | `bengaluru_businesses.csv` |
| `phase2_data_cleaning.ipynb` | Drops 668 rows without a name and 2 duplicates (13,672 rows left), then draws 6 EDA charts | `bengaluru_clean.csv`, `chart1…6.png` |
| `phase3_features.ipynb` | Computes competition (same category ≤ 500 m) and demand (any business ≤ 1 km) for every business, plus the training label | `bengaluru_features.csv` |
| `phase4_model.ipynb` | Encodes the business type, trains and evaluates the Random Forest | `geodemand_model.pkl`, `label_encoder.pkl` |
| `phase5_map.ipynb` | Scores every business and builds a city heat map with the top 20 spots | `geodemand_map.html` |

**Categories (15):** restaurant (3,020), clothes (1,393), bank (1,389), school (1,228), cafe (1,047),
hospital (1,046), clinic (978), pharmacy (886), supermarket (641), bakery (572), fuel (424), salon (343),
electronics (322), mobile phone (224), hardware (159).

---

## The model

| Item | Value |
|---|---|
| Algorithm | `RandomForestClassifier` (scikit-learn 1.2.2) |
| Settings | 200 trees, max depth 10, `class_weight="balanced"`, `random_state=42` |
| Inputs | `competition_score`, `demand_score`, `business_type_encoded` |
| Output | Probability of the "success" class (0–100 %) |
| Split | 80 % train (10,937 rows) / 20 % test (2,735 rows), stratified |
| Test results | Accuracy 84.7 % · Precision 78.8 % · Recall 51.2 % · F1 62.1 % |
| Feature importance | Demand 55.5 % · Competition 35.9 % · Business type 8.5 % |

**How the training label is defined (phase 3–4).** A location is labelled *success* when its competition is
**below** the city median (5 shops) **and** its demand is **above** the city median (145 businesses).
To mimic real-world uncertainty, 15 % of the labels were then flipped at random. The model therefore learns
"low competition + high demand = good location". It does **not** learn from real revenue, rent or
closure data. See [Limitations](#limitations).

**Verdict bands:** **Strong** above 60 % · **Moderate** 30–60 % · **Risky** 30 % or below.

---

## How a location is scored

`core/features.py` scores **any** point, not just existing businesses, using the same formulas as phase 3:

1. **Competition score:** count of businesses of the *chosen category* within **500 m** (haversine distance,
   Earth radius 6,371 km).
2. **Demand score:** count of businesses of *any* category within **1 km**.
3. The two counts plus the encoded business type go into the unchanged trained model → **success probability**.
4. **City standing:** the same calculation is run for every mapped site in Bengaluru for your category, and the
   app reports what share of them score lower than your spot.

Points outside the area the dataset covers (about 12.84–13.13° N, 77.46–77.77° E) are not scored, because the
model would be guessing.

---

## How the 3 recommendations are chosen

Recommendations are meant to help a founder who already likes an area, so they stay **inside the analysed
1 km circle**.

1. **Candidates:** every real business site in the dataset within **1 km** of your pin. Sites closer than
   30 m are skipped, because that is your own spot.
2. **Scoring:** each candidate is scored exactly as if you opened your business there (same formulas, same
   model). Clicking *Analyse* on a recommendation reproduces the score on its card.
3. **Ranking:** highest success probability first. Ties are common because the model saturates, so they are
   broken by more demand, then fewer competitors, then shorter distance from your pin.
4. **Spacing:** the three picks are kept at least **150 m** apart so they are genuinely different spots. If the
   area is too small for that, the spacing rule is relaxed so you still get three.
5. Each card shows its **distance from your spot**, its neighbourhood name, what is on the site today, and how
   many points it gains or loses against your spot.

If no other mapped site lies within 1 km, the dashboard says so instead of showing far-away places.

---

## The dashboard, section by section

| # | Section | What it shows |
|---|---|---|
| — | Search bar | Change business type or location, use GPS, re-run the analysis, jump back to recent searches |
| — | Hero | Business, place, success ring with the 30 % / 60 % marks, verdict, one-line summary and a 3D neighbourhood view |
| 01 | **The numbers** | Four cards: Competition (≤ 500 m), Demand (≤ 1 km), City standing, Upside (best nearby gain) |
| 01 | **What these numbers mean for you** | A 4–5 line plain-language reading: the score in context, demand/footfall, competition with the nearest named rival, the top 3 business types around you, and a recommended next step |
| 02 | On the map | Interactive map (light, street, satellite, OSM layers) and a radar / bar comparison chart |
| 03 | Best spots within 1 km | The three recommendation cards with *Show on map* and *Analyse* buttons |
| 04 | Deeper insights | Model feature importances, the business mix within 1 km, nearest competitors, city-wide verdict distribution, raw score table |
| — | Take this report with you | CSV download and a printable HTML report (Print → Save as PDF) that includes the summary |

**How the summary's "Next step" is chosen:**
- If a site within 1 km scores at least 5 points higher, the summary points you to it, with its distance.
- If not, a **strong** spot gets "check rent, visibility and footfall on site".
- A **moderate** spot gets "you need a clear point of difference and a peak-time visit".
- A **risky** spot gets a clear warning.

---

## Requirements

For free public hosting on Streamlit Community Cloud, follow [DEPLOYMENT.md](DEPLOYMENT.md).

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

If port 8501 is busy (for example, another copy of the app is already running), use a different port:

```bash
streamlit run app.py --server.port 8502
```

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
2. **Create account / Sign in:** tick *Remember me* to stay signed in on this device for 30 days.
3. **Onboarding:**
   - **Business:** pick one of the 15 categories, or choose **Other**, describe your idea (e.g. "Gym",
     "Bookstore café") and confirm the closest category the model can score. Your own description is kept in
     the report.
   - **Location:** search an address, press *Use my current location*, or click anywhere on the real map. A live
     preview shows the businesses within 1 km and the competitors within 500 m.
   - **About you:** budget, target customers and timeline. These go into the report only; they don't change
     the score.
4. **Live analysis:** about 5 seconds on a real map while the model runs.
5. **Dashboard:** read the score, the summary and the recommendations (see
   [the dashboard, section by section](#the-dashboard-section-by-section)). Use **Analyse** on a recommendation
   to get its full report, or the search bar to try another spot.
6. **Export:** download the CSV or the printable report.

Returning users go straight to their last report. The 5 most recent analyses in a session appear under
**Recent** in the search bar.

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
│   ├── features.py            competition / demand at any point, city-wide ranking,
│   │                          and the top-3-within-1-km recommendations
│   ├── insights.py            read-only insights: percentiles, verdict text, the 4–5 line summary,
│   │                          neighbourhood mix, nearest competitors
│   ├── geo.py                 address search, reverse geocoding and neighbourhood names (Nominatim)
│   ├── accounts.py            user accounts and sessions in users.json
│   └── session.py             session state, navigation, sign in / out
├── views/                     one file per page
│   ├── landing.py             marketing page
│   ├── login.py               sign in / create account
│   ├── onboarding.py          3-step wizard (business, location, about you)
│   ├── loading.py             5-second live analysis; runs the prediction
│   ├── dashboard.py           the report
│   ├── theme.py               global gold-and-ivory theme
│   └── common.py              asset loading and HTML escaping
├── assets/                    HTML / CSS / JS for the pages (Three.js, Leaflet, deck.gl)
│   └── dashboard/report.html  template for the printable report
├── .streamlit/config.toml     theme used by the app
├── bengaluru_businesses.csv   raw data (phase 1)
├── bengaluru_clean.csv        cleaned data (phase 2)
├── bengaluru_features.csv     data with scores (phase 3), the dataset the app uses
├── geodemand_model.pkl        trained Random Forest (phase 4)
├── label_encoder.pkl          business-type encoder (phase 4)
├── geodemand_map.html         heat map (phase 5)
├── chart1…6.png               EDA charts (phase 2)
└── phase1…5_*.ipynb           data and model notebooks
```

---

## Settings you can change

| Setting | Where | Default |
|---|---|---|
| Competition radius | `COMPETITION_RADIUS_M` in `core/features.py` | 500 m |
| Demand radius | `DEMAND_RADIUS_M` in `core/features.py` | 1,000 m |
| Recommendation radius | `RECOMMEND_RADIUS_M` in `core/features.py` | 1,000 m (same as demand) |
| Minimum gap between recommendations | `MIN_GAP_M` in `core/features.py` | 150 m |
| "Same spot" distance (excluded from recommendations) | `SAME_SPOT_M` in `core/features.py` | 30 m |
| Verdict thresholds | `STRONG_AT`, `MODERATE_AT` in `core/insights.py` | 60 % / 30 % |

> The competition and demand radii are the ones the model was trained on. Changing them makes the inputs
> differ from the training data, so leave them unless you also re-run phases 3 and 4.

---

## Accounts and privacy

- On the hosted demo, accounts are kept in temporary storage and can be reset whenever the app restarts.
- Accounts live only in `users.json` in the project folder. It is created on the first sign-up and is
  **not** uploaded to GitHub (see `.gitignore`).
- Passwords are stored as salted PBKDF2-SHA256 hashes (200,000 rounds), never in plain text.
- "Remember me" tokens are stored only as SHA-256 hashes and expire after 30 days.
- Logging out clears the session, including the *Recent* searches, so the next person on the same browser
  doesn't see them.
- Address search and place names use OpenStreetMap Nominatim. Only successful answers are cached (for a day),
  and requests are spaced about 1 second apart, as Nominatim's usage policy asks.

---

## Limitations

Read the score as a first screen, not a final answer:

- **The label is rule-based, not real outcomes.** The model learned "competition below the median and demand
  above the median" (with 15 % random noise). It does not know about rent, footfall counts, visibility, parking,
  income levels or actual business survival.
- **Demand is a proxy.** It counts businesses nearby, not people.
- **OpenStreetMap coverage is uneven.** Areas that are poorly mapped look quieter and less competitive than they
  really are.
- **Only 15 categories.** "Other" ideas are scored as the closest category.
- **Data snapshot.** The dataset is a one-time download; re-run phase 1 to refresh it.
- **Budget, customers and timeline** are shown in the report but are not model inputs.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ValueError: node array from the pickle has an incompatible dtype` | Wrong scikit-learn. Activate the `geodemand` environment (scikit-learn 1.2.2) |
| `ModuleNotFoundError` (streamlit, folium…) | Run `pip install -r requirements.txt` inside the activated environment |
| `streamlit: command not found` | Use `python -m streamlit run app.py` |
| `Port 8501 is not available` | Another copy is running. Stop it, or run `streamlit run app.py --server.port 8502` |
| Streamlit asks for an e-mail on first run | Just press Enter, or start it with `--server.headless true` |
| Deprecation warnings about `use_container_width` / `components.html` | Harmless on the pinned Streamlit 1.65.0 |
| *Use my current location* does nothing | Allow location access in the browser. It works on `localhost` and HTTPS sites only |
| Address search says the service didn't respond | Check the internet connection and search again (failures are not cached) |
| Maps or 3D view are blank | Check the internet connection (tiles and 3D libraries load from the web) |
| Fewer than 3 recommendations | There are fewer than 3 mapped business sites within 1 km of that spot |
| Jupyter doesn't list *Python (geodemand)* | Re-run the `ipykernel install` command from [Run in Jupyter Notebook](#run-in-jupyter-notebook) |

---

## Change log

**December 2026**
- **Deployed to Streamlit Community Cloud.** The app is live at [https://geodemand-ai.streamlit.app/](https://geodemand-ai.streamlit.app/), and the repository is now public.
- Added a *Live demo* section with usage notes for the hosted version.

**November 2026**
- **Recommendations now stay within 1 km of the analysed spot.** Previously they had to be *at least* 1 km
  away, so they came from across the city (often 8–19 km away). They are now ranked within the 1 km circle, kept
  150 m apart, and each shows its distance from your pin. The map frames the whole 1 km circle.
- **New "What these numbers mean for you" summary** under the score cards, also included in the printable report.
- Recommendation cards show neighbourhood names (e.g. "Lakshmipuram") instead of road names, and a red badge
  when a site scores lower than yours.
- CSV and printable reports include each recommendation's distance from your spot.
- Fixed: a crash in onboarding when the saved location came from a recommendation.
- Fixed: *Recent* searches carried over to the next user after logout.
- Fixed: a failed address search was cached for 24 hours; failures are no longer cached.
- Fixed: the search bar said "Analysing" for a finished report and didn't flag an unanalysed business-type change.
- Fixed: category plurals ("pharmacies", "clothing stores" instead of "Pharmacys", "Clothess").

---

## Data and credits

- Business data © OpenStreetMap contributors (ODbL)
- Map tiles and satellite imagery © Esri, Maxar, Earthstar Geographics
- Address search and place names: OpenStreetMap Nominatim (free, about 1 request per second)
- Built with Python, Pandas, NumPy, scikit-learn, Streamlit, Folium, Plotly, Three.js, Leaflet and deck.gl
