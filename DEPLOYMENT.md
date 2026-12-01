# Free deployment

## Recommended host

Use [Streamlit Community Cloud](https://share.streamlit.io/). It is designed for Streamlit apps, deploys from GitHub, and provides a free `streamlit.app` address. This project already has a root `requirements.txt` and `app.py` entrypoint.

## Deploy

1. Sign in to Streamlit Community Cloud with the GitHub account that can access `Ankithakumaraswamy/GeoDemandAI`.
2. Choose **Create app** and select repository `Ankithakumaraswamy/GeoDemandAI`, branch `main`, and file `app.py`.
3. In **Advanced settings**, select **Python 3.11**. The saved model requires the pinned scikit-learn and NumPy versions in `requirements.txt`; the default Python version may not load it.
4. Choose an available app subdomain and deploy. The first build can take several minutes while dependencies install.

The app URL will be `https://<chosen-subdomain>.streamlit.app`. No paid domain or API key is needed for the current app.

## Before sharing broadly

The sign-up flow stores account details and login sessions in `users.json` on the app machine. That file is excluded from Git, but Community Cloud's local filesystem is not a durable database: accounts and sessions can be lost when the app is rebuilt or restarted, and concurrent sign-ups are not designed for a production database. Treat this deployment as a public demo; do not invite people to enter real contact details or reuse passwords. A production launch needs a persistent database and a privacy review.

The map uses third-party map tiles and OpenStreetMap address search, so those features need an internet connection and remain subject to their service limits.
