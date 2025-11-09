import os
import pandas as pd
import numpy as np
import joblib

# --------- SAME TRAIN COLUMNS AS APP ----------
train_columns = [
    'MURDER', 'ATTEMPT TO MURDER', 'CULPABLE HOMICIDE NOT AMOUNTING TO MURDER',
    'RAPE', 'CUSTODIAL RAPE', 'OTHER RAPE', 'KIDNAPPING & ABDUCTION',
    'KIDNAPPING AND ABDUCTION OF WOMEN AND GIRLS', 'KIDNAPPING AND ABDUCTION OF OTHERS',
    'DACOITY', 'PREPARATION AND ASSEMBLY FOR DACOITY', 'ROBBERY', 'BURGLARY',
    'THEFT', 'AUTO THEFT', 'OTHER THEFT', 'RIOTS', 'CRIMINAL BREACH OF TRUST',
    'CHEATING', 'COUNTERFIETING', 'ARSON', 'HURT/GREVIOUS HURT', 'DOWRY DEATHS',
    'ASSAULT ON WOMEN WITH INTENT TO OUTRAGE HER MODESTY', 'INSULT TO MODESTY OF WOMEN',
    'CRUELTY BY HUSBAND OR HIS RELATIVES', 'IMPORTATION OF GIRLS FROM FOREIGN COUNTRIES',
    'CAUSING DEATH BY NEGLIGENCE', 'OTHER IPC CRIMES'
]

# --------- SIMPLE MANUAL LINEAR REGRESSION (same as custom_linear.py) ----------
class CustomLinearRegression:
    def __init__(self):
        self.b0 = 0.0
        self.b1 = 0.0
        self.trained = False

    def fit(self, X, y):
        X = np.array(X).flatten()
        y = np.array(y).flatten()
        xm, ym = X.mean(), y.mean()
        num = np.sum((X - xm) * (y - ym))
        den = np.sum((X - xm) ** 2)
        if den == 0:
            raise ValueError("Variance zero for X")
        self.b1 = num / den
        self.b0 = ym - self.b1 * xm
        self.trained = True

    def predict(self, X):
        if not self.trained:
            raise RuntimeError("Model not trained")
        X = np.array(X).flatten()
        return self.b0 + self.b1 * X

# --------- LOAD DATASETS ----------
# Adjust path if needed; this assumes running from project root
csv_path = "dataset/crime_data.csv"
if not os.path.exists(csv_path):
    # fallback: maybe the file is alongside this script
    csv_path = "crime_data.csv"

df = pd.read_csv(csv_path)

# --------- LOAD OR TRAIN SCALER+KMEANS ----------
# Try to load artifacts first; else train quickly from whole dataset
model_dir = "model"
kmeans_path = os.path.join(model_dir, "custom_kmeans.joblib")
scaler_path = os.path.join(model_dir, "scaler.joblib")

if os.path.exists(kmeans_path) and os.path.exists(scaler_path):
    kmeans = joblib.load(kmeans_path)
    scaler = joblib.load(scaler_path)
else:
    # Train from scratch using your custom KMeans
    from sklearn.preprocessing import StandardScaler
    from kmeans_custom import CustomKMeans  # must be importable from project

    X_all = df[train_columns].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all)

    kmeans = CustomKMeans(n_clusters=3, max_iters=200, random_state=42)
    kmeans.fit(X_scaled)

    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(kmeans, kmeans_path)
    joblib.dump(scaler, scaler_path)

# --------- HELPER: zone logic (same thresholds as your app) ----------
def zone_for(cluster, total_crimes):
    if cluster == 0:
        if total_crimes <= 250:
            return "Safe Zone", "#4CAF50"
        elif total_crimes <= 1500:
            return "Moderate Zone", "#FF9800"
        else:
            return "Unsafe Zone", "#F44336"
    else:  # cluster 1 or 2
        if total_crimes <= 1650:
            return "Safe Zone", "#4CAF50"
        elif total_crimes <= 4800:
            return "Moderate Zone", "#FF9800"
        else:
            return "Unsafe Zone", "#F44336"

# --------- VERIFY FUNCTION ----------
def verify(state, district, year):
    dsub = df[
        (df['STATE/UT'].astype(str).str.lower().str.strip() == state.lower().strip()) &
        (df['DISTRICT'].astype(str).str.lower().str.strip() == district.lower().strip())
    ]
    if dsub.empty:
        print(f"[X] No data for state={state}, district={district}")
        return

    max_year = int(dsub['YEAR'].max())

    # Case A: actual year present
    if year <= max_year:
        rec = dsub[dsub['YEAR'] == year]
        if rec.empty:
            # use latest available if that year missing but earlier years exist
            latest_year = int(dsub['YEAR'].max())
            rec = dsub[dsub['YEAR'] == latest_year]
            note = f"(Using latest available actual data of {latest_year})"
        else:
            note = f"(Based on actual data of {year})"

    # Case B: future year → trend-based prediction per feature
    else:
        predicted = {}
        for col in train_columns:
            dat = dsub[['YEAR', col]].dropna()
            if len(dat) < 2:
                # if not enough history, just take last known value
                predicted[col] = int(dat[col].iloc[-1]) if len(dat) else 0
                continue
            lr = CustomLinearRegression()
            lr.fit(dat['YEAR'].values, dat[col].values)
            yhat = lr.predict([year])[0]
            predicted[col] = max(0, int(round(yhat)))
        rec = pd.DataFrame([predicted])
        note = f"(Future trend-based prediction for {year})"

    # Cluster + zone
    X_scaled = scaler.transform(rec[train_columns])
    cl = int(kmeans.predict(X_scaled)[0])
    total = int(rec[train_columns].sum(axis=1).values[0])
    zone, _ = zone_for(cl, total)

    # Pretty print
    print("==============================================")
    print(f"STATE/UT : {state}")
    print(f"DISTRICT : {district}")
    print(f"YEAR     : {year} {note}")
    print(f"Cluster  : {cl}  (0=Safe-ish, 1=Moderate-ish, 2=High-ish pattern)")
    print(f"Total    : {total}")
    print(f"ZONE     : {zone}")
    print("Top 5 features (by magnitude):")
    top = rec[train_columns].T.sort_values(by=rec.index[0], ascending=False).head(5)
    print(top.to_string(header=False))
    print("==============================================\n")

if __name__ == "__main__":
    # ✅ TEST 1: Actual last year available for Mumbai Commr. (replace 2012 if your data has later)
    verify("MAHARASHTRA", "MUMBAI COMMR.", 2012)

    # ✅ TEST 2: Future year (trend-based)
    verify("MAHARASHTRA", "MUMBAI COMMR.", 2026)
