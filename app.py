from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
from datetime import datetime

from custom_linear import CustomLinearRegression
from custom_scaler import CustomStandardScaler
from kmeans_custom import CustomKMeans

app = Flask(__name__)

df = pd.read_csv("dataset/crime_data.csv")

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

# ✅ Load or Train custom scaler + kmeans
try:
    scaler = joblib.load("model/custom_scaler.joblib")
    kmeans = joblib.load("model/custom_kmeans.joblib")
except:
    X = df[train_columns].values
    scaler = CustomStandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = CustomKMeans(n_clusters=3, max_iters=200, random_state=42)
    kmeans.fit(X_scaled)

    joblib.dump(scaler, "model/custom_scaler.joblib")
    joblib.dump(kmeans, "model/custom_kmeans.joblib")

@app.route('/')
def home():
    states = sorted(df['STATE/UT'].unique())
    return render_template('index.html', states=states, districts=[],
                           current_year=datetime.now().year, result=None, table_data=None, chart_data=None)

@app.route('/predict', methods=['POST'])
def predict():
    state = request.form['state']
    district = request.form['district']
    year = int(request.form['year'])

    dsub = df[(df['STATE/UT'] == state) & (df['DISTRICT'] == district)]

    if dsub.empty:
        return render_template('index.html', result="No Data Found",
                               color="gray", states=sorted(df['STATE/UT'].unique()),
                               districts=[], current_year=datetime.now().year)

    max_year = dsub['YEAR'].max()

    if year <= max_year:
        record = dsub[dsub['YEAR'] == year]
        note = f"(Based on actual data of {year})"
    else:
        note = f"(Future Trend-Based Prediction for {year})"
        predicted = {}
        for col in train_columns:
            data = dsub[['YEAR', col]].dropna()
            if len(data) < 2:
                predicted[col] = int(data[col].iloc[-1]) if len(data) else 0
            else:
                model = CustomLinearRegression()
                model.fit(data['YEAR'], data[col])
                y_pred = model.predict([year])[0]
                predicted[col] = max(0, int(y_pred))
        record = pd.DataFrame([predicted])

    X_scaled = scaler.transform(record[train_columns].values)
    cluster = kmeans.predict(X_scaled)[0]
    total = int(record[train_columns].sum(axis=1).values[0])

    if cluster == 0:
        if total <= 250: result_text, color = ("Safe Zone", "#4CAF50")
        elif total <= 1500: result_text, color = ("Moderate Zone", "#FF9800")
        else: result_text, color = ("Unsafe Zone", "#F44336")
    else:
        if total <= 1650: result_text, color = ("Safe Zone", "#4CAF50")
        elif total <= 4800: result_text, color = ("Moderate Zone", "#FF9800")
        else: result_text, color = ("Unsafe Zone", "#F44336")

    result_text += " " + note

    return render_template('index.html',
                           state=state, district=district, year=year, result=result_text,
                           color=color, states=sorted(df['STATE/UT'].unique()),
                           districts=sorted(df[df['STATE/UT'] == state]['DISTRICT'].unique()),
                           current_year=datetime.now().year,
                           table_data=record.iloc[0].to_dict(),
                           chart_data={col: int(record[col].values[0]) for col in train_columns})

@app.route('/get_districts', methods=['POST'])
def get_districts():
    state = request.form['state']
    districts = sorted(df[df['STATE/UT'] == state]['DISTRICT'].unique())
    return jsonify({'districts': districts})

if __name__ == '__main__':
    app.run(debug=True)

