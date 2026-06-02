from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

#=======================
#creationd de l'application 
#======================================

app = Flask(__name__)

#============================
#2. chargement du modele sauvegarde 
#===========================================

bundle = joblib.load("model_artifacts/students_risk.joblib")
model = bundle["model"]
scaler_cluster = bundle["scaler_cluster"]
kmeans = bundle["kmeans"]
features_models = bundle["features_models"]
features_cluster = bundle["features_cluster"]
medians = bundle["medians"]
metrics = bundle["metrics"]


#============================
#3. fonctions utilitaires
#===========================================

def to_float(value, default):
    try:
        if value is None or str(value).strip() == "":
            return float(default)
        return float(value)
    except ValueError:
        return float(default)

def decision_pedagogique(risque) :
    if risque >= 0.75:
         return "Suivi urgent + tutorat obligatoire"
    elif risque >= 0.50: 
        return "Alerte pedagogique + entretien"
    elif risque >= 0.30:
        return "Surveillance legere" 
    else: 
        return "Aucune action urgente"

def niveau_risque(risque):
    if risque >= 0.75:
         return "Très eleve"
    elif risque >= 0.50: 
        return "Eleve"
    elif risque >= 0.30:
        return "Moyen" 
    else: 
        return "faible"

def preparer_donnees(form):
    age = to_float(form.get("age"), medians["age"])
    presence = to_float(form.get("presence"), medians["presence"])
    tp = to_float(form.get("tp"), medians["tp"])
    interrogation = to_float(form.get("interrogation"), medians["interrogation"])
    mi_session = to_float(form.get("mi_session"), medians["mi_session"])
    retards = to_float(form.get("retards"), medians["retards"])
    participation = to_float(form.get("participation"), medians["participation"])
    connexion_plateforme = to_float(form.get("connexion_plateforme"), medians["connexion_plateforme"])

    age= np.clip(age, 16, 80)
    presence = np.clip(presence, 0, 100)
    tp = np.clip(tp, 0, 20)
    interrogation = np.clip(interrogation, 0, 20)
    mi_session = np.clip(mi_session, 0, 20)
    retards = max(0, retards)
    participation = np.clip(participation, 0, 100)
    connexion_plateforme = max(0, connexion_plateforme)

    moyenne_continue = (tp + interrogation + mi_session)
    engagement_globale = 0.5 * presence + 0.3 * participation + 0.2 * connexion_plateforme
    absance_risque = 1 if presence < 50 else 0
    note_faible = 1 if moyenne_continue < 8 else 0

    cluster_input = pd.DataFrame(
        [
            {
                'presence': presence,
                'moyenne_continue': moyenne_continue,
                'retards': retards,
                'participation': participation,
                'connexion_plateforme': connexion_plateforme,
            }
        ]
    )[features_cluster]

    cluster_input_scaled = scaler_cluster.transform(cluster_input)
    cluster = int(kmeans.predict(cluster_input_scaled)[0])

    data = {
        "age": age,
        "presence": presence,
        "tp": tp,
        "interrogation": interrogation,
        "mi_session": mi_session,
        "retards": retards,
        "participation": participation,
        "connexion_plateforme": connexion_plateforme,
        "moyenne_continue": moyenne_continue,
        "engagement_globale": engagement_globale,
        "absance_risque": absance_risque,
        "note_faible": note_faible,
        "cluster": cluster,
    }

    X_new = pd.DataFrame([data])[features_models]
    return X_new, data


#============================
#4.  route principale
#===========================================

@app.route("/")
def index():
    return render_template("index.html", metrics = metrics)

#============================
#4.  route DE PREDICTION
#===========================================
@app.route("/predict", methods=["POST"])
def predict():
    X_new, data = preparer_donnees(request.form)
    proba_reussite = float(model.predict_proba(X_new)[0][1])
    risque_echec = 1 - proba_reussite
    prediction = "Reussite probable" if proba_reussite >= 0.5 else "Echec probable"
    decision = decision_pedagogique(risque_echec)
    niveau = niveau_risque(risque_echec)
    return render_template(
        "result.html",
        proba_reussite = round(proba_reussite * 100, 2),
        risque_echec = round(risque_echec * 100, 2),
        prediction = prediction,
        decision = decision,
        niveau = niveau,
        data= data
    )


#============================
#6.  lancement du serveur 
#===========================================
if __name__ == "__main__":
    app.run(debug=True)

