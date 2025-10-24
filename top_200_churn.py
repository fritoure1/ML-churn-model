import pandas as pd
import joblib

def apply_feature_engineering(data):

    df = data.copy()

    service_cols = ['OnlineSecurity', 'TechSupport', 'DeviceProtection', 'OnlineBackup']
    df['ServiceCount'] = df[service_cols].apply(lambda row: (row == 'Yes').sum(), axis=1)
    
    df['NoSupportFlag'] = ((df['OnlineSecurity'] == 'No') & (df['TechSupport'] == 'No')).astype(int)
    
    df['ChargesPerTenure'] = df['MonthlyCharges'] / (df['tenure'] + 1)
    
    df['Contract_Service'] = df['Contract'] + '_' + df['InternetService']

    return df

def run_scoring():

    try:
        model_name = "./Notebooks/churn_model_xgb.joblib"
        model = joblib.load(model_name)
        print(f"modele {model_name} chargé")
    except FileNotFoundError:
        print(f"Erreur : Fichier modèle '{model_name}' non trouvé.")
        return

    try:
        all_data = pd.read_csv("./data/processed/telco_clean.csv")
        print(f"Données brutes chargées : {len(all_data)} clients.")
    except FileNotFoundError:
        print("Erreur : Fichier de données non trouvé.")
        return
    
    active_customers = all_data[all_data['Churn_num'] == 0].copy()
    if active_customers.empty:
        print("Aucun client actif trouvé à scorer.")
        return
    
    print(f"Trouvé {len(active_customers)} clients actifs à scorer.")

    scoring_customer = apply_feature_engineering(active_customers)

    risk_scores = model.predict_proba(scoring_customer)[:, 1]

    report_df = pd.DataFrame({
        'customerID': scoring_customer['customerID'],
        'tenure': scoring_customer['tenure'],
        'MonthlyCharges': scoring_customer['MonthlyCharges'],
        'Contract': scoring_customer['Contract'],
        'RiskScore_Percent': (risk_scores * 100).round(2)
    })

    report_df_sorted = report_df.sort_values(by='RiskScore_Percent', ascending=False)
    output_filename = "top_at_risk_client"
    report_df_sorted.to_csv(output_filename, index=False)
    

if __name__ == "__main__":
    run_scoring()

