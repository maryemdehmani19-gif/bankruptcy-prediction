import streamlit as st
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import os

# ─────────────────────────────────────────────
# Configuration de la page
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Prédiction de Faillite",
    page_icon="🏦",
    layout="wide"
)

st.markdown("""
    <style>
    .main-title { font-size: 2rem; font-weight: 700; color: #1a1a2e; }
    .risk-high   { background-color: #ffe0e0; border-left: 5px solid #e74c3c;
                   padding: 1rem; border-radius: 8px; }
    .risk-low    { background-color: #e0ffe8; border-left: 5px solid #2ecc71;
                   padding: 1rem; border-radius: 8px; }
    .metric-card { background: #f8f9fa; border-radius: 10px; padding: 1rem;
                   text-align: center; border: 1px solid #dee2e6; }
    </style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Chargement des fichiers pkl
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_artifacts():
    model        = pickle.load(open(os.path.join(BASE_DIR, 'model.pkl'),        'rb'))
    scaler       = pickle.load(open(os.path.join(BASE_DIR, 'scaler.pkl'),       'rb'))
    feature_names = pickle.load(open(os.path.join(BASE_DIR, 'feature_names.pkl'), 'rb'))
    return model, scaler, feature_names

try:
    model, scaler, feature_names = load_artifacts()
    MODEL_LOADED = True
except FileNotFoundError as e:
    MODEL_LOADED = False
    missing_file = str(e)

# ─────────────────────────────────────────────
# Sidebar — Navigation
# ─────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/bank-building.png", width=80)
    st.title("🏦 Bankruptcy Predictor")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["🔮 Prédiction", "📊 À propos du modèle"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.caption("Projet ML — Business Analytics\nEsprit School of Business")

# ─────────────────────────────────────────────
# Vérification que les fichiers existent
# ─────────────────────────────────────────────
if not MODEL_LOADED:
    st.error(f"❌ Fichier introuvable : `{missing_file}`")
    st.info("""
    **Pour résoudre l'erreur :**
    1. Exécutez toutes les cellules de votre notebook jusqu'à la **Partie 5 — Sauvegarde**
    2. Vérifiez que `model.pkl`, `scaler.pkl` et `feature_names.pkl` sont créés
    3. Placez-les dans le **même dossier** que `app.py`
    4. Relancez : `streamlit run app.py`
    """)
    st.stop()

# ─────────────────────────────────────────────
# PAGE 1 — Prédiction
# ─────────────────────────────────────────────
if page == "🔮 Prédiction":

    st.markdown('<p class="main-title">🔮 Prédiction de Faillite d\'Entreprise</p>', unsafe_allow_html=True)
    st.markdown("Saisissez les ratios financiers de l'entreprise pour obtenir une prédiction.")
    st.markdown("---")

    # ── Sélection du mode de saisie ──────────────────────────────────────
    mode = st.radio(
        "Mode de saisie",
        ["✍️ Saisie manuelle (ratios clés)", "📁 Upload CSV (plusieurs entreprises)"],
        horizontal=True
    )

    # ══════════════════════════════════════════
    # Mode : Saisie manuelle
    # ══════════════════════════════════════════
    if "manuelle" in mode:

        st.subheader("Ratios financiers")

        # Exemples prédéfinis
        col_ex1, col_ex2, col_ex3 = st.columns(3)
        with col_ex1:
            if st.button("📋 Exemple — Entreprise SAINE", use_container_width=True):
                st.session_state['example'] = 'sain'
        with col_ex2:
            if st.button("📋 Exemple — Entreprise À RISQUE", use_container_width=True):
                st.session_state['example'] = 'risque'
        with col_ex3:
            if st.button("🗑️ Réinitialiser", use_container_width=True):
                st.session_state['example'] = None

        example = st.session_state.get('example', None)

        def get_val(key, default_sain, default_risque, default=0.0):
            if example == 'sain':   return default_sain
            if example == 'risque': return default_risque
            return default

        st.markdown("#### 💧 Liquidité")
        c1, c2, c3 = st.columns(3)
        with c1:
            roa     = st.number_input("ROA(C) avant intérêts",       value=get_val('roa', 0.065, -0.04), format="%.4f",
                                       help="Return on Assets — mesure la rentabilité globale")
        with c2:
            current = st.number_input("Current Ratio",               value=get_val('cr', 2.3, 0.7), format="%.4f",
                                       help="Actifs courants / Dettes courantes — >1 = solvable à court terme")
        with c3:
            quick   = st.number_input("Quick Ratio",                  value=get_val('qr', 1.7, 0.4), format="%.4f",
                                       help="(Actifs courants - Stocks) / Dettes courantes")

        st.markdown("#### 📈 Rentabilité")
        c4, c5, c6 = st.columns(3)
        with c4:
            roe     = st.number_input("ROE (Net Income / Equity)",    value=get_val('roe', 0.14, -0.18), format="%.4f")
        with c5:
            eps     = st.number_input("Persistent EPS",               value=get_val('eps', 0.25, 0.05), format="%.4f",
                                       help="Bénéfice par action — stabilité des profits")
        with c6:
            net_prof= st.number_input("Net Profit Rate",              value=get_val('np', 0.11, -0.12), format="%.4f")

        st.markdown("#### 🏦 Endettement & Solvabilité")
        c7, c8, c9 = st.columns(3)
        with c7:
            debt    = st.number_input("Debt Ratio %",                 value=get_val('dr', 0.32, 0.82), format="%.4f",
                                       help="Total dettes / Total actifs — plus élevé = plus risqué")
        with c8:
            borrow  = st.number_input("Borrowing Dependency",         value=get_val('bd', 0.3, 0.75), format="%.4f")
        with c9:
            equity  = st.number_input("Equity to Debt",               value=get_val('ed', 2.1, 0.22), format="%.4f")

        st.markdown("#### ⚙️ Opérationnel")
        c10, c11, c12 = st.columns(3)
        with c10:
            asset_t = st.number_input("Asset Turnover Rate",          value=get_val('at', 0.88, 0.31), format="%.4f")
        with c11:
            cf_sale = st.number_input("Cash Flow to Sales",           value=get_val('cs', 0.13, -0.03), format="%.4f")
        with c12:
            wc      = st.number_input("Working Capital / Total Assets",value=get_val('wc', 0.22, -0.15), format="%.4f")

        st.markdown("---")

        # ── Prédiction ────────────────────────────────────────────────────
        if st.button("🔮  Lancer la prédiction", type="primary", use_container_width=True):

            # Construire un vecteur avec les bonnes features dans le bon ordre
            input_vals = {
                'ROA(C) before interest and depreciation before interest': roa,
                'Debt ratio %': debt,
                'Borrowing dependency': borrow,
                'Persistent EPS in the Last Four Seasons': eps,
                'Current Ratio': current,
                'Quick Ratio': quick,
                'ROE(A) before interest and after tax': roe,
                'Net profit before tax/Paid-in capital': net_prof,
                'Equity to Liability': equity,
                'Total Asset Turnover': asset_t,
                'Cash flow rate': cf_sale,
                'Working Capital to Total Assets': wc,
            }

            # Remplir les features manquantes avec 0
            input_row = {feat: input_vals.get(feat, 0.0) for feat in feature_names}
            input_df  = pd.DataFrame([input_row])

            # Scale
            input_sc   = scaler.transform(input_df)

            # Prédiction
            prediction = model.predict(input_sc)[0]
            try:
                proba = model.predict_proba(input_sc)[0]
                prob_bankrupt = round(proba[1] * 100, 1)
                prob_ok       = round(proba[0] * 100, 1)
                has_proba     = True
            except AttributeError:
                has_proba = False

            st.markdown("---")
            st.subheader("📊 Résultat de la prédiction")

            col_res, col_details = st.columns([1, 2])

            with col_res:
                if prediction == 1:
                    st.markdown("""
                    <div class="risk-high">
                        <h2>⚠️ RISQUE DE FAILLITE</h2>
                        <p>Le modèle prédit que cette entreprise présente un <strong>risque élevé de faillite</strong>.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="risk-low">
                        <h2>✅ ENTREPRISE SAINE</h2>
                        <p>Le modèle prédit que cette entreprise est <strong>financièrement saine</strong>.</p>
                    </div>
                    """, unsafe_allow_html=True)

            with col_details:
                if has_proba:
                    st.markdown("**Probabilités :**")
                    col_p1, col_p2 = st.columns(2)
                    col_p1.metric("🔴 Probabilité faillite", f"{prob_bankrupt}%")
                    col_p2.metric("🟢 Probabilité saine",    f"{prob_ok}%")

                    fig, ax = plt.subplots(figsize=(5, 2.5))
                    ax.barh(['Saine', 'Faillite'], [prob_ok, prob_bankrupt],
                            color=['#2ecc71', '#e74c3c'], edgecolor='white')
                    ax.set_xlim(0, 100)
                    ax.set_xlabel('Probabilité (%)')
                    ax.axvline(50, color='gray', linestyle='--', alpha=0.5)
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()

                # Signaux d'alerte
                alerts = []
                if debt > 0.6:   alerts.append(f"🔴 Debt Ratio élevé ({debt:.2f} > 0.6)")
                if roa < 0:      alerts.append(f"🔴 ROA négatif ({roa:.4f})")
                if current < 1:  alerts.append(f"🔴 Current Ratio < 1 ({current:.2f}) — risque de défaut court terme")
                if borrow > 0.6: alerts.append(f"🟡 Forte dépendance à l'emprunt ({borrow:.2f})")
                if wc < 0:       alerts.append(f"🟡 Fonds de roulement négatif")

                if alerts:
                    st.markdown("**Signaux d'alerte :**")
                    for a in alerts:
                        st.markdown(f"- {a}")
                else:
                    st.success("✅ Aucun signal d'alerte majeur détecté.")

    # ══════════════════════════════════════════
    # Mode : Upload CSV
    # ══════════════════════════════════════════
    else:
        st.info("📋 Le CSV doit avoir les mêmes colonnes que le dataset d'entraînement (sans la colonne `Bankrupt`).")
        uploaded = st.file_uploader("Choisir un fichier CSV", type=['csv'])

        if uploaded is not None:
            df_upload = pd.read_csv(uploaded)
            df_upload.columns = df_upload.columns.str.strip()

            st.write(f"**{len(df_upload)} entreprises chargées** — Aperçu :")
            st.dataframe(df_upload.head())

            # Aligner les colonnes
            for col in feature_names:
                if col not in df_upload.columns:
                    df_upload[col] = 0.0
            df_aligned = df_upload[feature_names]

            X_sc = scaler.transform(df_aligned)
            preds = model.predict(X_sc)
            df_upload['Prédiction'] = preds
            df_upload['Statut']     = df_upload['Prédiction'].map({0: '✅ Saine', 1: '⚠️ Faillite'})

            try:
                probas = model.predict_proba(X_sc)
                df_upload['Prob. Faillite (%)'] = (probas[:, 1] * 100).round(1)
            except AttributeError:
                pass

            st.markdown("---")
            st.subheader("Résultats")
            cols_show = ['Statut'] + (['Prob. Faillite (%)'] if 'Prob. Faillite (%)' in df_upload.columns else [])
            st.dataframe(df_upload[cols_show + list(feature_names[:5])].head(50))

            n_bankrupt = int(preds.sum())
            c1, c2, c3 = st.columns(3)
            c1.metric("Total entreprises",  len(preds))
            c2.metric("⚠️ À risque",         n_bankrupt)
            c3.metric("✅ Saines",           len(preds) - n_bankrupt)

            # Export
            csv_out = df_upload[cols_show].to_csv(index=False).encode('utf-8')
            st.download_button("📥 Télécharger les résultats (CSV)", csv_out,
                               "resultats_prediction.csv", "text/csv")

# ─────────────────────────────────────────────
# PAGE 2 — À propos du modèle
# ─────────────────────────────────────────────
elif page == "📊 À propos du modèle":

    st.markdown('<p class="main-title">📊 À propos du modèle</p>', unsafe_allow_html=True)
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🔧 Pipeline ML")
        st.markdown("""
        | Étape | Choix | Justification |
        |-------|-------|---------------|
        | Dataset | 6 819 entreprises, 96 variables | Ratios financiers taïwanais |
        | Déséquilibre | `class_weight='balanced'` | ~96% saines / ~4% faillites — sans SMOTE |
        | Scaling | `RobustScaler` | Résistant aux outliers détectés |
        | Split | `stratify=y`, 80/20 | Proportions respectées |
        | Métrique | **Recall** | Rater une faillite = coût maximal |
        | Sélection | GridSearchCV | Recherche exhaustive des hyperparamètres |
        """)

    with col2:
        st.subheader("🎯 Pourquoi le Recall ?")
        st.markdown("""
        Dans le contexte de la **prédiction de faillite** :

        - **Faux Négatif** (faillite ratée) → perte financière majeure pour les créanciers  
        - **Faux Positif** (fausse alarme) → coût de vérification seulement  

        → On préfère **beaucoup d'alertes** plutôt que de **rater une faillite réelle**.

        C'est pourquoi le Recall est la métrique d'optimisation principale,
        et non l'Accuracy (trompeuse sur données déséquilibrées).
        """)

    st.markdown("---")
    st.subheader("📌 Modèles testés & interprétations")

    models_info = {
        "Logistic Regression": {
            "icon": "📐",
            "desc": "Modèle linéaire de référence (baseline). Interprétable via les coefficients.",
            "avantage": "Coefficients = facteurs de risque directs",
            "limite": "Suppose une séparation linéaire entre classes"
        },
        "KNN": {
            "icon": "🔍",
            "desc": "Classe selon les k voisins les plus proches dans l'espace des ratios.",
            "avantage": "Non-paramétrique, capture les patterns locaux",
            "limite": "Lent, sensible aux outliers"
        },
        "SVM RBF": {
            "icon": "⚡",
            "desc": "Hyperplan de séparation à marge maximale avec kernel non-linéaire.",
            "avantage": "Très efficace sur données financières complexes",
            "limite": "Boîte noire, lent sur grands datasets"
        },
        "MLP": {
            "icon": "🧠",
            "desc": "Réseau de neurones qui apprend des représentations non-linéaires.",
            "avantage": "Capture des interactions complexes entre ratios",
            "limite": "Peu interprétable, sensible aux hyperparamètres"
        },
        "Decision Tree": {
            "icon": "🌳",
            "desc": "Règles de décision lisibles sous forme d'arbre.",
            "avantage": "100% interprétable — règles explicites",
            "limite": "Tendance au surapprentissage sans max_depth"
        },
        "Random Forest": {
            "icon": "🌲",
            "desc": "Ensemble de Decision Trees entraînés sur sous-échantillons aléatoires.",
            "avantage": "Robuste, feature importance, meilleure généralisation",
            "limite": "Moins interprétable qu'un seul arbre"
        },
    }

    cols = st.columns(3)
    for i, (name, info) in enumerate(models_info.items()):
        with cols[i % 3]:
            st.markdown(f"""
            **{info['icon']} {name}**  
            {info['desc']}  
            ✅ *{info['avantage']}*  
            ⚠️ *{info['limite']}*
            """)
            st.markdown("---")

    st.subheader("📁 Fichiers nécessaires")
    st.code("""
mon_projet/
├── app.py                ← cette application Streamlit
├── model.pkl             ← meilleur modèle sauvegardé
├── scaler.pkl            ← RobustScaler ajusté sur train
└── feature_names.pkl     ← liste des colonnes dans le bon ordre

# Lancer l'application :
streamlit run app.py
    """, language="bash")
