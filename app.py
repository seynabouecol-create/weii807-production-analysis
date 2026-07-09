"""
Application Streamlit — Analyse et Prévision de la Production du Puits 807
Auteur : Yaye Seynabou DIENG
Licence 2 Ingénierie Pétrole et Gaz — EHES Dakar
"""

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path
from scipy.optimize import curve_fit
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ------------------------------------------------------------------
# CONFIGURATION GENERALE
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Well 807 — Analyse & Prévision",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = Path("data/Well_807_clean.csv")
MODEL_PATH = Path("models/modele_production.pkl")

PRIMARY = "#0E4D64"
ACCENT = "#D97B29"

st.markdown(
    f"""
    <style>
    .stApp {{ background-color: #F7F9FA; }}
    h1, h2, h3 {{ color: {PRIMARY}; }}
    .metric-card {{
        background-color: white;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid {ACCENT};
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# CHARGEMENT DES DONNEES
# ------------------------------------------------------------------
@st.cache_data
def load_data():
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
        return df
    return None


@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


df = load_data()

with st.sidebar:
    st.title("🛢️ Well 807")
    st.caption("Sibérie · 2013 – 2021")
    page = st.radio(
        "Navigation",
        [
            "🏠 Accueil",
            "📊 Exploration des données",
            "🤖 Modélisation ML",
            "📉 Déclin & Prévision (Arps)",
            "ℹ️ À propos",
        ],
    )
    st.divider()
    if df is None:
        st.warning("Aucune donnée chargée. Dépose un fichier CSV ci-dessous.")
        uploaded = st.file_uploader("Charger Well_807_clean.csv", type="csv")
        if uploaded is not None:
            df = pd.read_csv(uploaded, parse_dates=["Date"])

if df is None:
    st.title("🛢️ Well 807 — Analyse et Prévision de la Production")
    st.info(
        "Aucune donnée disponible. Place le fichier **Well_807_clean.csv** "
        "dans le dossier `data/` du dépôt, ou charge-le via la barre latérale."
    )
    st.stop()

OIL = "Oil volume (m3/day)"
GAS = "Gas volume (m3/day)"
WATER = "Water volume (m3/day)"
WC = "Water cut (%)"
PRESSURE = "Reservoir pressure (atm)"

# ==================================================================
# PAGE : ACCUEIL
# ==================================================================
if page == "🏠 Accueil":
    st.title("🛢️ Analyse et Prévision de la Production — Puits 807")
    st.markdown(
        "Tableau de bord interactif présentant l'analyse exploratoire, la "
        "modélisation par Machine Learning et la prévision du déclin de "
        "production (modèle d'Arps) pour le puits pétrolier **Well 807** "
        "(Sibérie, 2013–2021)."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Période", "2013 – 2021")
    col2.metric("Observations", f"{len(df):,}")
    col3.metric("Production moy. huile", f"{df[OIL].mean():.1f} m³/j")
    col4.metric("Water cut moy.", f"{df[WC].mean():.1f} %")

    st.markdown("---")
    st.subheader("Évolution de la production d'huile")
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df["Date"], df[OIL], color=PRIMARY, linewidth=1.2)
    ax.set_xlabel("Date")
    ax.set_ylabel("Production d'huile (m³/jour)")
    ax.grid(alpha=0.3)
    st.pyplot(fig)

    st.subheader("Méthodologie du projet")
    st.markdown(
        """
        1. **Nettoyage et exploration** des données de production (huile, gaz, eau, pression, water cut)
        2. **Modélisation prédictive** : comparaison Régression Linéaire / Random Forest / XGBoost
        3. **Analyse du déclin** avec le modèle exponentiel d'Arps
        4. **Prévision** de la production à 1, 3 et 5 ans
        """
    )

# ==================================================================
# PAGE : EXPLORATION DES DONNEES
# ==================================================================
elif page == "📊 Exploration des données":
    st.title("📊 Exploration des données (EDA)")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Séries temporelles", "Distributions", "Corrélations", "Relations clés"]
    )

    with tab1:
        variable = st.selectbox(
            "Choisir une variable à visualiser",
            [OIL, GAS, WATER, WC, PRESSURE],
        )
        fig, ax = plt.subplots(figsize=(14, 5))
        ax.plot(df["Date"], df[variable], color=ACCENT)
        ax.set_title(f"Évolution — {variable}")
        ax.set_xlabel("Date")
        ax.grid(alpha=0.3)
        st.pyplot(fig)

        st.subheader("Moyennes annuelles")
        annual = df.groupby(df["Date"].dt.year)[variable].mean()
        fig2, ax2 = plt.subplots(figsize=(10, 4))
        annual.plot(marker="o", ax=ax2, color=PRIMARY)
        ax2.grid(alpha=0.3)
        st.pyplot(fig2)

    with tab2:
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        col_choice = st.multiselect(
            "Variables à afficher (histogrammes)", num_cols, default=num_cols[:4]
        )
        if col_choice:
            fig, axes = plt.subplots(
                nrows=(len(col_choice) + 1) // 2, ncols=2, figsize=(14, 4 * ((len(col_choice) + 1) // 2))
            )
            axes = np.array(axes).flatten()
            for ax, col in zip(axes, col_choice):
                ax.hist(df[col].dropna(), bins=25, color=PRIMARY, alpha=0.8)
                ax.set_title(col)
            for ax in axes[len(col_choice):]:
                ax.axis("off")
            st.pyplot(fig)

    with tab3:
        corr = df.select_dtypes(include=np.number).corr()
        fig, ax = plt.subplots(figsize=(11, 8))
        sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
        st.pyplot(fig)

        st.subheader(f"Corrélation avec {OIL}")
        corr_oil = corr[OIL].sort_values(ascending=False)
        fig2, ax2 = plt.subplots(figsize=(9, 5))
        colors = ["#0E4D64" if v > 0 else "#C0392B" for v in corr_oil]
        corr_oil.plot(kind="bar", color=colors, ax=ax2)
        ax2.axhline(0, color="black", linewidth=0.8)
        st.pyplot(fig2)

    with tab4:
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(7, 6))
            sc = ax.scatter(df[PRESSURE], df[OIL], c=df[PRESSURE], cmap="RdYlGn")
            ax.set_xlabel(PRESSURE)
            ax.set_ylabel(OIL)
            ax.set_title("Production vs Pression")
            st.pyplot(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(7, 6))
            ax.scatter(df[WC], df[OIL], c=df[WC], cmap="RdYlGn")
            ax.set_xlabel(WC)
            ax.set_ylabel(OIL)
            ax.set_title("Production vs Water Cut")
            st.pyplot(fig)

# ==================================================================
# PAGE : MODELISATION ML
# ==================================================================
elif page == "🤖 Modélisation ML":
    st.title("🤖 Modélisation prédictive")
    st.markdown(
        "Comparaison de trois modèles pour prédire la production d'huile à "
        "partir des variables de production et de la mémoire temporelle "
        "(`Oil_t-1`, `Oil_t-2`, `Oil_t-3`)."
    )

    df_ml = df.copy()
    df_ml["Year"] = df_ml["Date"].dt.year
    df_ml["Month"] = df_ml["Date"].dt.month
    df_ml["Oil_t-1"] = df_ml[OIL].shift(1)
    df_ml["Oil_t-2"] = df_ml[OIL].shift(2)
    df_ml["Oil_t-3"] = df_ml[OIL].shift(3)
    df_ml.dropna(inplace=True)

    features = [
        PRESSURE, WC, WATER, "Dynamic level (m)", "Working hours",
        "Oil_t-1", "Oil_t-2", "Oil_t-3", "Year", "Month",
    ]
    features = [f for f in features if f in df_ml.columns]

    X = df_ml[features]
    y = df_ml[OIL]
    split = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    with st.spinner("Entraînement des modèles..."):
        lr = LinearRegression().fit(X_train, y_train)
        rf = RandomForestRegressor(n_estimators=300, random_state=42).fit(X_train, y_train)
        try:
            from xgboost import XGBRegressor
            xgb = XGBRegressor(n_estimators=300, learning_rate=0.05, random_state=42).fit(X_train, y_train)
            has_xgb = True
        except ImportError:
            has_xgb = False

    preds = {"Régression Linéaire": lr.predict(X_test), "Random Forest": rf.predict(X_test)}
    if has_xgb:
        preds["XGBoost"] = xgb.predict(X_test)

    results = pd.DataFrame({
        "Modèle": list(preds.keys()),
        "R² Test": [r2_score(y_test, p) for p in preds.values()],
        "MAE Test": [mean_absolute_error(y_test, p) for p in preds.values()],
        "RMSE Test": [np.sqrt(mean_squared_error(y_test, p)) for p in preds.values()],
    })

    st.subheader("Résultats comparatifs")
    st.dataframe(results.style.format({"R² Test": "{:.4f}", "MAE Test": "{:.2f}", "RMSE Test": "{:.2f}"}), use_container_width=True)

    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(data=results, x="Modèle", y="R² Test", ax=ax, color=PRIMARY)
    ax.set_ylim(0, 1)
    st.pyplot(fig)

    st.subheader("Réel vs Prédit")
    model_choice = st.selectbox("Modèle à visualiser", list(preds.keys()))
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(y_test.values, label="Réel", color=PRIMARY)
    ax.plot(preds[model_choice], label="Prédit", color=ACCENT, alpha=0.8)
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig)

    st.subheader("Importance des variables (Random Forest)")
    importance = pd.DataFrame({"Variable": features, "Importance": rf.feature_importances_}).sort_values("Importance", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=importance, x="Importance", y="Variable", ax=ax, color=PRIMARY)
    st.pyplot(fig)

    st.info(
        "⚠️ **Note méthodologique** : le découpage train/test est **temporel** "
        "(80 % / 20 % chronologique) et non aléatoire, afin d'éviter toute "
        "fuite d'information (data leakage) entre passé et futur. XGBoost "
        "tend à sur-apprendre (R² Train très élevé vs Test plus faible) sur ce jeu de données."
    )

# ==================================================================
# PAGE : DECLIN & PREVISION (ARPS)
# ==================================================================
elif page == "📉 Déclin & Prévision (Arps)":
    st.title("📉 Analyse du déclin — Modèle d'Arps (exponentiel)")

    df_decline = df.sort_values("Date").copy()
    df_decline["Time_days"] = (df_decline["Date"] - df_decline["Date"].min()).dt.days

    def exponential_decline(t, qi, D):
        return qi * np.exp(-D * t)

    t = df_decline["Time_days"].values
    q = df_decline[OIL].values
    params, _ = curve_fit(exponential_decline, t, q, p0=[q.max(), 0.0001])
    qi, D = params

    col1, col2, col3 = st.columns(3)
    col1.metric("Production initiale (qi)", f"{qi:.1f} m³/j")
    col2.metric("Taux de déclin annuel (D)", f"{D * 365 * 100:.2f} %")
    col3.metric("Horizon simulé", "5 000 jours")

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.scatter(t, q, s=5, color=PRIMARY, alpha=0.5, label="Données réelles")
    ax.plot(t, exponential_decline(t, qi, D), color=ACCENT, linewidth=2, label="Modèle Arps")
    ax.set_xlabel("Temps (jours)")
    ax.set_ylabel("Production huile (m³/jour)")
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig)

    st.subheader("Prévision future")
    horizon = st.slider("Horizon de prévision (jours)", 500, 8000, 5000, step=500)
    future_days = np.arange(0, horizon, 1)
    future_prod = exponential_decline(future_days, qi, D)
    fig2, ax2 = plt.subplots(figsize=(14, 5))
    ax2.plot(future_days, future_prod, color=PRIMARY)
    ax2.set_xlabel("Temps (jours)")
    ax2.set_ylabel("Production prévue (m³/jour)")
    ax2.grid(alpha=0.3)
    st.pyplot(fig2)

    c1, c2, c3 = st.columns(3)
    c1.metric("Production estimée à 1 an", f"{exponential_decline(365, qi, D):.1f} m³/j")
    c2.metric("Production estimée à 3 ans", f"{exponential_decline(365*3, qi, D):.1f} m³/j")
    c3.metric("Production estimée à 5 ans", f"{exponential_decline(365*5, qi, D):.1f} m³/j")

    st.caption(
        "⚠️ Le modèle d'Arps suppose un déclin monotone ; les variations dues "
        "aux interventions (workovers) et arrêts opérationnels ne sont pas "
        "capturées par ce fit global sur 2013–2021."
    )

    st.subheader("Production cumulée")
    df_decline["Cumulative Oil"] = df_decline[OIL].cumsum()
    fig3, ax3 = plt.subplots(figsize=(14, 4))
    ax3.plot(df_decline["Date"], df_decline["Cumulative Oil"], color=PRIMARY)
    ax3.grid(alpha=0.3)
    st.pyplot(fig3)

# ==================================================================
# PAGE : A PROPOS
# ==================================================================
else:
    st.title("ℹ️ À propos du projet")
    st.markdown(
        """
        **Auteure :** Yaye Seynabou DIENG
        **Formation :** Licence 2 Ingénierie Pétrole et Gaz — EHES Dakar
        (en partenariat avec Isfahan University of Technology)

        **Objectif du projet :** analyser les données de production du
        puits **Well 807** (Sibérie, 2013–2021) et comparer trois approches
        de modélisation (Régression Linéaire, Random Forest, XGBoost) à une
        approche physique classique du secteur pétrolier (courbe de déclin
        d'Arps), afin d'estimer la production future du puits.

        **Stack technique :** Python, Pandas, Scikit-learn, XGBoost, SciPy,
        Matplotlib, Seaborn, Streamlit.

        **Liens :**
        - 📓 Notebook complet : voir `Analyse_et_prevision.ipynb`
        - 💻 Code source : [GitHub](#)
        - 🚀 Application déployée : [Streamlit Cloud](#)
        """
    )
