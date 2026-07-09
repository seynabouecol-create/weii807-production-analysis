# 🛢️ Well 807 — Analyse et Prévision de la Production Pétrolière

Analyse exploratoire, modélisation par Machine Learning et prévision du
déclin de production (modèle d'Arps) appliquées aux données du puits
**Well 807** (Sibérie, 2013–2021).

**[🚀 Voir l'application en ligne](#)** · **[📓 Notebook complet](./Analyse_et_prevision.ipynb)**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B)
![License](https://img.shields.io/badge/Licence-MIT-green)

---

## 📖 Description

Ce projet analyse 8 années de données de production d'un puits pétrolier
(huile, gaz, eau, pression de réservoir, water cut, niveau dynamique) afin
de :

1. **Explorer** les tendances et corrélations entre variables de production
2. **Prédire** la production d'huile à l'aide de trois modèles de Machine
   Learning (Régression Linéaire, Random Forest, XGBoost)
3. **Modéliser le déclin** de production avec la courbe exponentielle
   d'Arps, standard de l'industrie pétrolière
4. **Prévoir** la production à 1, 3 et 5 ans

Le projet inclut une application **Streamlit interactive** permettant
d'explorer les résultats sans écrire de code.

## 💡 Motivation

J'ai trouvé ce dataset sur Kaggle et j'ai voulu en faire un vrai projet de
bout en bout — pas juste un notebook d'exploration, mais quelque chose de
présentable : nettoyage des données, comparaison rigoureuse de modèles,
confrontation avec une méthode physique classique du pétrole (Arps), et une
application pour rendre tout ça accessible.

La partie la plus difficile n'a pas été la modélisation, mais le
**déploiement de l'application Streamlit** : faire en sorte que l'app
tourne correctement en dehors du notebook, gérer les chemins de fichiers
(données, modèle), et structurer le code en pages propres et réutilisables.

## 🖼️ Aperçu

<!-- Remplace ce placeholder par une vraie capture d'écran de ton app -->
`[Capture d'écran de l'application à insérer ici]`

## ✨ Fonctionnalités

- 📊 Exploration interactive des séries temporelles, distributions et corrélations
- 🤖 Comparaison de 3 modèles ML avec métriques R², MAE, RMSE
- 📉 Analyse du déclin de production selon le modèle d'Arps
- 🔮 Simulateur de prévision (curseur d'horizon ajustable)
- 📈 Visualisations dynamiques (Matplotlib / Seaborn)

## 🗂️ Structure du dépôt

```
well807-production-analysis/
├── app.py                        # Application Streamlit
├── Analyse_et_prevision.ipynb    # Notebook d'analyse complet
├── requirements.txt              # Dépendances Python
├── data/
│   └── Well_807_clean.csv        # Données nettoyées
├── models/
│   └── modele_production.pkl     # Modèle Random Forest entraîné
├── .streamlit/
│   └── config.toml               # Thème de l'application
└── README.md
```

## 🧪 Méthodologie

| Étape | Détail |
|---|---|
| Nettoyage | Suppression des doublons, gestion des valeurs manquantes, typage des dates |
| Feature engineering | Variables temporelles (`Year`, `Month`) + mémoire (`Oil_t-1`, `Oil_t-2`, `Oil_t-3`) |
| Découpage train/test | **Temporel** (80/20 chronologique) — pas aléatoire, pour éviter la fuite de données |
| Modèles testés | Régression Linéaire, Random Forest, XGBoost |
| Modèle physique | Déclin exponentiel d'Arps : `q(t) = qi · e^(−D·t)` |

**Résultat clé :** XGBoost sur-apprend sur ce jeu de données (excellent score
en train, moins bon en test) — un rappel de l'importance de valider sur des
données strictement postérieures à l'entraînement.

## ⚙️ Installation locale

```bash
git clone https://github.com/TON-NOM-UTILISATEUR/well807-production-analysis.git
cd well807-production-analysis
python -m venv venv
source venv/bin/activate      # Windows : venv\Scripts\activate
pip install -r requirements.txt
```

## ▶️ Lancer l'application

```bash
streamlit run app.py
```

L'application s'ouvre sur `http://localhost:8501`.

## 🚀 Déploiement (Streamlit Community Cloud)

1. Pousser le dépôt sur GitHub (public)
2. Se rendre sur [share.streamlit.io](https://share.streamlit.io)
3. Sélectionner le dépôt, la branche `main` et le fichier `app.py`
4. Déployer — l'URL publique est générée automatiquement

> 💬 Le déploiement a été l'étape la plus délicate du projet : bien
> vérifier les chemins relatifs vers `data/` et `models/`, et s'assurer que
> `requirements.txt` couvre exactement les mêmes versions que l'environnement
> local pour éviter les surprises en ligne.

## 🛠️ Stack technique

Python · Pandas · NumPy · Scikit-learn · XGBoost · SciPy · Matplotlib ·
Seaborn · Streamlit

## 👩‍🎓 Auteure

**Yaye Seynabou DIENG**
Licence 2 — Ingénierie Pétrole et Gaz, EHES Dakar
(en partenariat avec Isfahan University of Technology)

- 💼 [LinkedIn](#)
- 📧 [Email](#)

## 📄 Licence

Ce projet est distribué sous licence MIT — voir le fichier `LICENSE` pour plus de détails.
