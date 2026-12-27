# Telecom AI Advisor

Assistant RAG en français pour chercher et comparer les offres télécoms d'Inwi, Maroc Telecom et Orange Maroc à partir des catalogues PDF fournis.

## Fonctions

- Import des catalogues PDF par opérateur
- Extraction de texte et découpage en segments avec source, opérateur et page
- Embeddings multilingues Hugging Face et stockage local ChromaDB
- Recherche en langage naturel et réponse générée par Gemini via Google Gen AI
- Affichage des extraits utilisés pour justifier les recommandations
- Champ de budget mensuel pour orienter la recherche

## Prérequis

- Python 3.10 ou plus récent
- Une clé API Gemini créée dans Google AI Studio
- Les catalogues PDF des trois opérateurs

## Installation

```bash
python -m venv .venv
```

Activation sous Windows PowerShell :

```powershell
.venv\Scripts\Activate.ps1
```

Installer les dépendances :

```bash
pip install -r requirements.txt
```

Copie `.env.example` vers `.env`, puis remplace `colle_ta_cle_ici` par ta clé API Gemini. Tu peux créer ou récupérer cette clé dans [Google AI Studio](https://aistudio.google.com/app/apikey). Ne partage pas cette clé et ne l'ajoute jamais à GitHub.

Dans un autre terminal, depuis ce dossier :

```bash
streamlit run app.py
```

Ouvre ensuite l'adresse locale affichée par Streamlit. Charge les PDF dans la barre latérale en choisissant le bon opérateur, puis clique sur **Indexer les catalogues**. Tu peux aussi copier les PDF directement dans `data/catalogs/` avec les préfixes `inwi_`, `maroc-telecom_` ou `orange-maroc_`; l'application les détecte au démarrage.

## Configuration

Les variables peuvent être définies dans l'environnement ou dans le fichier `.env` (ce fichier est ignoré par Git). Voir `.env.example` pour le nom du modèle. L'application utilise l'Interactions API du Google Gen AI SDK pour envoyer la question et les extraits pertinents à Gemini. Les embeddings Hugging Face et ChromaDB restent exécutés localement.

## Questions de démonstration

1. Quelles sont les offres mobiles proposées par les trois opérateurs ?
2. Quelles sont les offres data pour entreprises proposées par les trois opérateurs ?
3. Quelle offre recommandez-vous pour une entreprise ayant besoin d'une connexion Internet professionnelle ?

## Limites et données

Les PDF des catalogues ne sont pas inclus. Les réponses ne peuvent couvrir que les catalogues effectivement chargés et indexés. Les PDF scannés sans couche texte nécessitent une étape OCR, non incluse dans cette première version. Le budget guide la recherche, mais l'application n'effectue pas encore de calcul structuré des tarifs : elle ne doit donc pas être utilisée comme source contractuelle.

Les PDF commerciaux ne sont pas inclus dans le dépôt GitHub. Le fichier `.gitignore` exclut les PDF et la base vectorielle locale.
