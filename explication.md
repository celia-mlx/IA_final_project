## Objectif

L'objectif c'est de concevoir un système **RAG** sur un corpus de 60 critiques et fiches techniques de films.
Le cycle complet suit les étapes suivantes :
**Découper → Vectoriser → Indexer → Retrouver les top-k → Générer une réponse citée**

### Fonctionnement 
1. Les documents sont découpés en *chunks*, puis chaque *chunk* est transformé en vecteur via Google AI (`gemini-embedding-001`) et stocké sur disque dans **ChromaDB**.
2.Lorsqu'une question est posée, elle est vectorisée avec le même modèle. ChromaDB renvoie les **4 chunks les plus proches** selon la similarité cosinus.
3. Gemini rédige la réponse en espagnol en s'appuyant uniquement sur ces extraits et en ajoutant des citations `[n]`. En l'absence de preuve suffisante, le système indique qu'il ne dispose pas des données.

---

## Architecture technique
L'application est séparée en deux composants :
* **Backend (`FastAPI`) :** Gère toute la logique métier (ingestion, découpage, vectorisation, recherche dans ChromaDB et génération via Gemini).
* **Frontend (`Streamlit`) :** Interface utilisateur qui communique avec l'API FastAPI via des requêtes HTTP.

---

## Mécanisme d'abstention

Pour éviter les hallucinations, le système applique deux niveaux de filtrage :
1. Seuil de similarité minimum (`0.60`) :ie si le meilleur *chunk* récupéré obtient un score inférieur à `0.60`, l'appel à Gemini n'est pas déclenché et le système renvoie directement le message d'abstention.
2. Vérification par le modèle (Gemini) si les *chunks* dépassent le seuil mais ne contiennent pas réellement la réponse à la question posée, le prompt impose à Gemini de renoyer le message d'abstention *(cas observé sur « Titanic » avec un score de `0.608`)*.

---

## Guide instal et  test

### 1. Préparation de l'environnement

Récupérer le dossier du projet, puis créer et activer l'environnement virtuel :

```powershell
py -m venv venv
venv\Scripts\activate
```

Installer les dépendances :

```powershell
py -m pip install -r requirements.txt
```

### 2. Configuration de la clé API

1. Générer une clé API sur [Google AI Studio](https://aistudio.google.com/apikey).
2. Créer un fichier `.env` à la racine du projet et y ajouter la clé *(ne jamais la partager)* :

```env
GOOGLE_API_KEY=votre_cle_api_ici
```

### 3. Lancement des serveurs

* **Terminal 1 (Backend FastAPI) :**
  ```powershell
  py -m uvicorn app.main:app --reload --port 8000
  ```

* **Terminal 2 (Interface Streamlit) :**
  ```powershell
  py -m streamlit run ui/streamlit_app.py
  ```

### 4. Scénario de démonstration

1. Dans l'interface Streamlit, cliquer sur **« Indexar corpus por defecto »** (indexation des **60 chunks**).
2. Tester les requêtes suivantes :
   * `¿Quién interpreta a Ellen Ripley en Alien?` → **Réponse avec citation `[1]`** (Sigourney Weaver)
   * `¿Qué película habla de la eutanasia?` → **Mar Adentro**
   * `¿De qué trata Titanic?` → **Abstention** (film absent du corpus malgré un score de `0.608`)
   * `¿Cómo se hace una tarta de manzana?` → **Abstention** (hors sujet, score inférieur à `0.60`)

* Ajuster le curseur (*slider*) du seuil de similarité dans la barre latérale pour observer l'impact sur l'abstention.
* Déplier la section des fragments récupérés pour analyser les scores de similarité cosinus de chaque *chunk*.
* Consulter la documentation interactive de l'API sur `http://localhost:8000/docs`.
