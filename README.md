# SmartHire – Resume-to-Job Matching & Career Guidance Engine

Classical machine learning system (scikit-learn only — **no LLMs or generative AI**) that parses resumes, recommends jobs via TF-IDF cosine similarity, predicts resume categories, scores role fit, and reports skill gaps. Deployed with **Streamlit**.

## Features

| Module | Description |
|--------|-------------|
| **Job Recommender** | Content-based filtering: TF-IDF + cosine similarity against a merged job corpus |
| **Resume Classifier** | Supervised category prediction (Logistic Regression, Random Forest, SVM) |
| **Fit Predictor** *(optional)* | Engineered match features + Logistic Regression / XGBoost |
| **Clustering & Topics** | K-Means on job vectors for market segments and skill-gap baselines |
| **Skill Gap Report** | Compare candidate skills to target role / cluster vocabulary |

## Critical design constraint

The **job-corpus TF-IDF vectorizer is fitted once** on the merged job corpus and saved to `models/job_tfidf_vectorizer.pkl`. At inference, resumes are transformed with `load_vectorizer()` — never re-fit independently. Cosine similarity requires both vectors from the same fitted vectorizer.

## Project structure

```
smarthire/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/              # Kaggle downloads (gitignored)
│   ├── interim/
│   └── processed/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_resume_classifier.ipynb
│   ├── 03_recommender.ipynb
│   ├── 04_clustering_topics.ipynb
│   └── 05_fit_predictor.ipynb
├── src/
│   ├── config.py
│   ├── data/
│   │   ├── load_data.py
│   │   └── preprocess.py
│   ├── features/
│   │   ├── text_features.py    # fit_vectorizer / save / load
│   │   └── match_features.py
│   ├── models/
│   │   ├── classifier.py
│   │   ├── recommender.py
│   │   ├── clustering.py
│   │   └── fit_predictor.py
│   ├── parsing/
│   │   └── resume_parser.py
│   └── evaluate.py
├── models/                 # Saved .pkl artifacts at runtime
├── app/
│   └── streamlit_app.py
├── reports/
│   └── figures/
└── tests/
    └── test_features.py
```

## Setup

### 1. Clone / enter project and create a virtual environment

```bash
cd smarthire
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download NLP resources

```bash
python -m nltk.downloader stopwords punkt punkt_tab wordnet omw-1.4
python -m spacy download en_core_web_sm
```

### 4. Add datasets

Place files in `data/raw/` (see **Next steps** below). Update column names in `src/config.py` if your CSV schema differs.

### 5. Run the Streamlit app

```bash
streamlit run app/streamlit_app.py
```

The app runs without trained models and shows placeholders until you complete the notebooks.

### 6. Run tests

```bash
pytest tests/ -v
```

## Training workflow (notebooks)

1. `01_eda.ipynb` — explore resume and job datasets  
2. `02_resume_classifier.ipynb` — train and save category classifier  
3. `03_recommender.ipynb` — merge jobs, **fit TF-IDF once**, save vectorizer + matrix  
4. `04_clustering_topics.ipynb` — K-Means, elbow/silhouette, cluster skill profiles  
5. `05_fit_predictor.ipynb` — optional fit/shortlisting model  

## License

MIT
