"""
SmartHire — Streamlit Application
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from src import config
from src.data.preprocess import clean_text
from src.features.match_features import extract_skill_set

st.set_page_config(
    page_title="SmartHire Engine",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.hero-banner {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 8px 32px rgba(0,0,0,0.35);
}
.hero-title {
    font-size: 2.6rem;
    font-weight: 700;
    color: #ffffff;
    margin: 0;
    letter-spacing: -0.5px;
}
.hero-subtitle {
    font-size: 1rem;
    color: #a0aec0;
    margin-top: 0.4rem;
    margin-bottom: 0;
}
.hero-badge {
    display: inline-block;
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.15);
    color: #e2e8f0;
    font-size: 0.75rem;
    font-weight: 500;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    margin-top: 0.75rem;
    margin-right: 0.4rem;
}

.metric-card {
    background: linear-gradient(135deg, #1a1a2e, #16213e);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    text-align: center;
    color: white;
    box-shadow: 0 4px 20px rgba(0,0,0,0.2);
}
.metric-value {
    font-size: 1.8rem;
    font-weight: 700;
    color: #7c3aed;
}
.metric-label {
    font-size: 0.82rem;
    color: #94a3b8;
    margin-top: 0.25rem;
}

.job-card {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    border: 1px solid rgba(124,58,237,0.25);
    border-radius: 12px;
    padding: 1rem 1.3rem;
    margin-bottom: 0.8rem;
    transition: border-color 0.2s, transform 0.15s;
}
.job-card:hover { border-color: #7c3aed; transform: translateY(-2px); }
.job-title   { font-size: 1rem; font-weight: 600; color: #e2e8f0; margin: 0; }
.job-company { font-size: 0.85rem; color: #94a3b8; margin-top: 0.15rem; }
.job-meta    { display: flex; gap: 0.5rem; flex-wrap: wrap; margin-top: 0.5rem; }
.job-tag {
    background: rgba(124,58,237,0.2);
    color: #c4b5fd;
    font-size: 0.72rem;
    padding: 0.15rem 0.5rem;
    border-radius: 999px;
    border: 1px solid rgba(124,58,237,0.3);
}
.score-pill {
    background: linear-gradient(90deg, #7c3aed, #06b6d4);
    color: white;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
}

.skill-present {
    display: inline-block;
    background: rgba(16,185,129,0.15);
    color: #6ee7b7;
    border: 1px solid rgba(16,185,129,0.3);
    border-radius: 999px;
    padding: 0.2rem 0.6rem;
    font-size: 0.78rem;
    margin: 0.15rem;
}
.skill-missing {
    display: inline-block;
    background: rgba(239,68,68,0.12);
    color: #fca5a5;
    border: 1px solid rgba(239,68,68,0.25);
    border-radius: 999px;
    padding: 0.2rem 0.6rem;
    font-size: 0.78rem;
    margin: 0.15rem;
}

.section-header {
    font-size: 1.15rem;
    font-weight: 600;
    color: #c4b5fd;
    border-bottom: 1px solid rgba(124,58,237,0.3);
    padding-bottom: 0.4rem;
    margin-bottom: 1rem;
}

.warning-box {
    background: rgba(251,191,36,0.1);
    border: 1px solid rgba(251,191,36,0.3);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    color: #fde68a;
    font-size: 0.9rem;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading classifier…")
def _load_classifier():
    try:
        from src.models.classifier import load_model
        return load_model()
    except FileNotFoundError:
        return None


@st.cache_resource(show_spinner="Loading job corpus…")
def _load_recommender_artifacts():
    try:
        from src.models.recommender import load_vectorizer, load_job_matrix
        vec    = load_vectorizer()
        matrix = load_job_matrix()
        df     = pd.read_csv(config.JOBS_CLEAN_CSV)
        return vec, matrix, df
    except (FileNotFoundError, Exception):
        return None, None, None


@st.cache_resource(show_spinner="Loading fit predictor…")
def _load_fit_predictor():
    try:
        from src.models.fit_predictor import load_fit_model
        return load_fit_model()
    except Exception:
        return None


@st.cache_resource(show_spinner="Loading market clusters…")
def _load_clustering():
    try:
        from src.models.clustering import load_clustering_artifacts
        return load_clustering_artifacts()
    except Exception:
        return None, None


classifier                          = _load_classifier()
vectorizer, job_matrix, df_jobs     = _load_recommender_artifacts()
fit_model                           = _load_fit_predictor()
kmeans_model, df_clusters           = _load_clustering()


def _not_trained_warning():
    st.markdown("""
    <div class='warning-box'>
    ⚠️ <strong>Models not trained yet.</strong><br>
    Run the notebooks or execution pipeline to generate artifacts in <code>models/</code>.
    </div>
    """, unsafe_allow_html=True)


st.markdown("""
<div class='hero-banner'>
  <p class='hero-title'>🎯 SmartHire Engine</p>
  <p class='hero-subtitle'>Resume-to-Job Matching, Skill Gap &amp; Candidate Fit Analytics</p>
  <span class='hero-badge'>scikit-learn</span>
  <span class='hero-badge'>TF-IDF Cosine Similarity</span>
  <span class='hero-badge'>K-Means Clustering</span>
  <span class='hero-badge'>Gradient Boosting</span>
</div>
""", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
with c1:
    clf_status = "✅ Loaded" if classifier is not None else "❌ Not trained"
    st.markdown(f"<div class='metric-card'><div class='metric-value'>{clf_status}</div>"
                f"<div class='metric-label'>Resume Classifier</div></div>", unsafe_allow_html=True)
with c2:
    n_jobs = f"{len(df_jobs):,}" if df_jobs is not None else "❌"
    st.markdown(f"<div class='metric-card'><div class='metric-value'>{n_jobs}</div>"
                f"<div class='metric-label'>Indexed Job Postings</div></div>", unsafe_allow_html=True)
with c3:
    fit_status = "✅ Loaded" if fit_model is not None else "❌ Pending"
    st.markdown(f"<div class='metric-card'><div class='metric-value'>{fit_status}</div>"
                f"<div class='metric-label'>Fit Predictor</div></div>", unsafe_allow_html=True)
with c4:
    cluster_status = f"{config.N_MARKET_CLUSTERS} Clusters" if kmeans_model is not None else "❌ Pending"
    st.markdown(f"<div class='metric-card'><div class='metric-value'>{cluster_status}</div>"
                f"<div class='metric-label'>Market Segments</div></div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📄 Resume Classifier",
    "🔍 Job Recommender",
    "📊 Skill Gap Report",
    "🎯 Fit & Shortlisting Predictor",
    "🌐 Market Clusters & Topics",
])


# Tab 1: Resume Classifier
with tab1:
    st.markdown("<div class='section-header'>Predict Job Category from Resume Text</div>",
                unsafe_allow_html=True)

    if classifier is None:
        _not_trained_warning()
    else:
        resume_input = st.text_area(
            "Paste your resume text below",
            height=260,
            placeholder="Copy and paste the full text of your resume here…",
            key="clf_input",
        )

        col_btn, _ = st.columns([1, 5])
        with col_btn:
            classify_btn = st.button("🔮 Classify", type="primary", key="clf_btn")

        if classify_btn:
            if not resume_input.strip():
                st.warning("Please paste some resume text first.")
            else:
                with st.spinner("Analysing…"):
                    from src.models.classifier import predict_category
                    cleaned = clean_text(resume_input)
                    label, proba = predict_category(cleaned, classifier)

                st.success(f"**Predicted Category:** {label}")
                st.markdown("<div class='section-header'>Confidence Distribution</div>",
                            unsafe_allow_html=True)

                top_proba = sorted(proba.items(), key=lambda x: x[1], reverse=True)[:10]
                for cat, p in top_proba:
                    col_l, col_p = st.columns([3, 1])
                    with col_l:
                        st.progress(p, text=cat)
                    with col_p:
                        st.markdown(
                            f"<div style='text-align:right;color:#c4b5fd;font-weight:600;"
                            f"padding-top:0.35rem'>{p*100:.1f}%</div>",
                            unsafe_allow_html=True
                        )


# Tab 2: Job Recommender
with tab2:
    st.markdown("<div class='section-header'>Find the Most Relevant Jobs for Your Resume</div>",
                unsafe_allow_html=True)

    if vectorizer is None or job_matrix is None or df_jobs is None:
        _not_trained_warning()
    else:
        col_input, col_filters = st.columns([3, 1])

        with col_input:
            resume_rec = st.text_area(
                "Paste your resume text",
                height=220,
                placeholder="Copy and paste the full text of your resume here…",
                key="rec_input",
            )

        with col_filters:
            st.markdown("**Filters**")
            top_n = st.slider("Top N results", 5, 25, 10, key="rec_topn")

            worktype_opts = ["Any"] + sorted(
                df_jobs[config.JOB_WORKTYPE].dropna().unique().tolist()
            )
            sel_worktype = st.selectbox("Work type", worktype_opts, key="rec_wt")

            seniority_opts = ["Any"] + sorted(
                df_jobs[config.JOB_SENIORITY].dropna().unique().tolist()
            )
            sel_seniority = st.selectbox("Seniority", seniority_opts, key="rec_sen")

        rec_btn = st.button("🔍 Find Jobs", type="primary", key="rec_btn")

        if rec_btn:
            if not resume_rec.strip():
                st.warning("Please paste your resume text first.")
            else:
                with st.spinner("Searching job corpus…"):
                    from src.models.recommender import recommend_jobs

                    filters = {}
                    if sel_worktype != "Any":
                        filters[config.JOB_WORKTYPE] = sel_worktype
                    if sel_seniority != "Any":
                        filters[config.JOB_SENIORITY] = sel_seniority

                    cleaned_resume = clean_text(resume_rec)
                    results = recommend_jobs(
                        resume_text = cleaned_resume,
                        vectorizer  = vectorizer,
                        job_matrix  = job_matrix,
                        job_df      = df_jobs,
                        top_n       = top_n,
                        filters     = filters if filters else None,
                    )

                if results is None or len(results) == 0:
                    st.info("No matching jobs found with the current filters. Try removing filters.")
                else:
                    st.success(f"Found **{len(results)}** relevant jobs")
                    st.markdown("<br>", unsafe_allow_html=True)

                    for _, row in results.iterrows():
                        title    = row.get(config.JOB_TITLE_COL, "Unknown Title")
                        company  = row.get(config.JOB_COMPANY,   "Unknown Company")
                        location = row.get(config.JOB_LOC_COL,   "")
                        seniority= row.get(config.JOB_SENIORITY, "")
                        worktype = row.get(config.JOB_WORKTYPE,  "")
                        url      = row.get(config.JOB_URL_COL,   "")
                        score    = row.get("similarity_score", 0.0)

                        tags_html = ""
                        for tag in [location, seniority, worktype]:
                            if tag and str(tag).strip() and str(tag).lower() != "nan":
                                tags_html += f"<span class='job-tag'>{tag}</span>"

                        link_html = (f"<a href='{url}' target='_blank' "
                                     f"style='color:#7c3aed;font-size:0.8rem'>🔗 View Job</a>"
                                     if url and str(url).startswith("http") else "")

                        st.markdown(f"""
                        <div class='job-card'>
                          <div style='display:flex;justify-content:space-between;align-items:flex-start'>
                            <div>
                              <p class='job-title'>{title}</p>
                              <p class='job-company'>{company}</p>
                            </div>
                            <span class='score-pill'>{score:.0%} match</span>
                          </div>
                          <div class='job-meta'>{tags_html}</div>
                          <div style='margin-top:0.5rem'>{link_html}</div>
                        </div>
                        """, unsafe_allow_html=True)


# Tab 3: Skill Gap Report
with tab3:
    st.markdown("<div class='section-header'>Identify Skill Gaps for Your Target Role</div>",
                unsafe_allow_html=True)

    if vectorizer is None or df_jobs is None:
        _not_trained_warning()
    else:
        col_l, col_r = st.columns([3, 2])

        with col_l:
            skills_input = st.text_area(
                "Your skills (comma-separated or paste resume text)",
                height=180,
                placeholder="e.g. Python, SQL, Machine Learning, pandas, scikit-learn, Tableau",
                key="gap_skills",
            )

        with col_r:
            role_options = sorted(
                df_jobs[config.JOB_QUERY_COL].dropna().value_counts().head(60).index.tolist()
            )
            target_role = st.selectbox("Target Role", options=role_options, key="gap_role")
            custom_role = st.text_input("Or type a custom role", placeholder="e.g. Product Manager", key="gap_custom_role")
            top_n_vocab = st.slider("Role vocabulary depth", 10, 50, 30, key="gap_vocab")

        gap_btn = st.button("📊 Analyse Gap", type="primary", key="gap_btn")

        if gap_btn:
            if not skills_input.strip():
                st.warning("Please enter your skills or paste your resume text.")
            else:
                with st.spinner("Computing skill gap…"):
                    from src.models.skill_gap import build_skill_gap_report

                    role = custom_role.strip() if custom_role.strip() else target_role
                    report = build_skill_gap_report(
                        resume_text_or_skills = skills_input,
                        target_role           = role,
                        job_df                = df_jobs,
                        vectorizer            = vectorizer,
                        top_n                 = top_n_vocab,
                    )

                if "error" in report:
                    st.error(report["error"])
                else:
                    coverage  = report["coverage"]
                    gap_score = report["gap_score"]

                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("Target Role",     report["target_role"])
                    k2.metric("Coverage",        f"{coverage*100:.1f}%")
                    k3.metric("Gap to Close",    f"{gap_score*100:.1f}%")
                    k4.metric("Resume Skills",   report["resume_skill_count"])

                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown(f"**Overall Coverage:** {coverage*100:.1f}% of key role skills detected")
                    st.progress(coverage)

                    st.markdown("<br>", unsafe_allow_html=True)

                    col_present, col_missing = st.columns(2)

                    with col_present:
                        st.markdown(f"#### ✅ Present Skills ({len(report['present'])})")
                        pills = "".join(
                            f"<span class='skill-present'>{t}</span>"
                            for t, _ in report["present"]
                        )
                        st.markdown(f"<div style='line-height:2'>{pills}</div>", unsafe_allow_html=True)

                    with col_missing:
                        st.markdown(f"#### ❌ Skills to Acquire ({len(report['missing'])})")
                        pills = "".join(
                            f"<span class='skill-missing'>{t} <small>[{w:.3f}]</small></span>"
                            for t, w in report["missing"]
                        )
                        st.markdown(f"<div style='line-height:2'>{pills}</div>", unsafe_allow_html=True)


# Tab 4: Candidate Fit Predictor
with tab4:
    st.markdown("<div class='section-header'>Predict Candidate Role Fit &amp; Shortlisting suitability</div>",
                unsafe_allow_html=True)

    if fit_model is None or vectorizer is None:
        _not_trained_warning()
    else:
        col_res, col_job = st.columns(2)

        with col_res:
            res_fit_input = st.text_area("Candidate Resume Text", height=220, placeholder="Paste candidate resume text or summary here…", key="fit_res_text")
            res_skills_input = st.text_input("Candidate Skills (optional, comma-separated)", placeholder="e.g. Python, Machine Learning, SQL, pandas", key="fit_res_skills")

        with col_job:
            job_fit_input = st.text_area("Target Job Description", height=220, placeholder="Paste target job posting title & requirements here…", key="fit_job_text")
            job_skills_input = st.text_input("Required Job Skills (optional, comma-separated)", placeholder="e.g. Python, PyTorch, Docker, Kubernetes, AWS", key="fit_job_skills")

        col_fit_btn, col_thresh = st.columns([2, 1])
        with col_fit_btn:
            eval_fit_btn = st.button("🎯 Predict Role Fit", type="primary", key="fit_btn")
        with col_thresh:
            threshold = st.slider("Shortlist Threshold", 0.50, 0.90, 0.65, 0.05, key="fit_thresh")

        if eval_fit_btn:
            if not res_fit_input.strip() or not job_fit_input.strip():
                st.warning("Please provide both Candidate Resume text and Target Job Description.")
            else:
                with st.spinner("Evaluating match features & predicting fit…"):
                    from src.models.fit_predictor import predict_candidate_fit

                    result = predict_candidate_fit(
                        resume_text=clean_text(res_fit_input),
                        resume_skills=res_skills_input if res_skills_input.strip() else res_fit_input,
                        job_text=clean_text(job_fit_input),
                        job_skills=job_skills_input if job_skills_input.strip() else job_fit_input,
                        vectorizer=vectorizer,
                        fit_model=fit_model,
                        shortlist_threshold=threshold,
                    )

                score = result["predicted_score"]
                decision = result["decision"]
                features = result["features"]

                f1, f2, f3 = st.columns(3)
                f1.metric("Predicted Fit Score", f"{score * 100:.1f}%")
                f2.metric("Decision Status", decision)
                f3.metric("TF-IDF Similarity", f"{features['tfidf_cosine_sim'] * 100:.1f}%")

                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown(f"**Fit Progress:** {score * 100:.1f}% against threshold ({threshold * 100:.0f}%)")
                st.progress(score)

                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("#### Match Signal Breakdown")
                
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Skill Overlap", f"{features['skill_overlap_ratio'] * 100:.1f}%")
                m2.metric("Title Alignment", "Yes ✅" if features['title_overlap_flag'] > 0 else "No ❌")
                m3.metric("Candidate Skills", int(features['skill_count_resume']))
                m4.metric("Job Skills", int(features['skill_count_job']))


# Tab 5: Job Market Clusters & Topics
with tab5:
    st.markdown("<div class='section-header'>Explore Job Market Segments &amp; Key Skill Topics</div>",
                unsafe_allow_html=True)

    if kmeans_model is None or df_clusters is None or vectorizer is None:
        _not_trained_warning()
    else:
        from src.models.clustering import extract_cluster_topics

        topics = extract_cluster_topics(kmeans_model, vectorizer, top_n=10)
        cluster_options = sorted(df_clusters["cluster_name"].unique().tolist())

        col_cl_select, _ = st.columns([2, 1])
        with col_cl_select:
            sel_cluster = st.selectbox("Select Market Segment Cluster", cluster_options, key="cl_select")

        selected_cid = int(df_clusters[df_clusters["cluster_name"] == sel_cluster]["cluster_id"].iloc[0])
        cluster_jobs = df_clusters[df_clusters["cluster_id"] == selected_cid]

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"### {sel_cluster}")
        st.markdown(f"Total job postings in this market segment: **{len(cluster_jobs):,}** ({len(cluster_jobs)/len(df_clusters)*100:.1f}% of market)")

        col_top_words, col_sample_jobs = st.columns([1, 1])

        with col_top_words:
            st.markdown("#### 🔑 Key Topic Keywords (TF-IDF Weight)")
            top_words = topics[selected_cid]
            words_df = pd.DataFrame(top_words, columns=["Keyword", "TF-IDF Weight"])
            st.dataframe(
                words_df,
                column_config={
                    "Keyword": st.column_config.TextColumn("Topic Keyword"),
                    "TF-IDF Weight": st.column_config.NumberColumn("Cluster Weight", format="%.4f"),
                },
                use_container_width=True,
                hide_index=True,
            )

        with col_sample_jobs:
            st.markdown("#### 📋 Sample Postings in Segment")
            sample_df = cluster_jobs[[config.JOB_TITLE_COL, config.JOB_COMPANY, config.JOB_LOC_COL]].head(10)
            st.dataframe(sample_df, use_container_width=True, hide_index=True)
