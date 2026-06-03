import os
import re
import io
import base64
import pandas as pd
import pdfplumber
from docx import Document
from sentence_transformers import SentenceTransformer, util
import streamlit as st
from collections import Counter
import plotly.express as px
import plotly.graph_objects as go

# =============================================================================
# PAGE CONFIG
# =============================================================================
st.set_page_config(
    page_title="TalentMatch AI | Smart ATS Scanner",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# CUSTOM CSS
# =============================================================================
def load_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    * { font-family: 'Inter', sans-serif; }

    /* Main Background */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e293b 0%, #0f172a 100%);
        border-right: 1px solid rgba(255,255,255,0.1);
    }

    /* Headers */
    h1 {
        background: linear-gradient(90deg, #60a5fa, #a78bfa, #f472b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800 !important;
        font-size: 2.5rem !important;
        letter-spacing: -0.02em;
    }

    h2 {
        color: #e2e8f0 !important;
        font-weight: 600 !important;
        border-left: 4px solid #60a5fa;
        padding-left: 12px;
    }

    h3 {
        color: #cbd5e1 !important;
        font-weight: 500 !important;
    }

    /* Cards */
    .metric-card {
        background: linear-gradient(135deg, rgba(30,41,59,0.8), rgba(15,23,42,0.9));
        border: 1px solid rgba(96,165,250,0.2);
        border-radius: 16px;
        padding: 20px;
        margin: 10px 0;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }

    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 40px rgba(96,165,250,0.15);
        border-color: rgba(96,165,250,0.4);
    }

    .winner-card {
        background: linear-gradient(135deg, rgba(251,191,36,0.1), rgba(245,158,11,0.05));
        border: 2px solid rgba(251,191,36,0.4);
        border-radius: 20px;
        padding: 24px;
        margin: 16px 0;
        box-shadow: 0 0 40px rgba(251,191,36,0.1);
    }

    /* Score Badges */
    .score-badge {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.85rem;
        letter-spacing: 0.02em;
    }

    .score-high { background: rgba(34,197,94,0.2); color: #4ade80; border: 1px solid rgba(34,197,94,0.3); }
    .score-mid { background: rgba(251,191,36,0.2); color: #fbbf24; border: 1px solid rgba(251,191,36,0.3); }
    .score-low { background: rgba(239,68,68,0.2); color: #f87171; border: 1px solid rgba(239,68,68,0.3); }

    /* Upload Area */
    [data-testid="stFileUploader"] {
        background: rgba(30,41,59,0.6);
        border: 2px dashed rgba(96,165,250,0.3);
        border-radius: 16px;
        padding: 20px;
    }

    [data-testid="stFileUploader"]:hover {
        border-color: rgba(96,165,250,0.6);
        background: rgba(30,41,59,0.8);
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(90deg, #3b82f6, #8b5cf6) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 12px 32px !important;
        font-weight: 600 !important;
        letter-spacing: 0.02em;
        box-shadow: 0 4px 20px rgba(59,130,246,0.3);
        transition: all 0.3s ease !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(59,130,246,0.4) !important;
    }

    /* Text Area */
    .stTextArea textarea {
        background: rgba(30,41,59,0.8);
        border: 1px solid rgba(96,165,250,0.2);
        border-radius: 12px;
        color: #e2e8f0;
        font-size: 0.95rem;
    }

    .stTextArea textarea:focus {
        border-color: #60a5fa;
        box-shadow: 0 0 0 3px rgba(96,165,250,0.1);
    }

    /* DataFrame */
    .stDataFrame {
        background: rgba(30,41,59,0.6);
        border-radius: 16px;
        overflow: hidden;
    }

    /* Progress Bar */
    .stProgress > div > div {
        background: linear-gradient(90deg, #3b82f6, #8b5cf6, #ec4899) !important;
        border-radius: 10px;
    }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 8px; }
    ::-webkit-scrollbar-track { background: #0f172a; }
    ::-webkit-scrollbar-thumb { background: #334155; border-radius: 4px; }
    ::-webkit-scrollbar-thumb:hover { background: #475569; }

    /* Animations */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }

    .animate-in {
        animation: fadeIn 0.6s ease-out forwards;
    }

    /* Divider */
    hr {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(96,165,250,0.3), transparent);
        margin: 2rem 0;
    }

    /* Info Box */
    .info-box {
        background: rgba(59,130,246,0.1);
        border-left: 4px solid #3b82f6;
        border-radius: 0 12px 12px 0;
        padding: 16px;
        color: #93c5fd;
    }

    /* Tag Pills */
    .tag-pill {
        display: inline-block;
        background: rgba(139,92,246,0.15);
        color: #c4b5fd;
        border: 1px solid rgba(139,92,246,0.3);
        border-radius: 20px;
        padding: 4px 12px;
        margin: 3px;
        font-size: 0.8rem;
        font-weight: 500;
    }
    </style>
    """, unsafe_allow_html=True)

load_css()

# =============================================================================
# STOPWORDS
# =============================================================================
STOPWORDS = {
    'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of',
    'with', 'by', 'from', 'up', 'about', 'into', 'through', 'during', 'before',
    'after', 'above', 'below', 'between', 'among', 'is', 'are', 'was', 'were',
    'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
    'would', 'could', 'should', 'may', 'might', 'must', 'shall', 'can', 'need',
    'this', 'that', 'these', 'those', 'i', 'me', 'my', 'we', 'our', 'you', 'your',
    'he', 'him', 'his', 'she', 'her', 'it', 'its', 'they', 'them', 'their', 'what',
    'which', 'who', 'whom', 'whose', 'where', 'when', 'why', 'how', 'all', 'any',
    'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor',
    'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 'just', 'also', 'as',
    'if', 'then', 'else', 'however', 'therefore', 'thus', 'since', 'until', 'while',
    'because', 'although', 'unless', 'whether', 'once', 'experience', 'work', 'job',
    'role', 'position', 'candidate', 'company', 'team', 'looking', 'seeking',
    'required', 'responsibilities', 'requirements', 'qualifications', 'skills',
    'ability', 'able', 'preferred', 'plus', 'opportunity', 'join', 'us', 'etc',
    'eg', 'ideally', 'including', 'within', 'across', 'using', 'based',
    'related', 'various', 'multiple', 'years', 'month', 'day', 'time', 'good',
    'strong', 'excellent', 'solid', 'proven', 'track', 'record', 'hand', 'end',
    'new', 'existing', 'internal', 'external', 'next', 'previous', 'following',
    'ensure', 'help', 'support', 'assist', 'provide', 'perform', 'responsible',
    'develop', 'develops', 'developed', 'create', 'creates', 'created', 'build',
    'maintain', 'implement', 'manage', 'managed', 'lead', 'led', 'worked', 'used'
}

# =============================================================================
# FUNCTIONS
# =============================================================================
@st.cache_resource(show_spinner=False)
def load_model():
    with st.spinner("🧠 Loading AI Model..."):
        return SentenceTransformer("all-MiniLM-L6-v2")

def extract_text(file_obj, filename):
    filename = str(filename).lower()
    try:
        if filename.endswith(".pdf"):
            text = ""
            with pdfplumber.open(file_obj) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            return text.strip()
        elif filename.endswith(".docx"):
            doc = Document(file_obj)
            return "\n".join([p.text for p in doc.paragraphs if p.text]).strip()
        else:
            return ""
    except Exception as e:
        st.error(f"❌ Error reading {filename}: {e}")
        return ""

def extract_keywords(text, min_length=3, top_n=50):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    words = text.split()
    filtered = [w for w in words if len(w) >= min_length and w not in STOPWORDS and not w.isdigit()]
    if len(set(filtered)) > top_n:
        counts = Counter(filtered)
        keywords = [word for word, _ in counts.most_common(top_n)]
    else:
        keywords = list(set(filtered))
    return keywords

def keyword_score(resume_text, keywords):
    if not keywords:
        return 0.0, []
    resume_words = set(re.findall(r'\b\w+\b', resume_text.lower()))
    matches = [k for k in keywords if k in resume_words]
    score = (len(matches) / len(keywords)) * 100
    return round(score, 2), matches

def semantic_score(resume_text, jd_text, model):
    if not resume_text or not jd_text:
        return 0.0
    try:
        emb_resume = model.encode(resume_text, convert_to_tensor=True)
        emb_jd = model.encode(jd_text, convert_to_tensor=True)
        score = util.cos_sim(emb_resume, emb_jd).item() * 100
        return round(score, 2)
    except Exception as e:
        st.error(f"Semantic error: {e}")
        return 0.0

def final_score(keyword, semantic, kw_weight=0.3, sem_weight=0.7):
    total = kw_weight + sem_weight
    if total == 0:
        return 0.0
    return round(((kw_weight / total) * keyword) + ((sem_weight / total) * semantic), 2)

def get_score_color(score):
    if score >= 75:
        return "#4ade80"
    elif score >= 50:
        return "#fbbf24"
    else:
        return "#f87171"

def get_score_class(score):
    if score >= 75:
        return "score-high"
    elif score >= 50:
        return "score-mid"
    else:
        return "score-low"

# =============================================================================
# HEADER
# =============================================================================
model = load_model()

col1, col2 = st.columns([1, 4])
with col1:
    st.markdown("<h1 style='font-size:3rem; margin:0;'>🎯</h1>", unsafe_allow_html=True)
with col2:
    st.markdown("""
    <h1 style='margin-bottom:0;'>TalentMatch AI</h1>
    <p style='color:#94a3b8; font-size:1.1rem; margin-top:4px;'>
        Universal ATS Scanner — Works for <b>any job role</b> using AI-powered semantic matching
    </p>
    """, unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)

# =============================================================================
# SIDEBAR
# =============================================================================
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; margin-bottom:20px;'>
        <h2 style='border:none; padding:0; color:#60a5fa;'>⚙️ Settings</h2>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<p style='color:#94a3b8; font-size:0.9rem; margin-bottom:8px;'>🎚️ Scoring Weights</p>", unsafe_allow_html=True)
    kw_weight = st.slider("Keyword Match", 0.0, 1.0, 0.3, 0.05, help="Hard skills & tools explicitly mentioned")
    sem_weight = st.slider("Semantic Match", 0.0, 1.0, 0.7, 0.05, help="Overall meaning & context understanding")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<p style='color:#94a3b8; font-size:0.9rem; margin-bottom:8px;'>🔍 Analysis Depth</p>", unsafe_allow_html=True)
    top_n = st.slider("Max Keywords", 10, 100, 50, 5, help="How many keywords to extract from the job description")

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("""
    <div class='info-box' style='font-size:0.85rem;'>
        <b>💡 Pro Tip</b><br>
        <b>Technical roles:</b> Bump Keyword weight to 0.5+<br>
        <b>Creative/Management:</b> Keep Semantic at 0.7+
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("""
    <div style='text-align:center; color:#64748b; font-size:0.8rem;'>
        Powered by <b>Sentence Transformers</b><br>
        Model: <code>all-MiniLM-L6-v2</code>
    </div>
    """, unsafe_allow_html=True)

# =============================================================================
# MAIN INPUTS
# =============================================================================
left, right = st.columns([1.2, 1])

with left:
    st.markdown("""
    <div class='metric-card'>
        <h2 style='border-left-color:#f472b6;'>📝 Job Description</h2>
        <p style='color:#94a3b8; font-size:0.9rem; margin-bottom:12px;'>
            Paste the complete job posting. Our AI will automatically extract role-specific keywords.
        </p>
    </div>
    """, unsafe_allow_html=True)

    jd_text = st.text_area(
        "",
        height=280,
        placeholder="e.g. We are seeking a Senior Data Scientist with 5+ years of experience in Python, machine learning, SQL, and statistical analysis. You will build predictive models...",
        label_visibility="collapsed"
    )

with right:
    st.markdown("""
    <div class='metric-card'>
        <h2 style='border-left-color:#60a5fa;'>📎 Upload Resumes</h2>
        <p style='color:#94a3b8; font-size:0.9rem; margin-bottom:12px;'>
            Drag & drop multiple PDF or DOCX files. Batch processing supported.
        </p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "",
        type=["pdf", "docx"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if uploaded_files:
        st.markdown(f"""
        <div style='margin-top:12px;'>
            <span class='score-badge score-high'>✅ {len(uploaded_files)} file(s) ready</span>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# =============================================================================
# SCAN BUTTON
# =============================================================================
col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
with col_btn2:
    scan_clicked = st.button("🚀 Start AI Screening", use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)

# =============================================================================
# PROCESSING
# =============================================================================
if scan_clicked:
    if not jd_text.strip():
        st.warning("⚠️ Please paste a job description first.")
    elif not uploaded_files:
        st.warning("⚠️ Please upload at least one resume.")
    else:
        with st.spinner("🔮 Analyzing with AI..."):
            keywords = extract_keywords(jd_text, top_n=top_n)

            # Show extracted keywords as pills
            st.markdown("""
            <div class='metric-card animate-in'>
                <h3 style='color:#60a5fa; margin-bottom:12px;'>🔑 Extracted Role-Specific Keywords</h3>
                <p style='color:#94a3b8; font-size:0.85rem; margin-bottom:12px;'>
                    These keywords were automatically identified from your job description:
                </p>
            """, unsafe_allow_html=True)

            pills_html = " ".join([f'<span class="tag-pill">{k}</span>' for k in keywords[:30]])
            st.markdown(pills_html, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

            results = []
            progress_bar = st.progress(0)
            status_text = st.empty()

            for i, file in enumerate(uploaded_files):
                pct = (i + 1) / len(uploaded_files)
                progress_bar.progress(pct, text=f"Processing {file.name}... ({i+1}/{len(uploaded_files)})")

                file_obj = io.BytesIO(file.getvalue())
                resume_text = extract_text(file_obj, file.name)

                if not resume_text:
                    continue

                kw_score, matched = keyword_score(resume_text, keywords)
                sem_score = semantic_score(resume_text, jd_text, model)
                total = final_score(kw_score, sem_score, kw_weight, sem_weight)

                results.append({
                    "Rank": 0,
                    "Resume": file.name,
                    "Final Score": total,
                    "Semantic Score": sem_score,
                    "Keyword Score": kw_score,
                    "Matches": len(matched),
                    "Matched Keywords": ", ".join(matched)
                })

            progress_bar.empty()
            status_text.empty()

        if results:
            df = pd.DataFrame(results).sort_values(by="Final Score", ascending=False).reset_index(drop=True)
            df["Rank"] = df.index + 1
            df = df[["Rank", "Resume", "Final Score", "Semantic Score", "Keyword Score", "Matches", "Matched Keywords"]]

            # =================================================================
            # WINNER SECTION
            # =================================================================
            top = df.iloc[0]

            st.markdown("""
            <div class='winner-card animate-in'>
                <div style='display:flex; align-items:center; gap:16px; flex-wrap:wrap;'>
                    <div style='font-size:3rem;'>🏆</div>
                    <div style='flex:1;'>
                        <h2 style='border:none; padding:0; margin:0; color:#fbbf24;'>Best Match</h2>
                        <p style='color:#e2e8f0; font-size:1.2rem; margin:4px 0; font-weight:600;'>{}</p>
                    </div>
                    <div style='text-align:center; min-width:120px;'>
                        <div style='font-size:2.2rem; font-weight:800; color:#4ade80;'>{}</div>
                        <div style='color:#94a3b8; font-size:0.85rem;'>FINAL SCORE</div>
                    </div>
                </div>
            </div>
            """.format(top["Resume"], top["Final Score"]), unsafe_allow_html=True)

            # =================================================================
            # CHARTS
            # =================================================================
            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                fig_bar = go.Figure()
                colors = [get_score_color(s) for s in df["Final Score"]]

                fig_bar.add_trace(go.Bar(
                    x=df["Resume"],
                    y=df["Final Score"],
                    marker_color=colors,
                    text=df["Final Score"],
                    textposition="outside",
                    textfont=dict(color="#e2e8f0", size=12),
                ))

                fig_bar.update_layout(
                    title=dict(text="📊 Final Scores by Candidate", font=dict(color="#e2e8f0", size=16)),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(30,41,59,0.5)",
                    font=dict(color="#94a3b8"),
                    xaxis=dict(gridcolor="rgba(255,255,255,0.05)", tickfont=dict(color="#94a3b8")),
                    yaxis=dict(gridcolor="rgba(255,255,255,0.05)", range=[0, 105], tickfont=dict(color="#94a3b8")),
                    margin=dict(t=40, b=80),
                    showlegend=False
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            with chart_col2:
                fig_radar = go.Figure()

                for idx, row in df.head(3).iterrows():
                    fig_radar.add_trace(go.Scatterpolar(
                        r=[row["Final Score"], row["Semantic Score"], row["Keyword Score"], row["Matches"] * 2],
                        theta=["Final", "Semantic", "Keyword", "Matches"],
                        fill='toself',
                        name=row["Resume"][:20] + "..." if len(row["Resume"]) > 20 else row["Resume"],
                        line=dict(width=2)
                    ))

                fig_radar.update_layout(
                    polar=dict(
                        radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(255,255,255,0.1)", tickfont=dict(color="#94a3b8")),
                        bgcolor="rgba(30,41,59,0.5)",
                        angularaxis=dict(tickfont=dict(color="#e2e8f0"))
                    ),
                    showlegend=True,
                    legend=dict(font=dict(color="#e2e8f0")),
                    paper_bgcolor="rgba(0,0,0,0)",
                    title=dict(text="🕸️ Top 3 Comparison", font=dict(color="#e2e8f0", size=16)),
                    margin=dict(t=40, b=40)
                )
                st.plotly_chart(fig_radar, use_container_width=True)

            # =================================================================
            # RESULTS TABLE
            # =================================================================
            st.markdown("<h2 style='border-left-color:#a78bfa;'>📋 Detailed Results</h2>", unsafe_allow_html=True)

            # Style the dataframe
            def color_score(val):
                color = get_score_color(val)
                return f'color: {color}; font-weight: 700;'

            styled_df = df.style.applymap(color_score, subset=["Final Score", "Semantic Score", "Keyword Score"])
            st.dataframe(styled_df, use_container_width=True, height=400)

            # =================================================================
            # INDIVIDUAL CARDS
            # =================================================================
            st.markdown("<h2 style='border-left-color:#ec4899;'>🎴 Candidate Cards</h2>", unsafe_allow_html=True)

            cards_per_row = 3
            rows = [df.iloc[i:i+cards_per_row] for i in range(0, len(df), cards_per_row)]

            for row_df in rows:
                cols = st.columns(len(row_df))
                for idx, (col, (_, candidate)) in enumerate(zip(cols, row_df.iterrows())):
                    with col:
                        score_class = get_score_class(candidate["Final Score"])
                        medal = "🥇" if candidate["Rank"] == 1 else "🥈" if candidate["Rank"] == 2 else "🥉" if candidate["Rank"] == 3 else f"#{candidate['Rank']}"

                        st.markdown(f"""
                        <div class='metric-card animate-in' style='height:100%;'>
                            <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;'>
                                <span style='font-size:1.5rem;'>{medal}</span>
                                <span class='score-badge {score_class}'>{candidate["Final Score"]}%</span>
                            </div>
                            <h4 style='color:#e2e8f0; margin:0 0 8px 0; font-size:0.95rem; word-break:break-all;'>
                                {candidate["Resume"]}
                            </h4>
                            <div style='display:flex; gap:8px; margin-bottom:8px;'>
                                <div style='flex:1; background:rgba(30,41,59,0.8); border-radius:8px; padding:8px; text-align:center;'>
                                    <div style='color:#60a5fa; font-weight:700; font-size:1.1rem;'>{candidate["Semantic Score"]}</div>
                                    <div style='color:#64748b; font-size:0.7rem;'>Semantic</div>
                                </div>
                                <div style='flex:1; background:rgba(30,41,59,0.8); border-radius:8px; padding:8px; text-align:center;'>
                                    <div style='color:#f472b6; font-weight:700; font-size:1.1rem;'>{candidate["Keyword Score"]}</div>
                                    <div style='color:#64748b; font-size:0.7rem;'>Keyword</div>
                                </div>
                            </div>
                            <div style='color:#94a3b8; font-size:0.8rem;'>
                                <b>✓ {candidate["Matches"]} matches</b><br>
                                <span style='color:#64748b;'>{candidate["Matched Keywords"][:80]}{"..." if len(candidate["Matched Keywords"]) > 80 else ""}</span>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

            # =================================================================
            # DOWNLOAD
            # =================================================================
            st.markdown("<br>", unsafe_allow_html=True)
            csv = df.to_csv(index=False).encode("utf-8")

            dl_col1, dl_col2, dl_col3 = st.columns([1, 2, 1])
            with dl_col2:
                st.download_button(
                    "📥 Download Full Report (CSV)",
                    csv,
                    "ats_results.csv",
                    "text/csv",
                    use_container_width=True
                )

            st.balloons()
        else:
            st.error("❌ No valid resumes could be processed. Please check your files.")