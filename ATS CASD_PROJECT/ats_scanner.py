import os
import re
import argparse
import pandas as pd
import pdfplumber
from docx import Document
from sentence_transformers import SentenceTransformer, util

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


def extract_text(file_path):
    file_path = str(file_path).lower()
    try:
        if file_path.endswith(".pdf"):
            text = ""
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            return text.strip()
        elif file_path.endswith(".docx"):
            doc = Document(file_path)
            return "\n".join([p.text for p in doc.paragraphs if p.text]).strip()
        else:
            print(f"[SKIP] Unsupported format: {file_path}")
            return ""
    except Exception as e:
        print(f"[ERROR] Cannot read file {file_path}: {e}")
        return ""


def extract_keywords(text, min_length=3, top_n=50):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    words = text.split()
    filtered = [w for w in words if len(w) >= min_length and w not in STOPWORDS and not w.isdigit()]
    if len(set(filtered)) > top_n:
        from collections import Counter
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
        print(f"[ERROR] Semantic scoring failed: {e}")
        return 0.0


def final_score(keyword, semantic, kw_weight=0.3, sem_weight=0.7):
    return round((kw_weight * keyword) + (sem_weight * semantic), 2)


def main():
    parser = argparse.ArgumentParser(description="Universal ATS Resume Scanner")
    parser.add_argument("--resumes", default="resumes", help="Folder with PDF/DOCX resumes")
    parser.add_argument("--jd", default="job_description.txt", help="Path to job description .txt file")
    parser.add_argument("--output", default="ats_results.csv", help="Output CSV filename")
    parser.add_argument("--kw-weight", type=float, default=0.3, help="Keyword score weight (0-1)")
    parser.add_argument("--sem-weight", type=float, default=0.7, help="Semantic score weight (0-1)")
    parser.add_argument("--top-n", type=int, default=50, help="Max keywords to extract from JD")
    args = parser.parse_args()

    total = args.kw_weight + args.sem_weight
    if total == 0:
        print("[ERROR] Both weights cannot be zero.")
        return
    kw_w = args.kw_weight / total
    sem_w = args.sem_weight / total

    print("[INFO] Loading AI model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    if not os.path.exists(args.jd):
        print(f"[ERROR] Job description not found: {args.jd}")
        return

    with open(args.jd, "r", encoding="utf-8") as f:
        jd_text = f.read().strip()

    if not jd_text:
        print("[ERROR] Job description file is empty.")
        return

    print("[INFO] Analyzing job description for keywords...")
    keywords = extract_keywords(jd_text, top_n=args.top_n)
    print(f"[INFO] Extracted {len(keywords)} role-specific keywords.\n")

    if not os.path.isdir(args.resumes):
        print(f"[ERROR] Resume folder not found: {args.resumes}")
        return

    files = [f for f in os.listdir(args.resumes) if f.lower().endswith((".pdf", ".docx"))]
    if not files:
        print(f"[WARNING] No PDF/DOCX files found in '{args.resumes}'")
        return

    results = []
    print(f"[INFO] Scanning {len(files)} resume(s)...")

    for file in files:
        path = os.path.join(args.resumes, file)
        print(f"  → {file}")
        resume_text = extract_text(path)
        if not resume_text:
            continue
        kw_score, matched = keyword_score(resume_text, keywords)
        sem_score = semantic_score(resume_text, jd_text, model)
        total_score = final_score(kw_score, sem_score, kw_w, sem_w)
        results.append({
            "Rank": 0,
            "Resume": file,
            "Keyword_Score": kw_score,
            "Semantic_Score": sem_score,
            "Final_Score": total_score,
            "Matched_Keywords": ", ".join(matched),
            "Match_Count": len(matched)
        })

    if not results:
        print("[ERROR] No resumes could be processed.")
        return

    df = pd.DataFrame(results).sort_values(by="Final_Score", ascending=False).reset_index(drop=True)
    df["Rank"] = df.index + 1
    df = df[["Rank", "Resume", "Final_Score", "Semantic_Score", "Keyword_Score", "Match_Count", "Matched_Keywords"]]

    print("\n" + "=" * 100)
    print("ATS SCREENING RESULTS (Role-Agnostic)")
    print("=" * 100)
    print(df.to_string(index=False))
    print("=" * 100)

    df.to_csv(args.output, index=False)
    print(f"\n[INFO] Results exported to: {args.output}")
    top = df.iloc[0]
    print(f"\n🏆 BEST MATCH: {top['Resume']} | Final Score: {top['Final_Score']}")


if __name__ == "__main__":
    main()