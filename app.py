import os
import json
import re
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory
from flask_login import LoginManager, login_user, logout_user, login_required, current_user, UserMixin
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from sqlalchemy import create_engine, Column, Integer, String, Text, Date, Float
from sqlalchemy.orm import sessionmaker, declarative_base
from pdfminer.high_level import extract_text
import nltk
from nltk.corpus import stopwords

# Ensure NLTK stopwords
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

STOPWORDS = set(stopwords.words('english'))

# --- Config ---
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DB_PATH = os.path.join(BASE_DIR, "instance", "app.db")
os.makedirs(os.path.join(BASE_DIR, "instance"), exist_ok=True)
REAL_JOBS_JSON = os.path.join(BASE_DIR, "real_jobs.json")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
ALLOWED_EXTENSIONS = {'pdf', 'txt'}

# Flask + DB
app = Flask(__name__, static_folder="static")
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET", "dev-secret-change-me")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# SQLAlchemy setup
engine = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

# Flask-Login
login_manager = LoginManager()
login_manager.login_view = "login"
login_manager.init_app(app)

# --- Models ---
class User(Base, UserMixin):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    email = Column(String(200), unique=True, nullable=False)
    name = Column(String(200))
    password_hash = Column(String(300))
    resume_text = Column(Text, default="")  # stored parsed resume text
    skills = Column(Text, default="")       # comma-separated extracted keywords

class Job(Base):
    __tablename__ = "jobs"
    id = Column(Integer, primary_key=True)
    title = Column(String(500))
    company = Column(String(300))
    location = Column(String(300))
    description = Column(Text)
    link = Column(String(1000))
    postedDate = Column(String(50))
    source = Column(String(200))
    score = Column(Float, default=0.0)

Base.metadata.create_all(bind=engine)

# --- user loader ---
@login_manager.user_loader
def load_user(user_id):
    db = SessionLocal()
    return db.query(User).get(int(user_id))

# --- Helpers ---
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def normalize_text(s: str):
    if not s: return ""
    s = s.lower()
    s = re.sub(r'\W+', ' ', s)
    tokens = [t for t in s.split() if t not in STOPWORDS and len(t) > 1]
    return " ".join(tokens)

def extract_skills_from_text(text, top_n=30):
    # simple frequency-based keyword extraction (not fancy but works for resume)
    txt = normalize_text(text)
    freq = {}
    for token in txt.split():
        freq[token] = freq.get(token, 0) + 1
    # sort and take top tokens that look like skills (letters only)
    sorted_tokens = [t for t,_ in sorted(freq.items(), key=lambda kv: kv[1], reverse=True)]
    # heuristics: filter out numbers, far-too-common words, and take top_n
    skills = []
    for t in sorted_tokens:
        if len(skills) >= top_n: break
        if t.isalpha() and len(t) > 2:
            skills.append(t)
    return skills

def parse_pdf_text(path):
    try:
        text = extract_text(path)
        return text or ""
    except Exception as e:
        print("PDF parse error:", e)
        return ""

def score_job_for_user(job: Job, user_skills_set):
    # Score by overlap of job text tokens with user skills
    text = " ".join([job.title or "", job.description or ""])
    tokens = set(normalize_text(text).split())
    if not user_skills_set:
        return 0.0
    overlap = tokens.intersection(user_skills_set)
    score = len(overlap) / max(1, len(user_skills_set))
    return round(float(score), 4)

# --- Routes ---
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/signup", methods=["GET","POST"])
def signup():
    db = SessionLocal()
    if request.method == "POST":
        name = request.form.get("name","").strip()
        email = request.form.get("email","").strip().lower()
        password = request.form.get("password","")
        if not email or not password:
            flash("Email and password required", "danger")
            return redirect(url_for("signup"))
        exists = db.query(User).filter_by(email=email).first()
        if exists:
            flash("Account already exists. Please login.", "warning")
            return redirect(url_for("login"))
        hashed = generate_password_hash(password)
        user = User(name=name, email=email, password_hash=hashed)
        db.add(user); db.commit()
        flash("Account created. Login now.", "success")
        return redirect(url_for("login"))
    return render_template("signup.html")

@app.route("/login", methods=["GET","POST"])
def login():
    db = SessionLocal()
    if request.method == "POST":
        email = request.form.get("email","").strip().lower()
        password = request.form.get("password","")
        user = db.query(User).filter_by(email=email).first()
        if not user or not check_password_hash(user.password_hash, password):
            flash("Invalid credentials", "danger")
            return redirect(url_for("login"))
        login_user(user)
        flash("Logged in", "success")
        return redirect(url_for("dashboard"))
    return render_template("login.html")

@app.route("/logout")
@login_required
def logout():
    logout_user()
    flash("Logged out", "info")
    return redirect(url_for("index"))

@app.route("/upload_resume", methods=["GET","POST"])
@login_required
def upload_resume():
    db = SessionLocal()
    if request.method == "POST":
        # either a file or textarea
        if 'resume_file' in request.files and request.files['resume_file'].filename != "":
            f = request.files['resume_file']
            if allowed_file(f.filename):
                filename = secure_filename(f.filename)
                path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
                f.save(path)
                text = parse_pdf_text(path)
            else:
                flash("File type not allowed. Use PDF or TXT.", "danger")
                return redirect(url_for("upload_resume"))
        else:
            text = request.form.get("resume_text","").strip()
        if not text:
            flash("No resume content found.", "danger")
            return redirect(url_for("upload_resume"))
        skills = extract_skills_from_text(text)
        user = db.query(User).get(current_user.id)
        user.resume_text = text
        user.skills = ",".join(skills)
        db.commit()
        flash("Resume saved. Skills extracted: " + ", ".join(skills[:10]), "success")
        return redirect(url_for("dashboard"))
    return render_template("upload_resume.html")

@app.route("/dashboard")
@login_required
def dashboard():
    db = SessionLocal()
    user = db.query(User).get(current_user.id)
    # load all jobs
    jobs = db.query(Job).all()
    user_skills = set((user.skills or "").split(",")) if user.skills else set()
    # compute score
    scored = []
    for job in jobs:
        s = score_job_for_user(job, user_skills)
        scored.append((s, job))
    scored.sort(key=lambda x: x[0], reverse=True)
    # return top 100
    top = [ {"score": sc, "id": j.id, "title": j.title, "company": j.company, "location": j.location, "link": j.link, "postedDate": j.postedDate} for sc,j in scored[:200] ]
    return render_template("dashboard.html", user=user, jobs=top)

# Static route for uploaded files (optional)
@app.route('/uploads/<path:filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# --- Utility: load jobs JSON into DB (call from script) ---
def load_jobs_into_db(json_path=REAL_JOBS_JSON):
    db = SessionLocal()
    # Read JSON (expects list of objects) and insert if not exists
    with open(json_path, "r", encoding="utf-8") as f:
        jobs = json.load(f)
    count = 0
    for j in jobs:
        # dedupe by link or title+company
        link = j.get("link") or j.get("apply_link") or ""
        existing = db.query(Job).filter((Job.link == link) | ((Job.title == j.get("title")) & (Job.company == j.get("company")))).first()
        if existing:
            continue
        job = Job(
            title=j.get("title") or "No title",
            company=j.get("company") or "",
            location=j.get("location") or "",
            description=j.get("description") or "",
            link=link,
            postedDate=j.get("postedDate") or datetime.utcnow().strftime("%Y-%m-%d"),
            source=j.get("source","telegram")
        )
        db.add(job)
        count += 1
    db.commit()
    print(f"Inserted {count} new jobs.")
    db.close()

if __name__ == "__main__":
    # If you run app.py directly, start Flask dev server
    # optional: load jobs if DB empty
    db = SessionLocal()
    if db.query(Job).count() == 0 and os.path.exists(REAL_JOBS_JSON):
        print("Job DB empty — loading jobs from real_jobs.json ...")
        load_jobs_into_db()
    db.close()
    app.run(debug=True, host="0.0.0.0", port=5000)
