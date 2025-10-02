from app import load_jobs_into_db, REAL_JOBS_JSON

if __name__ == "__main__":
    load_jobs_into_db(REAL_JOBS_JSON)
