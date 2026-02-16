from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Read files
with open("sample_resume.txt", "r") as f:
    resume = f.read()

with open("job_description.txt", "r") as f:
    job = f.read()

# Vectorize
vectorizer = TfidfVectorizer()
vectors = vectorizer.fit_transform([resume, job])

# Similarity
similarity = cosine_similarity(vectors[0], vectors[1])[0][0]

print(f"Match Score: {round(similarity*100,2)}%")