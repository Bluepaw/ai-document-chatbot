from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
passages = ["Python is a programming language.", "GitHub hosts code repositories.", "Pandas helps analyse tabular data."]
v = TfidfVectorizer()
X = v.fit_transform(passages)
query = input("Ask a question: ")
scores = cosine_similarity(v.transform([query]), X)[0]
print(passages[scores.argmax()] if scores.max() > 0 else "No matching passage")
# TODO: load documents from files and add cited answers.
