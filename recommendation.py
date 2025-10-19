# Sample recommendation algorithm using scikit-learn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class InternshipRecommender:
    def __init__(self, internships):
        self.vectorizer = TfidfVectorizer()
        self.internships = internships
        self.internship_vectors = self.vectorizer.fit_transform(internships)

    def recommend(self, student_skills, top_n=5):
        student_vec = self.vectorizer.transform([student_skills])
        similarities = cosine_similarity(student_vec, self.internship_vectors).flatten()
        recommended_indices = similarities.argsort()[-top_n:][::-1]
        return [self.internships[i] for i in recommended_indices]

# Example usage
if __name__ == '__main__':
    internships = ["Python Developer internship", "Web Development internship", "Data Science internship", "AI research intern", "Frontend Developer internship"]
    recommender = InternshipRecommender(internships)
    skills = "Python, Web development, Machine Learning"
    recommendations = recommender.recommend(skills)
    print(recommendations)
