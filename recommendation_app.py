"""
Movie Recommendation System
============================

A comprehensive recommendation system using:
1. Collaborative Filtering (User-based & Item-based)
2. Matrix Factorization (SVD)
3. Evaluation metrics and visualization

Author: Data Science Team
Date: July 26, 2025
"""

import pandas as pd
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Try to import matplotlib with fallback
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    MATPLOTLIB_AVAILABLE = True
except:
    print("⚠️  Matplotlib not available, visualizations will be skipped")
    MATPLOTLIB_AVAILABLE = False
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class MovieRecommendationSystem:
    """Complete Movie Recommendation System with multiple algorithms"""
    
    def __init__(self):
        self.movies_df = None
        self.users_df = None
        self.ratings_df = None
        self.user_item_matrix = None
        self.train_matrix = None
        self.test_data = None
        
        # Models
        self.user_cf = None
        self.item_cf = None
        self.mf_model = None
        
    def create_sample_data(self):
        """Create comprehensive sample movie dataset"""
        print("🎬 Creating sample movie dataset...")
        
        # Movie data
        movies = {
            'movie_id': range(1, 51),
            'title': [
                'The Shawshank Redemption', 'The Godfather', 'The Dark Knight', 'Pulp Fiction',
                'Forrest Gump', 'Inception', 'The Matrix', 'Goodfellas', 'The Silence of the Lambs',
                'Saving Private Ryan', 'Schindler\'s List', 'The Terminator', 'Aliens', 'Blade Runner',
                'Casablanca', 'Citizen Kane', 'Psycho', 'Vertigo', 'Singin\' in the Rain',
                'Gone with the Wind', 'Lawrence of Arabia', 'The Wizard of Oz', 'Sunset Boulevard',
                'On the Waterfront', 'Some Like It Hot', 'Apocalypse Now', 'The Maltese Falcon',
                'Raging Bull', 'E.T. the Extra-Terrestrial', 'Dr. Strangelove', 'Bonnie and Clyde',
                'The Graduate', 'The Treasure of the Sierra Madre', 'Annie Hall', 'The Godfather Part II',
                'High Noon', 'To Kill a Mockingbird', 'It Happened One Night', 'Midnight Cowboy',
                'The Best Years of Our Lives', 'Double Indemnity', 'Doctor Zhivago', 'North by Northwest',
                'West Side Story', 'Rear Window', 'King Kong', 'The Birth of a Nation', 'A Streetcar Named Desire',
                'A Clockwork Orange', 'Taxi Driver'
            ],
            'genre': [
                'Drama', 'Crime', 'Action', 'Crime', 'Drama', 'Sci-Fi', 'Sci-Fi', 'Crime',
                'Thriller', 'War', 'Drama', 'Sci-Fi', 'Sci-Fi', 'Sci-Fi', 'Romance',
                'Drama', 'Thriller', 'Thriller', 'Musical', 'Romance', 'Adventure',
                'Adventure', 'Drama', 'Drama', 'Comedy', 'War', 'Crime', 'Drama',
                'Sci-Fi', 'Comedy', 'Crime', 'Drama', 'Adventure', 'Comedy', 'Crime',
                'Western', 'Drama', 'Romance', 'Drama', 'Drama', 'Crime', 'Romance',
                'Thriller', 'Musical', 'Thriller', 'Adventure', 'Drama', 'Drama',
                'Sci-Fi', 'Crime'
            ],
            'year': [
                1994, 1972, 2008, 1994, 1994, 2010, 1999, 1990, 1991, 1998, 1993,
                1984, 1986, 1982, 1942, 1941, 1960, 1958, 1952, 1939, 1962, 1939,
                1950, 1954, 1959, 1979, 1941, 1980, 1982, 1964, 1967, 1967, 1948,
                1977, 1974, 1952, 1962, 1934, 1969, 1946, 1944, 1965, 1959, 1961,
                1954, 1933, 1915, 1951, 1971, 1976
            ]
        }
        
        self.movies_df = pd.DataFrame(movies)
        
        # User data
        num_users = 1000
        self.users_df = pd.DataFrame({
            'user_id': range(1, num_users + 1),
            'age': np.random.randint(18, 65, num_users),
            'gender': np.random.choice(['M', 'F'], num_users)
        })
        
        # Generate ratings with patterns
        ratings_data = []
        np.random.seed(42)
        
        for user_id in range(1, num_users + 1):
            num_ratings = np.random.randint(10, 31)
            rated_movies = np.random.choice(self.movies_df['movie_id'].values, num_ratings, replace=False)
            
            for movie_id in rated_movies:
                movie_genre = self.movies_df[self.movies_df['movie_id'] == movie_id]['genre'].iloc[0]
                
                base_rating = np.random.normal(3.5, 1)
                
                # Add preferences
                if user_id % 5 == 0 and movie_genre == 'Sci-Fi':
                    base_rating += 0.5
                elif user_id % 7 == 0 and movie_genre == 'Drama':
                    base_rating += 0.3
                elif user_id % 3 == 0 and movie_genre == 'Action':
                    base_rating += 0.4
                
                rating = max(1, min(5, round(base_rating, 1)))
                
                ratings_data.append({
                    'user_id': user_id,
                    'movie_id': movie_id,
                    'rating': rating
                })
        
        self.ratings_df = pd.DataFrame(ratings_data)
        
        print(f"✅ Dataset created: {len(self.movies_df)} movies, {len(self.users_df)} users, {len(self.ratings_df)} ratings")
        return self.movies_df, self.users_df, self.ratings_df
    
    def prepare_data(self):
        """Prepare data for training"""
        print("📊 Preparing data for training...")
        
        # Split data
        self.train_data, self.test_data = train_test_split(self.ratings_df, test_size=0.2, random_state=42)
        
        # Create matrices
        self.user_item_matrix = self.ratings_df.pivot_table(
            index='user_id', columns='movie_id', values='rating'
        ).fillna(0)
        
        self.train_matrix = self.train_data.pivot_table(
            index='user_id', columns='movie_id', values='rating'
        ).fillna(0)
        
        print(f"✅ Data prepared: {self.user_item_matrix.shape} matrix, {len(self.train_data)} train, {len(self.test_data)} test")
    
    def train_collaborative_filtering(self):
        """Train collaborative filtering models"""
        print("🤝 Training Collaborative Filtering models...")
        
        # User-based CF
        self.user_cf = UserBasedCF(self.train_matrix)
        self.user_cf.compute_user_similarity()
        
        # Item-based CF
        self.item_cf = ItemBasedCF(self.train_matrix)
        self.item_cf.compute_item_similarity()
        
        print("✅ Collaborative Filtering models trained!")
    
    def train_matrix_factorization(self, n_factors=20):
        """Train matrix factorization model"""
        print("🔢 Training Matrix Factorization model...")
        
        self.mf_model = MatrixFactorization(self.train_matrix, n_factors)
        self.mf_model.fit_svd()
        
        print("✅ Matrix Factorization model trained!")
    
    def evaluate_models(self):
        """Evaluate all models"""
        print("📊 Evaluating models...")
        
        models = {
            'User-based CF': self.user_cf,
            'Item-based CF': self.item_cf,
            'Matrix Factorization': self.mf_model
        }
        
        results = []
        
        for name, model in models.items():
            result = self._evaluate_model(model, name)
            results.append(result)
        
        results_df = pd.DataFrame(results)
        print("\n📈 Model Evaluation Results:")
        print(results_df)
        
        return results_df
    
    def _evaluate_model(self, model, model_name):
        """Evaluate a single model"""
        predictions = []
        actuals = []
        
        for _, row in self.test_data.head(100).iterrows():
            try:
                pred = model.predict_rating(row['user_id'], row['movie_id'])
                predictions.append(pred)
                actuals.append(row['rating'])
            except:
                predictions.append(3.0)
                actuals.append(row['rating'])
        
        rmse = np.sqrt(mean_squared_error(actuals, predictions))
        mae = mean_absolute_error(actuals, predictions)
        
        return {
            'Model': model_name,
            'RMSE': rmse,
            'MAE': mae
        }
    
    def get_recommendations(self, user_id, model='mf', n_recommendations=10):
        """Get recommendations for a user"""
        model_map = {
            'user_cf': self.user_cf,
            'item_cf': self.item_cf,
            'mf': self.mf_model
        }
        
        selected_model = model_map[model]
        recommendations = selected_model.recommend_movies(user_id, n_recommendations)
        
        # Add movie details
        rec_details = []
        for movie_id, pred_rating in recommendations:
            movie_info = self.movies_df[self.movies_df['movie_id'] == movie_id].iloc[0]
            rec_details.append({
                'movie_id': movie_id,
                'title': movie_info['title'],
                'genre': movie_info['genre'],
                'year': movie_info['year'],
                'predicted_rating': pred_rating
            })
        
        return rec_details
    
    def visualize_results(self):
        """Create visualizations"""
        if not MATPLOTLIB_AVAILABLE:
            print("⚠️  Matplotlib not available - showing text-based statistics instead:")
            print("\n📊 Dataset Statistics:")
            print(f"Rating distribution:\n{self.ratings_df['rating'].value_counts().sort_index()}")
            print(f"\nAverage ratings per user: {self.ratings_df.groupby('user_id').size().mean():.2f}")
            print(f"Average ratings per movie: {self.ratings_df.groupby('movie_id').size().mean():.2f}")
            print(f"Genre distribution:\n{self.movies_df['genre'].value_counts()}")
            return
            
        print("📊 Creating visualizations...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Rating distribution
        axes[0, 0].hist(self.ratings_df['rating'], bins=20, edgecolor='black', alpha=0.7)
        axes[0, 0].set_title('Distribution of Ratings')
        axes[0, 0].set_xlabel('Rating')
        axes[0, 0].set_ylabel('Frequency')
        
        # Ratings per user
        user_counts = self.ratings_df.groupby('user_id').size()
        axes[0, 1].hist(user_counts, bins=20, edgecolor='black', alpha=0.7, color='orange')
        axes[0, 1].set_title('Ratings per User')
        axes[0, 1].set_xlabel('Number of Ratings')
        axes[0, 1].set_ylabel('Number of Users')
        
        # Ratings per movie
        movie_counts = self.ratings_df.groupby('movie_id').size()
        axes[1, 0].hist(movie_counts, bins=20, edgecolor='black', alpha=0.7, color='green')
        axes[1, 0].set_title('Ratings per Movie')
        axes[1, 0].set_xlabel('Number of Ratings')
        axes[1, 0].set_ylabel('Number of Movies')
        
        # Genre distribution
        genre_counts = self.movies_df['genre'].value_counts()
        axes[1, 1].bar(range(len(genre_counts)), genre_counts.values, color='purple', alpha=0.7)
        axes[1, 1].set_title('Movies by Genre')
        axes[1, 1].set_xlabel('Genre')
        axes[1, 1].set_ylabel('Number of Movies')
        axes[1, 1].set_xticks(range(len(genre_counts)))
        axes[1, 1].set_xticklabels(genre_counts.index, rotation=45)
        
        plt.tight_layout()
        plt.show()
        
        print("✅ Visualizations created!")
    
    def demo_recommendations(self):
        """Demo recommendations for sample users"""
        print("\n🎬 MOVIE RECOMMENDATION DEMO")
        print("=" * 50)
        
        sample_users = [1, 42, 100]
        
        for user_id in sample_users:
            print(f"\n👤 User {user_id} Recommendations:")
            print("-" * 30)
            
            # Show user's previous ratings
            user_ratings = self.ratings_df[self.ratings_df['user_id'] == user_id].merge(self.movies_df, on='movie_id')
            print("Previous ratings:")
            for _, row in user_ratings.head(3).iterrows():
                print(f"  • {row['title']}: {row['rating']}/5")
            
            # Get recommendations
            try:
                recommendations = self.get_recommendations(user_id, 'mf', 5)
                print("\nRecommendations:")
                for i, rec in enumerate(recommendations, 1):
                    print(f"  {i}. {rec['title']} ({rec['year']}) - {rec['genre']}")
                    print(f"     Predicted rating: {rec['predicted_rating']:.2f}/5")
            except Exception as e:
                print(f"Error generating recommendations: {str(e)}")


class UserBasedCF:
    """User-Based Collaborative Filtering"""
    
    def __init__(self, user_item_matrix):
        self.user_item_matrix = user_item_matrix
        self.user_similarity = None
    
    def compute_user_similarity(self):
        """Compute user similarity matrix"""
        matrix_nan = self.user_item_matrix.replace(0, np.nan)
        self.user_similarity = matrix_nan.T.corr(method='pearson').fillna(0)
        return self.user_similarity
    
    def predict_rating(self, user_id, movie_id, k=10):
        """Predict rating for user-movie pair"""
        if self.user_similarity is None:
            self.compute_user_similarity()
        
        if user_id not in self.user_item_matrix.index or movie_id not in self.user_item_matrix.columns:
            return 3.0
        
        similar_users = self.user_similarity[user_id].sort_values(ascending=False)[1:k+1]
        
        numerator = 0
        denominator = 0
        
        for sim_user_id, similarity in similar_users.items():
            if sim_user_id in self.user_item_matrix.index:
                if self.user_item_matrix.loc[sim_user_id, movie_id] > 0:
                    numerator += similarity * self.user_item_matrix.loc[sim_user_id, movie_id]
                    denominator += abs(similarity)
        
        if denominator == 0:
            return self.user_item_matrix.mean().mean()
        
        return numerator / denominator
    
    def recommend_movies(self, user_id, n_recommendations=10):
        """Recommend movies for a user"""
        if user_id not in self.user_item_matrix.index:
            return []
        
        user_ratings = self.user_item_matrix.loc[user_id]
        unrated_movies = user_ratings[user_ratings == 0].index
        
        predictions = []
        for movie_id in unrated_movies:
            pred_rating = self.predict_rating(user_id, movie_id)
            predictions.append((movie_id, pred_rating))
        
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n_recommendations]


class ItemBasedCF:
    """Item-Based Collaborative Filtering"""
    
    def __init__(self, user_item_matrix):
        self.user_item_matrix = user_item_matrix
        self.item_similarity = None
    
    def compute_item_similarity(self):
        """Compute item similarity matrix"""
        matrix_nan = self.user_item_matrix.replace(0, np.nan)
        self.item_similarity = matrix_nan.corr(method='pearson').fillna(0)
        return self.item_similarity
    
    def predict_rating(self, user_id, movie_id, k=10):
        """Predict rating for user-movie pair"""
        if self.item_similarity is None:
            self.compute_item_similarity()
        
        if user_id not in self.user_item_matrix.index or movie_id not in self.user_item_matrix.columns:
            return 3.0
        
        user_ratings = self.user_item_matrix.loc[user_id]
        rated_movies = user_ratings[user_ratings > 0].index
        
        if movie_id not in self.item_similarity.columns:
            return self.user_item_matrix.mean().mean()
        
        similar_items = self.item_similarity[movie_id].loc[rated_movies].sort_values(ascending=False)[:k]
        
        numerator = 0
        denominator = 0
        
        for similar_movie_id, similarity in similar_items.items():
            if similarity > 0:
                numerator += similarity * self.user_item_matrix.loc[user_id, similar_movie_id]
                denominator += abs(similarity)
        
        if denominator == 0:
            return self.user_item_matrix.mean().mean()
        
        return numerator / denominator
    
    def recommend_movies(self, user_id, n_recommendations=10):
        """Recommend movies for a user"""
        if user_id not in self.user_item_matrix.index:
            return []
        
        user_ratings = self.user_item_matrix.loc[user_id]
        unrated_movies = user_ratings[user_ratings == 0].index
        
        predictions = []
        for movie_id in unrated_movies:
            pred_rating = self.predict_rating(user_id, movie_id)
            predictions.append((movie_id, pred_rating))
        
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n_recommendations]


class MatrixFactorization:
    """Matrix Factorization using SVD"""
    
    def __init__(self, user_item_matrix, n_factors=50):
        self.user_item_matrix = user_item_matrix
        self.n_factors = n_factors
        self.user_factors = None
        self.item_factors = None
        self.sigma = None
    
    def fit_svd(self):
        """Fit SVD model"""
        matrix_sparse = sparse.csr_matrix(self.user_item_matrix.values)
        U, sigma, Vt = svds(matrix_sparse, k=self.n_factors)
        
        self.user_factors = U
        self.sigma = np.diag(sigma)
        self.item_factors = Vt
    
    def predict_rating(self, user_id, movie_id):
        """Predict rating for user-movie pair"""
        if self.user_factors is None:
            self.fit_svd()
        
        try:
            user_idx = self.user_item_matrix.index.get_loc(user_id)
            movie_idx = self.user_item_matrix.columns.get_loc(movie_id)
            
            prediction = np.dot(
                np.dot(self.user_factors[user_idx, :], self.sigma),
                self.item_factors[:, movie_idx]
            )
            
            return max(1, min(5, prediction))
        except:
            return 3.0
    
    def recommend_movies(self, user_id, n_recommendations=10):
        """Recommend movies for a user"""
        if user_id not in self.user_item_matrix.index:
            return []
        
        # Get all predictions for the user
        predictions = []
        user_ratings = self.user_item_matrix.loc[user_id]
        unrated_movies = user_ratings[user_ratings == 0].index
        
        for movie_id in unrated_movies:
            pred_rating = self.predict_rating(user_id, movie_id)
            predictions.append((movie_id, pred_rating))
        
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n_recommendations]


def main():
    """Main function to run the recommendation system"""
    print("🎬 MOVIE RECOMMENDATION SYSTEM")
    print("=" * 50)
    print("Advanced Machine Learning Project")
    print("=" * 50)
    
    # Initialize system
    rec_system = MovieRecommendationSystem()
    
    # Create data
    rec_system.create_sample_data()
    
    # Prepare data
    rec_system.prepare_data()
    
    # Train models
    rec_system.train_collaborative_filtering()
    rec_system.train_matrix_factorization()
    
    # Evaluate models
    results = rec_system.evaluate_models()
    
    # Create visualizations
    rec_system.visualize_results()
    
    # Demo recommendations
    rec_system.demo_recommendations()
    
    print("\n✅ RECOMMENDATION SYSTEM COMPLETED SUCCESSFULLY!")
    print("🏆 All techniques implemented:")
    print("  • User-based Collaborative Filtering")
    print("  • Item-based Collaborative Filtering") 
    print("  • Matrix Factorization (SVD)")
    print("  • Comprehensive evaluation metrics")
    print("  • Interactive demonstration")
    
    return rec_system


if __name__ == "__main__":
    recommendation_system = main()
