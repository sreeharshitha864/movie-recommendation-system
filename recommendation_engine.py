#!/usr/bin/env python3
"""
Movie Recommendation System using Collaborative Filtering
Implements user-based and item-based collaborative filtering
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class MovieRecommender:
    """Collaborative Filtering Movie Recommender System"""
    
    def __init__(self, method='user_based'):
        """
        Initialize the recommender
        method: 'user_based' or 'item_based'
        """
        self.method = method
        self.ratings_matrix = None
        self.similarity_matrix = None
        
    def fit(self, ratings_matrix):
        """Train the model on ratings matrix"""
        self.ratings_matrix = ratings_matrix
        
        if self.method == 'user_based':
            # Calculate user-user similarity
            self.similarity_matrix = cosine_similarity(self.ratings_matrix)
        else:
            # Calculate item-item similarity
            self.similarity_matrix = cosine_similarity(self.ratings_matrix.T)
            
    def predict(self, user_id, num_recommendations=5):
        """Get movie recommendations for a user"""
        if self.method == 'user_based':
            return self._user_based_recommend(user_id, num_recommendations)
        else:
            return self._item_based_recommend(user_id, num_recommendations)
    
    def _user_based_recommend(self, user_id, num_recommendations):
        """User-based collaborative filtering"""
        # Get similar users
        similarities = self.similarity_matrix[user_id]
        similar_users = np.argsort(similarities)[-num_recommendations-1:-1]
        
        # Get movies rated by similar users
        recommendations = np.zeros(self.ratings_matrix.shape[1])
        for sim_user in similar_users:
            recommendations += self.ratings_matrix[sim_user]
        
        return np.argsort(recommendations)[-num_recommendations:]
    
    def _item_based_recommend(self, user_id, num_recommendations):
        """Item-based collaborative filtering"""
        user_ratings = self.ratings_matrix[user_id]
        rated_items = np.where(user_ratings > 0)[0]
        
        recommendations = {}
        for rated_item in rated_items:
            similar_items = self.similarity_matrix[rated_item]
            for item_idx, similarity in enumerate(similar_items):
                if user_ratings[item_idx] == 0 and similarity > 0:
                    recommendations[item_idx] = recommendations.get(item_idx, 0) + similarity
        
        sorted_recs = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
        return [item[0] for item in sorted_recs[:num_recommendations]]
    
    def evaluate(self, test_ratings):
        """Evaluate recommender performance"""
        correct_predictions = 0
        total_predictions = 0
        
        for user_id in range(len(test_ratings)):
            recommendations = self.predict(user_id, num_recommendations=5)
            user_liked = np.where(test_ratings[user_id] > 3)[0]
            
            for rec in recommendations:
                if rec in user_liked:
                    correct_predictions += 1
                total_predictions += 1
        
        accuracy = correct_predictions / max(total_predictions, 1)
        return {'accuracy': accuracy, 'precision': accuracy}

if __name__ == '__main__':
    print("Movie Recommendation System - Collaborative Filtering")
    print("This module provides user-based and item-based recommendations")
    print("Usage: from recommendation_engine import MovieRecommender")
