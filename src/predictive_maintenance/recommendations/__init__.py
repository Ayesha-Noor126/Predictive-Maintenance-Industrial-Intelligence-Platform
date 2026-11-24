"""Phase 7: Maintenance Recommendation System.

Provides rule-based and Bedrock Knowledge Base-backed maintenance recommendations
for predicted failure events. Import the service directly:

    from predictive_maintenance.recommendations import RecommendationService
"""

from predictive_maintenance.recommendations.recommendation_service import RecommendationService

__all__ = ["RecommendationService"]
