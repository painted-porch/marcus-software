"""
Unit tests for Hybrid Dependency Inferer

Tests the combination of pattern-based and AI-powered dependency inference
with configurable thresholds.
"""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock

import pytest

from marcus_software.planner.dependency_inferer_hybrid import (
    HybridDependencyInferer,
)
from marcus_software.planner.hybrid_inference_config import HybridInferenceConfig
from marcus_software.planner.models import Priority, Task, TaskStatus

pytestmark = pytest.mark.unit


class TestHybridDependencyInferer:
    """Test suite for hybrid dependency inference"""

    @pytest.fixture
    def mock_ai_engine(self):
        """Create mock AI engine"""
        engine = Mock()
        engine._call_claude = AsyncMock()
        return engine

    @pytest.fixture
    def test_tasks(self):
        """Create test tasks"""
        return [
            Task(
                id="1",
                name="Design User Authentication",
                description="Design auth system architecture",
                status=TaskStatus.TODO,
                priority=Priority.HIGH,
                assigned_to=None,
                created_at=datetime.now(timezone.utc),
                updated_at=datetime.now(timezone.utc),
                due_date=None,
                estimated_hours=4.0,
                labels=["design", "auth"],
                dependencies=[],
            ),
            Task(
                id="2",
                name="Implement User Login",
                description="Build login functionality",
                status=TaskStatus.TODO,
                priority=Priority.HIGH,
                assigned_to=None,
                created_at=datetime.now(timezone.utc),
                updated_at=datetime.now(timezone.utc),
                due_date=None,
                estimated_hours=8.0,
                labels=["backend", "auth"],
                dependencies=[],
            ),
            Task(
                id="3",
                name="Test Authentication Flow",
                description="Test login and auth",
                status=TaskStatus.TODO,
                priority=Priority.MEDIUM,
                assigned_to=None,
                created_at=datetime.now(timezone.utc),
                updated_at=datetime.now(timezone.utc),
                due_date=None,
                estimated_hours=4.0,
                labels=["test", "auth"],
                dependencies=[],
            ),
            Task(
                id="4",
                name="Deploy to Production",
                description="Deploy auth service",
                status=TaskStatus.TODO,
                priority=Priority.HIGH,
                assigned_to=None,
                created_at=datetime.now(timezone.utc),
                updated_at=datetime.now(timezone.utc),
                due_date=None,
                estimated_hours=2.0,
                labels=["deploy", "production"],
                dependencies=[],
            ),
        ]

    @pytest.mark.asyncio
    async def test_pattern_only_mode(self, test_tasks):
        """Test inference with AI disabled"""
        config = HybridInferenceConfig()
        inferer = HybridDependencyInferer(config)

        # Should use only patterns
        graph = await inferer.infer_dependencies(test_tasks)

        # Check expected dependencies
        assert "1" in graph.adjacency_list  # Design has dependents
        assert "2" in graph.adjacency_list["1"]  # Implement depends on Design
        assert "2" in graph.adjacency_list  # Implement has dependents
        assert "3" in graph.adjacency_list["2"]  # Test depends on Implement
        assert "3" in graph.adjacency_list  # Test has dependents
        assert "4" in graph.adjacency_list["3"]  # Deploy depends on Test

    def test_config_validation(self):
        """Test configuration validation"""
        # Invalid threshold
        with pytest.raises(ValueError):
            config = HybridInferenceConfig(pattern_confidence_threshold=1.5)
            config.validate()

    def _task_defaults(self):
        """Default task fields for testing"""
        return {
            "description": "",
            "status": TaskStatus.TODO,
            "priority": Priority.MEDIUM,
            "assigned_to": None,
            "created_at": datetime.now(timezone.utc),
            "updated_at": datetime.now(timezone.utc),
            "due_date": None,
            "estimated_hours": 4.0,
            "labels": [],
            "dependencies": [],
        }
