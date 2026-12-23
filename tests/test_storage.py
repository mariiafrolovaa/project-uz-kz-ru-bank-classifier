import pytest

from core.exceptions import ModelStorageError
from core.language import LanguageDetector
from core.model_storage import ModelStorage
from core.topic import TopicClassifier


def test_model_storage_errors(tmp_path):
    missing = tmp_path / "missing.pkl"
    with pytest.raises(ModelStorageError):
        ModelStorage.load(missing)

    topic_path = tmp_path / "topic.pkl"
    ModelStorage.save(TopicClassifier(), topic_path)

    with pytest.raises(ModelStorageError):
        ModelStorage.load(topic_path, expected_type=LanguageDetector)
