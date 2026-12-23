from core.pipeline import ClassificationPipeline
from core.language import LanguageDetector
from core.topic import TopicClassifier
from core.dataset import Dataset, Example, Language


def test_classification_pipeline():
    dataset = Dataset([
        Example("хочу узнать свой баланс", Language.RU, "баланс"),
        Example("как отключить услугу", Language.RU, "услуги/отключить"),
        Example("не могу войти в приложение", Language.RU, "приложение/не_открывается"),
        Example("покажите историю переводов", Language.RU, "переводы/входящие/на_карту"),
    ])

    pipeline = ClassificationPipeline(
        language_detector=LanguageDetector(),
        topic_classifier=TopicClassifier(),
    )

    pipeline.fit(dataset)

    result = pipeline.classify("хочу узнать свой баланс")

    assert result.text == "хочу узнать свой баланс"
    assert result.language.label == Language.RU
    assert result.topic.label == "баланс"