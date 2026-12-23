import pytest

from core.exceptions import TaxonomyError
from core.taxonomy import DEFAULT_TAXONOMY, Taxonomy


def test_default_taxonomy_lookup_and_counts():
    assert len(DEFAULT_TAXONOMY.leaves()) == 20
    assert "переводы/входящие/на_карту" in DEFAULT_TAXONOMY
    assert "переводы/несуществующий_путь" not in DEFAULT_TAXONOMY

    node = DEFAULT_TAXONOMY.find("переводы/исходящие/отменить")
    assert node.is_leaf
    assert node.name == "отменить"


def test_taxonomy_invalid_paths_and_empty_spec():
    with pytest.raises(TaxonomyError):
        DEFAULT_TAXONOMY.find("")

    with pytest.raises(TaxonomyError):
        DEFAULT_TAXONOMY.validate("баланс/лишний_уровень")

    with pytest.raises(TaxonomyError):
        Taxonomy({"пустая_ветка": {}})
