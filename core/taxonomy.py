"""Дерево тем обращений (паттерн Composite)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import override

from .exceptions import TaxonomyError

type TaxonomySpec = dict[str, TaxonomySpec | None]


class TopicNode(ABC):
    """Узел дерева тем."""

    def __init__(self, name: str, parent: InnerNode | None = None) -> None:
        self.name = name
        self.parent = parent

    @property
    def path(self) -> str:
        if self.parent is None or not self.parent.path:
            return self.name
        return f"{self.parent.path}/{self.name}"

    @property
    @abstractmethod
    def is_leaf(self) -> bool: ...

    @abstractmethod
    def walk(self) -> Iterator[TopicNode]:
        """Обход узла и всех его потомков (сначала сам узел)."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.path!r})"


class LeafNode(TopicNode):
    """Конечная подтема: дальше спускаться некуда."""

    @property
    @override
    def is_leaf(self) -> bool:
        return True

    @override
    def walk(self) -> Iterator[TopicNode]:
        yield self


class InnerNode(TopicNode):
    """Тема, у которой есть подтемы."""

    def __init__(self, name: str, parent: InnerNode | None = None) -> None:
        super().__init__(name, parent)
        self._children: dict[str, TopicNode] = {}

    @property
    @override
    def is_leaf(self) -> bool:
        return False

    def add_child(self, node: TopicNode) -> None:
        self._children[node.name] = node

    @property
    def children(self) -> list[TopicNode]:
        return list(self._children.values())

    @override
    def walk(self) -> Iterator[TopicNode]:
        yield self
        for child in self._children.values():
            yield from child.walk()

    def __getitem__(self, name: str) -> TopicNode:
        return self._children[name]

    def __contains__(self, name: object) -> bool:
        return name in self._children

    def __len__(self) -> int:
        return len(self._children)

    def __iter__(self) -> Iterator[TopicNode]:
        return iter(self._children.values())


class Taxonomy:
    """Дерево тем целиком, строится из вложенного словаря."""

    def __init__(self, spec: TaxonomySpec) -> None:
        self.root = InnerNode("")
        self._index: dict[str, TopicNode] = {}
        self._build(self.root, spec)

    def _build(self, parent: InnerNode, spec: TaxonomySpec) -> None:
        for name, sub in spec.items():
            if sub is None:
                leaf = LeafNode(name, parent)
                parent.add_child(leaf)
                self._index[leaf.path] = leaf
            else:
                if not sub:
                    raise TaxonomyError(f"узел {name!r} не может иметь пустой словарь подтем")
                node = InnerNode(name, parent)
                parent.add_child(node)
                self._index[node.path] = node
                self._build(node, sub)

    def find(self, path: str) -> TopicNode:
        """Возвращает узел по пути или бросает TaxonomyError."""
        if not path or path not in self._index:
            raise TaxonomyError(f"неизвестный путь темы: {path!r}")
        return self._index[path]

    def validate(self, path: str) -> None:
        """Допустимы и полные пути до листа, и «обрывающиеся» на теме без подтемы."""
        self.find(path)

    def leaves(self) -> list[LeafNode]:
        return [n for n in self.root.walk() if isinstance(n, LeafNode)]

    def inner_nodes(self) -> list[InnerNode]:
        """Все темы, у которых есть подтемы (включая корень)."""
        return [n for n in self.root.walk() if isinstance(n, InnerNode)]

    def __contains__(self, path: object) -> bool:
        return isinstance(path, str) and path in self._index

    def __len__(self) -> int:
        """Число узлов без корня."""
        return len(self._index)


DEFAULT_SPEC: TaxonomySpec = {
    "запись_в_отделение": None,
    "баланс": None,
    "приложение": {
        "не_открывается": None,
        "не_приходит_код": None,
        "зависает": None,
    },
    "переводы": {
        "входящие": {"на_карту": None, "золотая_корона": None},
        "исходящие": {"на_карту": None, "золотая_корона": None, "отменить": None},
    },
    "услуги": {"проверить": None, "отключить": None, "подключить": None},
    "новый_продукт": {"вклад": None, "карта": None, "кредит": None},
    "карты": {"привязать": None, "украденная_или_потерянная": None},
    "отделение": {"жалоба": None, "контакты": None},
}

DEFAULT_TAXONOMY = Taxonomy(DEFAULT_SPEC)
