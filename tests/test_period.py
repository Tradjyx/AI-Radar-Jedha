import pytest

from rag.period import find_period, remove_period


@pytest.mark.parametrize("question, attendu", [
    ("Quoi de neuf la semaine dernière ?", (7, 14)),
    ("Les articles sur les agents la semaine passée", (7, 14)),
    ("Qu'est-ce qui est sorti cette semaine ?", (0, 7)),
    ("Des nouveautés ces derniers jours ?", (0, 7)),
    ("Articles sur le RAG il y a 3 semaines", (18, 24)),
    ("Un papier il y a deux semaines", (11, 17)),
    ("il y a 5 jours", (4, 6)),
    ("Il y a un mois", (15, 45)),
    ("Depuis 2 semaines, quoi de neuf ?", (0, 14)),
    ("Les 5 derniers jours", (0, 5)),
    ("Le mois dernier", (30, 60)),
    ("Ce mois-ci", (0, 30)),
    ("Aujourd'hui", (0, 1)),
    ("Hier", (0, 2)),
])
def test_periode_trouvee(question, attendu):
    assert find_period(question) == attendu


@pytest.mark.parametrize("question", [
    "Comment donner une mémoire à long terme à un agent ?",
    "Qu'est-ce qu'il y a de nouveau sur la VAD ?",
    "Des articles sur la détection de voix",
    "",
])
def test_pas_de_periode(question):
    assert find_period(question) is None


@pytest.mark.parametrize("question, attendu", [
    ("Quoi de neuf la semaine dernière ?", "Quoi de neuf?"),
    ("Articles sur le RAG il y a 3 semaines", "Articles sur le RAG"),
    ("Depuis 2 semaines, quoi de neuf ?", "quoi de neuf?"),
    ("Les articles du mois dernier sur la VAD", "Les articles sur la VAD"),
    ("Quoi de neuf aujourd'hui sur le RAG", "Quoi de neuf sur le RAG"),
    ("Articles de la Semaine Dernière sur le RAG", "Articles sur le RAG"),
    ("Des agents ?", "Des agents ?"),
    ("La semaine dernière", "La semaine dernière"),
])
def test_remove_period(question, attendu):
    assert remove_period(question) == attendu
