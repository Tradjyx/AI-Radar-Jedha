from rag import translate


def fake_ask(reponse, cout=0.00001):
    return lambda model, messages, max_tokens: (reponse, cout)


def test_traduction_normale(monkeypatch):
    monkeypatch.setattr(translate.llm, "ask", fake_ask('"Agents that repair themselves"\n'.strip()))
    assert translate.to_english("Des agents qui se réparent") == ("Agents that repair themselves", 0.00001)


def test_erreur_du_llm_on_garde_la_question(monkeypatch):
    def plante(model, messages, max_tokens):
        raise RuntimeError("OpenRouter ne répond pas")
    monkeypatch.setattr(translate.llm, "ask", plante)
    assert translate.to_english("Des agents") == ("Des agents", 0.0)


def test_reponse_trop_longue_on_garde_la_question(monkeypatch):
    monkeypatch.setattr(translate.llm, "ask", fake_ask("x" * 500))
    texte, _ = translate.to_english("Des agents")
    assert texte == "Des agents"


def test_reponse_sur_plusieurs_lignes_on_garde_la_question(monkeypatch):
    monkeypatch.setattr(translate.llm, "ask", fake_ask("Voici ma réponse :\nblabla"))
    texte, _ = translate.to_english("Des agents")
    assert texte == "Des agents"
