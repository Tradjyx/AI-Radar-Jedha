"""Interface AI Radar (Streamlit).

Lancement, depuis la racine du projet :
    streamlit run app/streamlit_app.py

Lecture seule : l'app lit la table articles (Neon) et n'écrit rien.
Le panneau « Demander au radar » envoie la question à l'API (POST /chat, voir rag/answer.py).
"""
import html
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # imports core/, processing/

from app.auth import (MIN_PASSWORD, SESSION_DAYS, AuthError, authenticate,  # noqa: E402
                      create_session, create_user, end_session, save_interests,
                      user_from_session)
from app.data import (ApiError, ask_radar, click_url, filter_articles,  # noqa: E402
                      load_articles, load_for_you, load_stats, load_votes, send_vote)
from processing.themes import OTHER, THEMES  # noqa: E402

st.set_page_config(page_title="AI Radar", page_icon="📡", layout="wide")

PAGE_SIZE = 20
PERIODS = {"7 derniers jours": 7, "30 derniers jours": 30, "Tout": None}
MONTHS = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.",
          "nov.", "déc."]
SOURCE_LABELS = {"arxiv": "arXiv", "huggingface": "Hugging Face"}
# Le chat cherche dans tout le corpus : des questions qui trouvent au moins 3 articles
SUGGESTIONS = ["Comment donner une mémoire à long terme à un agent ?",
               "Les juges LLM sont-ils fiables pour évaluer des modèles ?",
               "Comment accélérer la génération de vidéo ?"]

# --- Ambiances (palettes de couleurs) ------------------------------------------------------
# Chaque ambiance remplit les variables CSS utilisées par le style plus bas.
# glow / hover : effets lumineux ("none" pour les couper). themes : une couleur par thème.
PALETTES = {
    "Électrique": {
        "bg": "#060a13", "panel": "rgba(14,22,38,.78)", "field": "rgba(10,16,30,.85)",
        "line": "rgba(56,189,248,.16)", "line-strong": "rgba(56,189,248,.45)",
        "accent": "#38bdf8", "accent2": "#22d3ee", "accent3": "#6366f1",
        "title": "#f4f8ff", "text": "#e6edf7", "body": "#a9b6cc", "muted": "#8b9ab3", "dim": "#5b6a82",
        "halo1": "rgba(56,189,248,.16)", "halo2": "rgba(99,102,241,.14)", "grid": "rgba(56,189,248,.045)",
        "ask-bg": "#070c18", "live": "#34d399", "name-end": "#22d3ee",
        "glow": "0 0 18px rgba(34,211,238,.5)", "hover": "0 18px 40px -24px var(--c)",
        "themes": ["#38bdf8", "#60a5fa", "#22d3ee", "#a78bfa", "#818cf8",
                   "#f472b6", "#34d399", "#2dd4bf", "#93c5fd", "#c084fc"],
    },
    "Néon doux": {
        "bg": "#080d18", "panel": "rgba(17,25,41,.8)", "field": "rgba(13,20,34,.88)",
        "line": "rgba(96,165,220,.15)", "line-strong": "rgba(96,165,220,.38)",
        "accent": "#5fa8e3", "accent2": "#56bfd4", "accent3": "#7c83d9",
        "title": "#eef3fa", "text": "#e1e8f2", "body": "#a5b1c4", "muted": "#8794a9", "dim": "#5f6b80",
        "halo1": "rgba(95,168,227,.09)", "halo2": "rgba(124,131,217,.07)", "grid": "rgba(95,168,227,.03)",
        "ask-bg": "#0b1120", "live": "#5cc79a", "name-end": "#7cc3e6",
        "glow": "none", "hover": "0 14px 32px -26px var(--c)",
        "themes": ["#5fa8e3", "#7b9fe0", "#56bfd4", "#9b8fe0", "#8b93e6",
                   "#e08fb8", "#5cc79a", "#4fbfb0", "#8fb8f0", "#b08fe6"],
    },
    "Ardoise": {
        "bg": "#0b0f17", "panel": "rgba(20,26,38,.82)", "field": "rgba(16,21,31,.9)",
        "line": "rgba(148,163,184,.13)", "line-strong": "rgba(148,178,214,.32)",
        "accent": "#8fb3e0", "accent2": "#9cc9d9", "accent3": "#8d93c9",
        "title": "#e8edf4", "text": "#dfe5ee", "body": "#a3acba", "muted": "#8a94a6", "dim": "#646e80",
        "halo1": "rgba(120,150,200,.07)", "halo2": "transparent", "grid": "rgba(148,163,184,.025)",
        "ask-bg": "#111723", "live": "#7fbf9f", "name-end": "#dfe5ee",
        "glow": "none", "hover": "none",
        "themes": ["#8fb3e0", "#9aa9d6", "#94c4d4", "#b3a6d6", "#a3a8d8",
                   "#d3a5be", "#9ccbb0", "#93c9c0", "#a9c2e0", "#bca6d8"],
    },
    "Graphite": {  # noir et blanc, un seul bleu pour les accents
        "bg": "#09090b", "panel": "rgba(24,24,27,.85)", "field": "rgba(18,18,21,.92)",
        "line": "rgba(255,255,255,.09)", "line-strong": "rgba(59,130,246,.55)",
        "accent": "#3b82f6", "accent2": "#60a5fa", "accent3": "#3b82f6",
        "title": "#fafafa", "text": "#f4f4f5", "body": "#a1a1aa", "muted": "#8b8b94", "dim": "#62626b",
        "halo1": "rgba(59,130,246,.06)", "halo2": "transparent", "grid": "rgba(255,255,255,.022)",
        "ask-bg": "#0f0f12", "live": "#22c55e", "name-end": "#fafafa",
        "glow": "none", "hover": "0 14px 32px -24px rgba(59,130,246,.45)",
        "themes": ["#60a5fa"] * 10,
    },
}
DEFAULT_PALETTE = "Électrique"
OTHER_COLOR = "#94a3b8"


def palette_css(name):
    pal = PALETTES[name]
    css_vars = "; ".join(f"--{k}: {v}" for k, v in pal.items() if k != "themes")
    return f"<style>:root {{ {css_vars}; }}</style>"


def theme_colors(name):
    return {**dict(zip(THEMES, PALETTES[name]["themes"])), OTHER: OTHER_COLOR}


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
  --mono: 'JetBrains Mono', ui-monospace, Menlo, monospace;
  --display: 'Space Grotesk', 'Inter', system-ui, sans-serif;
}
html, body, .stApp, .stMarkdown, input, button { font-family: 'Inter', system-ui, sans-serif; }

/* fond : grille de radar + halos */
.stApp {
  background:
    radial-gradient(900px 500px at 15% -10%, var(--halo1), transparent 60%),
    radial-gradient(700px 500px at 100% 0%, var(--halo2), transparent 60%),
    linear-gradient(var(--grid) 1px, transparent 1px) 0 0 / 44px 44px,
    linear-gradient(90deg, var(--grid) 1px, transparent 1px) 0 0 / 44px 44px,
    var(--bg);
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 3rem; max-width: 1420px; }

/* en-tête */
.radar-header { display: flex; flex-wrap: wrap; align-items: center; gap: 16px; padding: 18px 22px;
  margin-bottom: 16px; border: 1px solid var(--line); border-radius: 18px; background: var(--panel);
  backdrop-filter: blur(10px); box-shadow: 0 12px 40px -28px rgba(0,0,0,.6); }
.radar { position: relative; width: 46px; height: 46px; border-radius: 50%; flex: none; overflow: hidden;
  border: 1px solid var(--line-strong);
  background: repeating-radial-gradient(circle, transparent 0 7px, var(--line) 7px 8px); }
.radar::before { content: ""; position: absolute; inset: 0; border-radius: 50%;
  background: conic-gradient(from 0deg, color-mix(in srgb, var(--accent2) 70%, transparent), transparent 70deg);
  animation: sweep 3.2s linear infinite; }
.radar::after { content: ""; position: absolute; width: 6px; height: 6px; border-radius: 50%;
  top: 12px; left: 28px; background: var(--accent2); box-shadow: var(--glow); animation: blip 3.2s infinite; }
@keyframes sweep { to { transform: rotate(360deg); } }
@keyframes blip { 0%, 60%, 100% { opacity: .15; } 70% { opacity: 1; } }
.brand .name { font-family: var(--display); font-size: 1.6rem; font-weight: 700; letter-spacing: -.02em;
  line-height: 1; white-space: nowrap; color: transparent; -webkit-background-clip: text; background-clip: text;
  background-image: linear-gradient(90deg, var(--title) 30%, var(--name-end)); }
.brand .sub { font-family: var(--mono); font-size: .72rem; color: var(--muted); letter-spacing: .14em;
  text-transform: uppercase; margin-top: 6px; }
.live { margin-left: auto; font-family: var(--mono); font-size: .78rem; color: var(--muted);
  border: 1px solid var(--line); border-radius: 999px; padding: 6px 12px; white-space: nowrap; }
.live i { display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: var(--live);
  margin-right: 8px; animation: pulse 2s infinite; }
@keyframes pulse { 50% { opacity: .35; } }
@media (max-width: 640px) {
  .radar-header { padding: 14px 16px; gap: 12px; }
  .brand .sub { letter-spacing: .06em; }
  .live { margin-left: 0; width: 100%; text-align: center; }
  .feed-title { font-size: 1.7rem; }
}

/* champs Streamlit */
.stTextInput input, .stSelectbox div[data-baseweb="select"] > div {
  background: var(--field) !important; border-color: var(--line) !important; border-radius: 12px !important; }
.stTextInput input { font-family: var(--mono); font-size: .92rem; padding: 12px 14px; }
.stTextInput input:focus { box-shadow: 0 0 0 1px var(--line-strong) !important; }
[data-testid="stButtonGroup"] > div { flex-wrap: wrap; overflow: visible; row-gap: 8px; }
[data-testid="stButtonGroup"] button { max-width: 100%; height: auto; border-radius: 999px;
  background: var(--field); border-color: var(--line); font-family: var(--mono); font-size: .8rem; }
[data-testid="stButtonGroup"] button[kind$="Active"] { border-color: var(--accent); color: var(--accent); }
[data-testid="stButtonGroup"] button * { white-space: normal; text-align: left; }
.label { font-family: var(--mono); font-size: .7rem; letter-spacing: .16em; text-transform: uppercase;
  color: var(--dim); margin: 6px 0 8px; }

/* titre du fil */
.feed-title { font-family: var(--display); font-size: 2.1rem; font-weight: 700; letter-spacing: -.02em;
  color: var(--title); margin: 0; line-height: 1.1; }
.feed-title span { color: var(--accent2); }
.feed-sub { font-family: var(--mono); font-size: .78rem; color: var(--muted); margin: 8px 0 18px; }
.feed-sub b { color: var(--accent); font-weight: 600; }

/* cartes : toute la carte est un lien vers la source */
a.card, a.card:hover, a.card:visited { color: inherit !important; text-decoration: none !important; }
.card { display: block; position: relative; background: var(--panel); border: 1px solid var(--line);
  border-radius: 16px; padding: 18px 22px 16px 26px; margin-bottom: 14px; backdrop-filter: blur(8px);
  transition: border-color .2s, transform .2s, box-shadow .2s; overflow: hidden; }
.card::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px; background: var(--c); opacity: .85; }
a.card { cursor: pointer; }
a.card:hover { border-color: var(--line-strong); transform: translateY(-2px); box-shadow: var(--hover); }
a.card:focus-visible { outline: 2px solid var(--accent); outline-offset: 3px; }
.card .meta { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; font-family: var(--mono);
  font-size: .74rem; color: var(--muted); margin-bottom: 8px; }
.card .num { color: var(--c); font-weight: 600; }
.card .theme { color: var(--c); border: 1px solid color-mix(in srgb, var(--c) 45%, transparent);
  background: color-mix(in srgb, var(--c) 12%, transparent); border-radius: 999px; padding: 2px 10px; }
.card h3 { font-family: var(--display); font-size: 1.14rem; font-weight: 600; line-height: 1.35;
  color: var(--title); margin: 0 0 6px; padding: 0; transition: color .2s; }
a.card:hover h3 { color: var(--accent2); }
.card p { color: var(--body); font-size: .93rem; line-height: 1.6; margin: 0 0 12px; }
.card .cta { font-family: var(--mono); font-size: .8rem; color: var(--accent2); }
.card .match { margin-left: auto; color: var(--accent2); }
a.card:hover .cta { text-shadow: var(--glow); }

/* chiffres de collecte */
.stats { border: 1px solid var(--line); border-radius: 16px; background: var(--panel); padding: 14px 16px;
  display: grid; grid-template-columns: 1fr 1fr; gap: 16px 10px; }
.stats b { display: block; font-family: var(--mono); font-size: 1.55rem; font-weight: 600; color: var(--title); line-height: 1.1; }
.stats b.hot { color: var(--accent2); text-shadow: var(--glow); }
.stats span { font-size: .74rem; color: var(--muted); }

/* panneau « Demander au radar » */
.ask { position: relative; border-radius: 18px; padding: 1px;
  background: linear-gradient(140deg, var(--accent), var(--accent3) 45%, var(--line)); }
.ask > div { background: var(--ask-bg); border-radius: 17px; padding: 18px; }
.ask h4 { font-family: var(--display); color: var(--title); margin: 0; padding: 0; font-size: 1.2rem; }
.ask .soon { font-family: var(--mono); font-size: .72rem; color: var(--muted); margin: 6px 0 0; }
footer, #MainMenu { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=600, show_spinner="Chargement des articles…")
def cached_articles(days):
    return load_articles(days)


@st.cache_data(ttl=600)
def cached_stats():
    return load_stats()


# version : change à chaque 👍 / 👎, ce qui force le rechargement du fil et des votes
@st.cache_data(ttl=600, show_spinner="Calcul de votre fil…")
def cached_for_you(user_id, days, version):
    return load_for_you(user_id, days)


@st.cache_data(ttl=600)
def cached_votes(user_id, version):
    return load_votes(user_id)


def on_vote(user_id, article_id, vote):
    """Clic sur 👍 / 👎 (exécuté avant le rechargement de la page)."""
    try:
        current = send_vote(user_id, article_id, vote)
    except ApiError as err:
        st.session_state.vote_message = ("error", str(err))
        return
    st.session_state.profile_version = st.session_state.get("profile_version", 0) + 1
    st.session_state.vote_message = ("ok", {
        "like": "👍 Noté : plus d'articles comme celui-ci. Votre profil est mis à jour.",
        "dislike": "👎 Noté : cet article sort de votre fil. Votre profil est mis à jour.",
    }.get(current, "Vote retiré. Votre profil est mis à jour."))


def from_api(load, *args):
    """Appelle l'API ; si elle ne répond pas, affiche un message propre et arrête la page."""
    try:
        return load(*args)
    except ApiError as err:
        st.error(f"**Données indisponibles.** {err}")
        st.stop()


def fr_date(value):
    if value is None or str(value) == "NaT":
        return ""
    return f"{value.day} {MONTHS[value.month - 1]}"


def short_text(text, limit=320):
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + "…"


def source_label(row):
    label = SOURCE_LABELS.get(row["source"], row["source"])
    if row["source"] == "arxiv" and row["primary_category"]:
        label += f" · {row['primary_category']}"
    return label


def card(n, row, colors, user_id):
    """Carte d'article. Toute la carte est un lien vers la source (nouvel onglet), qui passe
    par l'API pour noter le clic. Dans « Pour vous », affiche la proximité avec le profil."""
    e = html.escape
    theme = row["theme"] or OTHER
    summary = row["summary"] or row["abstract"]
    tag, attrs, cta = "div", "", ""
    score = row.get("score")
    match = "" if score is None or pd.isna(score) else (
        f'<span class="match" title="Proximité avec votre profil">◎ {round(score * 100)} % pour vous</span>')
    if row["url"]:
        tag, cta = "a", '<span class="cta">Lire la source →</span>'
        attrs = f' href="{e(click_url(row["id"], user_id))}" target="_blank" rel="noopener noreferrer"'
    return f"""
<{tag} class="card"{attrs} style="--c:{colors.get(theme, OTHER_COLOR)}">
  <div class="meta"><span class="num">[{n:02d}]</span><span class="theme">{e(theme)}</span>
    <span>{e(source_label(row))}</span><span>· {fr_date(row["published_at"])}</span>{match}</div>
  <h3>{e(row["title"])}</h3>
  <p>{e(short_text(summary))}</p>
  {cta}
</{tag}>"""


def source_card(s, numbered=True):
    """Source (fiche, sinon début de l'abstract). Le <div> évite que Markdown la mette dans un <p> qui la coupe.
    numbered=False pour les articles non cités : leur numéro n'apparaît pas dans la réponse."""
    e = html.escape
    date = fr_date(datetime.fromisoformat(s["published_at"])) if s["published_at"] else ""
    num = f'<span class="num">[{s["n"]}]</span>' if numbered else ""
    return (f'<div><a class="card" href="{e(s["url"] or "")}" target="_blank" rel="noopener noreferrer" '
            f'style="--c:var(--accent)"><div class="meta">{num}'
            f'<span>{date}</span></div><h3>{e(s["title"])}</h3>'
            f'<p>{e(short_text(s["summary"] or s["abstract"], 160))}</p></a></div>')


def ago(ts):
    if ts is None:
        return "—"
    hours = int((datetime.now(timezone.utc) - ts).total_seconds() // 3600)
    return f"{hours} h" if hours < 48 else f"{hours // 24} j"


stats = from_api(cached_stats)

palette = st.query_params.get("ambiance", DEFAULT_PALETTE)
if palette not in PALETTES:
    palette = DEFAULT_PALETTE
st.markdown(palette_css(palette), unsafe_allow_html=True)
colors = theme_colors(palette)


def header(user=None):
    who = (f'<div class="live"><i></i>{html.escape(user["username"])}</div>' if user else
           f'<div class="live"><i></i>LIVE · collecte il y a {ago(stats["last_fetch"])}</div>')
    st.markdown(f"""
<div class="radar-header">
  <div class="radar"></div>
  <div class="brand"><div class="name">AI Radar</div><div class="sub">veille IA · arXiv · Hugging Face</div></div>
  {who}
</div>""", unsafe_allow_html=True)


# --- Se souvenir de moi : un cookie garde la session au rafraîchissement --------------------
# Streamlit oublie st.session_state à chaque rafraîchissement de la page. On garde donc un jeton
# dans un cookie du navigateur (app/auth.py) : au chargement, on le relit et on retrouve l'utilisateur.

COOKIE = "radar_session"


def write_cookie(token):
    """Pose (token) ou efface (None) le cookie. Streamlit ne sait que lire les cookies
    (st.context.cookies) : on les écrit avec un petit script, invisible (hauteur 0)."""
    max_age = SESSION_DAYS * 86400 if token else 0
    components.html(f"<script>parent.document.cookie = '{COOKIE}={token or ''}; path=/; "
                    f"max-age={max_age}; SameSite=Strict';</script>", height=0)


def log_in(user, remember):
    st.session_state.user = user
    if remember:
        token = create_session(user["id"])
        st.session_state.session_token = token
        st.session_state.cookie = token  # posé au prochain affichage (après st.rerun)


def log_out():
    for token in {st.session_state.get("session_token"), st.context.cookies.get(COOKIE)}:
        end_session(token)  # le jeton ne marche plus, même copié ailleurs
    st.session_state.clear()
    st.session_state.cookie = None


def restore_session():
    """Rafraîchissement de la page : on retrouve l'utilisateur grâce au cookie, s'il est valide."""
    token = st.context.cookies.get(COOKIE)
    try:
        user = user_from_session(token)
    except Exception:  # noqa: BLE001  (base injoignable : on redemande simplement la connexion)
        user = None
    if user:
        st.session_state.user, st.session_state.session_token = user, token


if "cookie" in st.session_state:
    write_cookie(st.session_state.pop("cookie"))
elif "user" not in st.session_state:
    restore_session()


# --- Connexion : tant que personne n'est connecté, on n'affiche que cet écran ---------------

def login_screen():
    header()
    _, middle, _ = st.columns([1, 1.3, 1])
    with middle:
        st.markdown('<div class="feed-title">Bienvenue</div>'
                    '<div class="feed-sub">Connectez-vous pour retrouver votre fil personnalisé.</div>',
                    unsafe_allow_html=True)
        login_tab, signup_tab = st.tabs(["Se connecter", "Créer un compte"])
        with login_tab, st.form("login"):
            username = st.text_input("Pseudo", autocomplete="username")
            password = st.text_input("Mot de passe", type="password", autocomplete="current-password")
            remember = st.checkbox("Se souvenir de moi", value=True,
                                   help=f"Reste connecté {SESSION_DAYS} jours sur ce navigateur")
            if st.form_submit_button("Se connecter", type="primary", use_container_width=True):
                try:
                    log_in(authenticate(username, password), remember)
                    st.rerun()
                except AuthError as err:
                    st.error(str(err))
        with signup_tab, st.form("signup"):
            username = st.text_input("Pseudo", help="3 à 30 caractères : lettres, chiffres, _ . -",
                                     autocomplete="username")
            password = st.text_input("Mot de passe", type="password",
                                     help=f"Au moins {MIN_PASSWORD} caractères",
                                     autocomplete="new-password")
            confirm = st.text_input("Confirmer le mot de passe", type="password",
                                    autocomplete="new-password")
            if st.form_submit_button("Créer mon compte", type="primary", use_container_width=True):
                try:
                    log_in(create_user(username, password, confirm), remember=True)
                    st.rerun()
                except AuthError as err:
                    st.error(str(err))


user = st.session_state.get("user")
if user is None:
    login_screen()
    st.stop()


# --- Centres d'intérêt : demandés à la première connexion, modifiables ensuite --------------

# Profils types : un clic pré-coche leurs thèmes (l'utilisateur peut ensuite ajuster)
PROFILES = {
    "Dev GenAI": ["LLM & NLP", "Agents & robotique", "IA générative", "Infrastructure & efficacité"],
    "Régulation & éthique": ["Sécurité, éthique & alignement"],
    "Vision & médias": ["Vision", "IA générative", "Audio & parole"],
    "Recherche ML": ["LLM & NLP", "Apprentissage par renforcement", "Infrastructure & efficacité"],
    "Santé & sciences": ["Santé & sciences"],
}


def apply_profile():
    profile = st.session_state.get("profile_pick")
    if profile:
        st.session_state.interests_pick = PROFILES[profile]


def interests_screen(user):
    header(user)
    first_time = not user["interests"]
    if "interests_pick" not in st.session_state:
        st.session_state.interests_pick = list(user["interests"])
    _, middle, _ = st.columns([1, 2, 1])
    with middle:
        title = "Qu'est-ce qui vous intéresse ?" if first_time else "Vos centres d'intérêt"
        st.markdown(f'<div class="feed-title">{title}</div>'
                    '<div class="feed-sub">Votre fil mettra en avant ces thèmes. '
                    'Vous pourrez les changer à tout moment.</div>', unsafe_allow_html=True)
        st.markdown('<div class="label">Partir d\'un profil type</div>', unsafe_allow_html=True)
        st.pills("Profil type", list(PROFILES), key="profile_pick", on_change=apply_profile,
                 label_visibility="collapsed")
        st.markdown('<div class="label">Ou choisir vos thèmes</div>', unsafe_allow_html=True)
        picked = st.pills("Thèmes", list(THEMES), selection_mode="multi", key="interests_pick",
                          label_visibility="collapsed")
        save_col, cancel_col = st.columns([2, 1])
        if save_col.button(f"Valider · {len(picked)} thème(s)", type="primary",
                           use_container_width=True, disabled=not picked):
            try:
                st.session_state.user = save_interests(user["id"], picked, list(THEMES))
                for k in ("editing_interests", "interests_pick", "profile_pick"):
                    st.session_state.pop(k, None)
                st.rerun()
            except AuthError as err:
                st.error(str(err))
        if not first_time and cancel_col.button("Annuler", use_container_width=True):
            for k in ("editing_interests", "interests_pick", "profile_pick"):
                st.session_state.pop(k, None)
            st.rerun()


if not user["interests"] or st.session_state.get("editing_interests"):
    interests_screen(user)
    st.stop()

interests = list(user["interests"])

# --- En-tête et recherche ------------------------------------------------------------------

header(user)
_, edit_col, logout_col = st.columns([5, 1.3, 1])
if edit_col.button("Mes centres d'intérêt", use_container_width=True):
    st.session_state.editing_interests = True
    st.rerun()
if logout_col.button("Se déconnecter", use_container_width=True):
    log_out()
    st.rerun()

query = st.text_input("Recherche", placeholder="⌕  Rechercher un article, un modèle, un sujet…",
                      label_visibility="collapsed")

left, center, right = st.columns([1.05, 3, 1.45], gap="large")

# --- Colonne gauche : période, thèmes, collecte --------------------------------------------

with left:
    st.markdown('<div class="label">Fil</div>', unsafe_allow_html=True)
    mode = st.segmented_control("Fil", ["Pour vous", "Tout le radar"], default="Pour vous",
                                label_visibility="collapsed") or "Pour vous"
    st.markdown('<div class="label">Période</div>', unsafe_allow_html=True)
    period = st.selectbox("Période", list(PERIODS), index=0, label_visibility="collapsed")
    version = st.session_state.get("profile_version", 0)
    if mode == "Pour vous":  # trié par proximité avec le profil (intérêts + 👍 / 👎 + clics)
        articles = from_api(cached_for_you, user["id"], PERIODS[period], version)
    else:
        articles = from_api(cached_articles, PERIODS[period])
    votes = from_api(cached_votes, user["id"], version)

    # Filtre par source, avant les thèmes : les compteurs de thèmes suivent la source choisie
    by_source = articles["source"].value_counts()
    source_names = sorted(by_source.index, key=lambda s: (s != "huggingface", s))  # HF d'abord
    source_labels = {"Toutes": f"Toutes · {len(articles)}",
                     **{s: f"{SOURCE_LABELS.get(s, s)} · {by_source[s]}" for s in source_names}}
    st.markdown('<div class="label">Source</div>', unsafe_allow_html=True)
    source = st.pills("Source", ["Toutes", *source_names], default="Toutes",
                      format_func=source_labels.get, label_visibility="collapsed") or "Toutes"
    if source != "Toutes":
        articles = articles[articles["source"] == source]

    counts = articles["theme"].fillna(OTHER).value_counts()
    theme_names = [t for t in [*THEMES, OTHER] if counts.get(t, 0)]
    options = ["Tous", *theme_names]
    labels = {"Tous": f"Tous · {len(articles)}", **{t: f"{t} · {counts[t]}" for t in theme_names}}
    st.markdown('<div class="label">Thèmes</div>', unsafe_allow_html=True)
    choice = st.pills("Thèmes", options, default="Tous", format_func=labels.get,
                      label_visibility="collapsed") or "Tous"

    st.markdown('<div class="label">Collecte · 7 jours</div>', unsafe_allow_html=True)
    st.markdown(f"""
<div class="stats">
  <div><b>{stats["collected_week"]}</b><span>articles ajoutés</span></div>
  <div><b>{stats["sources"]}</b><span>sources suivies</span></div>
  <div><b class="hot">{stats["total"]}</b><span>articles en base</span></div>
  <div><b>{len(THEMES)}</b><span>thèmes suivis</span></div>
</div>""", unsafe_allow_html=True)

    st.markdown('<div class="label">Ambiance</div>', unsafe_allow_html=True)
    chosen = st.selectbox("Ambiance", list(PALETTES), index=list(PALETTES).index(palette),
                          label_visibility="collapsed")
    if chosen != palette:
        st.query_params["ambiance"] = chosen
        st.rerun()

# --- Colonne centrale : le fil -------------------------------------------------------------

theme = None if choice == "Tous" else choice
feed = filter_articles(articles, theme, query)

with center:
    base = "Pour vous" if mode == "Pour vous" else "Tout le radar"
    title = base + (f" <span>/ {html.escape(theme)}</span>" if theme else "")
    search = f" · recherche « {html.escape(query)} »" if query.strip() else ""
    if mode == "Pour vous":
        search += " · triés selon votre profil"
    st.markdown(f'<div class="feed-title">{title}</div>'
                f'<div class="feed-sub"><b>{len(feed)}</b> articles · {period.lower()}{search}</div>',
                unsafe_allow_html=True)

    key = (mode, period, source, choice, query)
    if st.session_state.get("feed_key") != key:  # nouveau filtre : on repart de la 1re page
        st.session_state.feed_key, st.session_state.shown = key, PAGE_SIZE

    if feed.empty:
        st.info("Aucun article ne correspond. Essayez une autre période, un autre thème, "
                "ou « Tout le radar ».")
    kind, text = st.session_state.pop("vote_message", (None, None))
    if kind == "ok":
        st.toast(text)
    elif kind == "error":
        st.error(text)

    for n, (_, row) in enumerate(feed.head(st.session_state.shown).iterrows(), start=1):
        st.markdown(card(n, row, colors, user["id"]), unsafe_allow_html=True)
        vote = votes.get(int(row["id"]))
        like_col, dislike_col, _ = st.columns([1, 1, 6])
        like_col.button("👍", key=f"like_{row['id']}", on_click=on_vote,
                        args=(user["id"], int(row["id"]), "like"), use_container_width=True,
                        type="primary" if vote == "like" else "secondary",
                        help="Plus d'articles comme celui-ci (recliquer pour annuler)")
        dislike_col.button("👎", key=f"dislike_{row['id']}", on_click=on_vote,
                           args=(user["id"], int(row["id"]), "dislike"), use_container_width=True,
                           type="primary" if vote == "dislike" else "secondary",
                           help="Moins d'articles comme celui-ci (recliquer pour annuler)")
    if len(feed) > st.session_state.shown:
        if st.button(f"Afficher plus  ·  {len(feed) - st.session_state.shown} restants",
                     use_container_width=True):
            st.session_state.shown += PAGE_SIZE
            st.rerun()

# --- Colonne droite : « Demander au radar » (réponses sourcées, via POST /chat) -------------

with right:
    st.markdown('<div class="ask"><div><h4>Demander au radar</h4><div class="soon">'
                'réponses sourcées par les articles du radar</div></div></div>', unsafe_allow_html=True)
    st.markdown('<div class="label">Questions suggérées</div>', unsafe_allow_html=True)
    clicked = [q for q in SUGGESTIONS if st.button(q, use_container_width=True)]
    # chat_input et les boutons ne renvoient la question qu'une fois : pas de nouvel appel au rerun
    typed = (st.chat_input("Posez une question sur l'actu IA…", max_chars=500) or "").strip()
    question = typed or next(iter(clicked), None)
    if question:
        with st.spinner("Le radar cherche dans ses articles…"):
            try:
                reply = ask_radar(question, user["id"])
                st.session_state.setdefault("chat", []).insert(0, (question, reply))
                if reply["sources"]:  # la question a été ajoutée au profil : le fil se recalcule
                    st.session_state.profile_version = st.session_state.get("profile_version", 0) + 1
                    st.rerun()  # le fil est déjà affiché à gauche : on relance pour le retrier
            except ApiError as err:
                st.error(str(err))
    # Chaque question est indépendante ; l'historique ne vit que le temps de la session
    for asked, reply in st.session_state.get("chat", []):
        st.markdown(f'<div style="font-weight:600;color:var(--title)">{html.escape(asked)}</div>',
                    unsafe_allow_html=True)  # en HTML : la question s'affiche telle quelle
        st.markdown(reply["answer"].replace("$", r"\$"))  # $ : sinon Streamlit l'affiche en formule
        st.markdown("".join(source_card(s) for s in reply["sources"]), unsafe_allow_html=True)
        others = reply.get("other_sources", [])  # trouvés par la recherche mais pas cités par la réponse
        if others:
            with st.expander(f"Autres articles trouvés ({len(others)})"):
                st.markdown("".join(source_card(s, numbered=False) for s in others), unsafe_allow_html=True)
