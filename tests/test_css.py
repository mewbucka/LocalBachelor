"""Stylesheet + theme-variable constraint tests (roadmap 1.4).

The app ships a SINGLE stylesheet (no build step). These tests pin the
invariants the lock-in depends on:

- ``/static/style.css`` is actually served (200, ``text/css``);
- the light (``:root``) and dark (``[data-theme="dark"]``) variants define
  the SAME set of theme/color CSS custom properties (Ink design tokens), so
  a theme is just an attribute switch, not a second stylesheet;
- every color lives INSIDE one of those two blocks — the rest of the sheet
  references ``var(--*)`` only, with no hardcoded hex / rgb / rgba / hsl;
- templates carry no inline ``<style>`` blocks;
- every user-visible string on a rendered page is a catalog value (roadmap
  rule 8), so no hardcoded UI text leaks into the templates.
"""

import re
from html.parser import HTMLParser
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.i18n import load_catalog
from app.main import create_app
from app.models import Base
from app.repositories.users import UserRepository
from tests.conftest import stamp_alembic_head

STYLE_CSS = Path(__file__).resolve().parent.parent / "app" / "static" / "style.css"
TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "app" / "templates"


@pytest.fixture()
def app(config_file) -> FastAPI:
    """Seeded (set-up) instance: admin, alice (en), petr (uk)."""
    application = create_app(config_file)
    Base.metadata.create_all(application.state.engine)
    stamp_alembic_head(application.state.engine)
    session = application.state.session_factory()
    repo = UserRepository(session, None)
    repo.create("admin", "admin-pass", role="admin")
    repo.create("alice", "alice-pass", role="user")
    repo.create("petr", "petr-pass", role="user", lang="uk")
    session.commit()
    session.close()
    return application


@pytest.fixture()
def fresh_app(config_file) -> FastAPI:
    """Fresh instance (no users) for the /setup wizard."""
    application = create_app(config_file)
    Base.metadata.create_all(application.state.engine)
    stamp_alembic_head(application.state.engine)
    return application


@pytest.fixture()
def client(app):
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def fresh_client(fresh_app):
    with TestClient(fresh_app) as test_client:
        yield test_client


def _css() -> str:
    return STYLE_CSS.read_text(encoding="utf-8")


_THEME_INVARIANT_PREFIXES = ("--font-", "--radius")


def _var_names(block: str) -> set[str]:
    return set(re.findall(r"(?<![a-zA-Z0-9_-])--[a-z0-9-]+(?=\s*:)", block))


def _theme_var_names(block: str) -> set[str]:
    return {
        name
        for name in _var_names(block)
        if not name.startswith(_THEME_INVARIANT_PREFIXES)
    }


# -- served + theme variants -----------------------------------------------------


def test_static_style_css_is_served(client):
    response = client.get("/static/style.css")
    assert response.status_code == 200
    assert "text/css" in response.headers["content-type"]
    assert response.text == STYLE_CSS.read_text(encoding="utf-8")


def test_theme_variants_define_the_same_variables():
    css = _css()
    root = re.search(r":root\s*\{([^}]*)\}", css)
    dark = re.search(r'\[data-theme="dark"\]\s*\{([^}]*)\}', css)
    assert root is not None, "the :root block (light theme) is missing"
    assert dark is not None, 'the [data-theme="dark"] block is missing'
    root_all = _var_names(root.group(1))
    assert {"--font-ui", "--font-display", "--radius", "--radius-sm", "--radius-lg"} <= root_all
    light_vars = _theme_var_names(root.group(1))
    dark_vars = _theme_var_names(dark.group(1))
    assert light_vars, "the :root block defines no theme variables"
    assert light_vars == dark_vars, (
        "theme variants must define the same variable set; "
        f"light-only={sorted(light_vars - dark_vars)}, dark-only={sorted(dark_vars - light_vars)}"
    )


def test_no_hardcoded_colors_outside_theme_blocks():
    css = _css()
    stripped = re.sub(r":root\s*\{[^}]*\}", "", css)
    stripped = re.sub(r'\[data-theme="dark"\]\s*\{[^}]*\}', "", stripped)
    hex_colors = re.findall(r"#[0-9a-fA-F]{3,8}\b", stripped)
    assert not hex_colors, f"hardcoded hex colors outside the theme blocks: {hex_colors}"
    assert "rgb(" not in stripped, "hardcoded rgb() color outside the theme blocks"
    assert "rgba(" not in stripped, "hardcoded rgba() color outside the theme blocks"
    assert "hsl(" not in stripped, "hardcoded hsl() color outside the theme blocks"


def test_templates_carry_no_inline_style():
    for path in sorted(TEMPLATES_DIR.glob("*.html")):
        raw = path.read_text(encoding="utf-8")
        # Jinja strips {# ... #} comments at render time, so a "<style>" mention
        # in a comment is not a real style block; strip comments before scanning.
        text = re.sub(r"\{#.*?#\}", "", raw, flags=re.DOTALL)
        assert "<style" not in text.lower(), f"{path.name} carries an inline <style> block"


# -- visible text always comes from the catalog (roadmap rule 8) ------------------


class _VisibleTextExtractor(HTMLParser):
    """Collects visible text nodes, skipping <script>/<style> subtrees."""

    def __init__(self) -> None:
        super().__init__()
        self.chunks: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip and data.strip():
            self.chunks.append(data.strip())


def _locale_of(html: str) -> str:
    match = re.search(r'<html[^>]*\blang="([a-z]{2})"', html)
    return match.group(1) if match else "en"


def _assert_visible_text_in_catalog(client, path, headers=None) -> None:
    html = client.get(path, headers=headers or {}).text
    locale = _locale_of(html)
    # Structural non-translatable labels: EN/UK language buttons, the brand
    # monogram "L", and 2-digit section index badges ("01".."09").
    allowed = set(load_catalog(locale).values()) | {"EN", "UK", "L"}
    extractor = _VisibleTextExtractor()
    extractor.feed(html)
    for chunk in extractor.chunks:
        if re.fullmatch(r"0[1-9]", chunk):
            continue
        assert chunk in allowed, (
            f"un-cataloged visible text in {path} (locale {locale}): {chunk!r}"
        )


def test_setup_page_visible_text_in_catalog(fresh_client):
    _assert_visible_text_in_catalog(fresh_client, "/setup")


def test_setup_page_uk_visible_text_in_catalog(fresh_client):
    _assert_visible_text_in_catalog(
        fresh_client, "/setup", headers={"Accept-Language": "uk"}
    )


def test_login_page_visible_text_in_catalog(client):
    _assert_visible_text_in_catalog(client, "/login")


def test_login_page_uk_visible_text_in_catalog(client):
    _assert_visible_text_in_catalog(client, "/login", headers={"Accept-Language": "uk"})


def test_home_page_visible_text_in_catalog(client):
    client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    _assert_visible_text_in_catalog(client, "/")


def test_home_page_uk_visible_text_in_catalog(client):
    client.post("/api/auth/login", json={"username": "petr", "password": "petr-pass"})
    _assert_visible_text_in_catalog(client, "/")


def test_settings_page_visible_text_in_catalog(client):
    client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    _assert_visible_text_in_catalog(client, "/settings")


def test_settings_page_uk_visible_text_in_catalog(client):
    client.post("/api/auth/login", json={"username": "petr", "password": "petr-pass"})
    _assert_visible_text_in_catalog(client, "/settings")


def test_balanced_workspace_columns_and_modal_viewer_css():
    css = _css()
    assert (
        "grid-template-columns: clamp(260px, 21vw, 290px) "
        "minmax(0, 1fr) clamp(260px, 21vw, 290px);"
    ) in css
    assert ".lb-dialog.lb-viewer-dialog" in css
    assert "width: min(860px, 90vw);" in css
    assert "max-height: 82vh;" in css
    assert ".lb-sidebar-chats" in css
    assert ".lb-project-input.is-invalid" in css


def test_long_card_layout_and_scroll_button_css():
    css = _css()
    msg_match = re.search(r"\.lb-chat-msg,\s*\.lb-msg\s*\{([^}]*)\}", css)
    assert msg_match is not None
    msg_rules = msg_match.group(1)
    assert "flex-shrink: 0;" in msg_rules
    assert "height: auto;" in msg_rules
    assert "max-height: none;" in msg_rules
    assert "overflow: visible;" in msg_rules

    body_match = re.search(r"\.lb-chat-body,\s*\.lb-msg-body\s*\{([^}]*)\}", css)
    assert body_match is not None
    body_rules = body_match.group(1)
    assert "flex-shrink: 0;" in body_rules
    assert "height: auto;" in body_rules
    assert "max-height: none;" in body_rules
    assert "overflow: visible;" in body_rules
    assert "overflow-wrap: anywhere;" in body_rules

    assert ".lb-chat-body pre" in css
    assert ".lb-chat-body table" in css
    assert ".lb-scroll-bottom-btn" in css
    assert ".lb-mode-btn.is-active" in css
    # No persistent transform left on message cards after entrance animation.
    enter_kf = re.search(r"@keyframes lb-msg-enter\s*\{(.*?)\n\}", css, flags=re.DOTALL)
    assert enter_kf is not None
    assert "transform: none;" in enter_kf.group(1)
    assert "will-change" not in msg_rules


def test_stream_fade_and_unified_composer_css():
    css = _css()
    assert "@keyframes lb-stream-fade" in css
    assert ".lb-stream-fade" in css
    assert "160ms ease-out" in css
    assert ".lb-stream-active" in css

    assert ".lb-composer" in css
    textarea_match = re.search(r"\.lb-chat-textarea\s*\{([^}]*)\}", css)
    assert textarea_match is not None
    ta_rules = textarea_match.group(1)
    assert "resize: none;" in ta_rules
    assert "max-height: 180px;" in ta_rules
    assert "border: none;" in ta_rules

    toolbar_match = re.search(r"\.lb-composer-toolbar\s*\{([^}]*)\}", css)
    assert toolbar_match is not None
    tb_rules = toolbar_match.group(1)
    assert "align-items: center;" in tb_rules
    assert "flex-wrap: wrap;" in tb_rules

    # Consistent compact control height across bottom toolbar controls.
    for selector in (
        r"\.lb-chat-attach-btn",
        r"\.lb-mode-btn",
        r"\.lb-notes-toggle",
        r"\.lb-reasoning-effort-select",
        r"\.lb-context-pill",
        r"\.lb-chat-send-btn,\s*\.lb-chat-stop-btn",
    ):
        match = re.search(selector + r"\s*\{([^}]*)\}", css)
        assert match is not None, f"missing CSS block for {selector}"
        assert "height: 32px;" in match.group(1), f"{selector} missing compact 32px height"
