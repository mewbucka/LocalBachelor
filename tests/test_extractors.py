"""Document extractors and locked URL fetch guard tests (roadmap 3.3, architecture §4, §13)."""

from __future__ import annotations

import io
from pathlib import Path

import httpx
import pytest
from docx import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.services.extractors import (
    DocxParser,
    ExtractionError,
    HtmlParser,
    MarkdownParser,
    PdfParser,
    PlainTextParser,
    TextParser,
    UrlGuardError,
    fetch_url_guarded,
    is_blocked_ip,
    parse_document,
    url_dedupe_key,
    validate_url_and_resolve,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_pdf_bytes(page_texts: list[str], *, title: str | None = None) -> bytes:
    """Build a minimal valid multi-page PDF with real text streams via pypdf."""
    writer = PdfWriter()
    for text in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        font_dict = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        font_ref = writer._add_object(font_dict)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        lines = text.splitlines() or [text]
        ops = ["BT", "/F1 12 Tf", "72 720 Td"]
        for idx, line in enumerate(lines):
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            if idx > 0:
                ops.append("0 -16 Td")
            ops.append(f"({escaped}) Tj")
        ops.append("ET")
        stream = DecodedStreamObject()
        stream.set_data("\n".join(ops).encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    if title:
        writer.add_metadata({"/Title": title})
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _make_docx_bytes() -> bytes:
    doc = Document()
    doc.core_properties.title = "Carpathian Study"
    doc.add_heading("Introduction", level=1)
    doc.add_paragraph("Brown bears inhabit the Carpathian forests.")
    doc.add_heading("Methods", level=2)
    doc.add_paragraph("Camera traps and GPS collars were deployed.")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Region"
    table.cell(0, 1).text = "Count"
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# -- TextParser implementations ----------------------------------------------


def test_parsers_conform_to_protocol():
    for parser in (PlainTextParser(), MarkdownParser(), PdfParser(), DocxParser(), HtmlParser()):
        assert isinstance(parser, TextParser)
        assert parser.parser_version


def test_plain_text_parser_en_and_uk():
    doc = parse_document(b"Hello world.\r\nSecond line.", filename="notes.txt")
    assert doc.parser_version == "txt-1"
    assert doc.text == "Hello world.\nSecond line."
    assert doc.lang == "en"
    assert len(doc.pages) == 1
    assert doc.page_for_offset(0) == 1

    uk = parse_document("Карпатський бурий ведмідь".encode(), filename="ua.txt")
    assert uk.lang == "uk"

    with pytest.raises(ExtractionError) as exc:
        parse_document(b"   \n\t ", filename="empty.txt")
    assert exc.value.code == "empty_content"


def test_markdown_parser_on_eval_docs_extracts_headings_and_lang():
    en_bytes = (REPO_ROOT / "evals" / "docs" / "en_bear_monitoring.md").read_bytes()
    en_doc = parse_document(en_bytes, filename="en_bear_monitoring.md")
    assert en_doc.parser_version == "md-1"
    assert en_doc.lang == "en"
    assert en_doc.title == "The Carpathian Brown Bear Monitoring Network: Methods and Findings"
    paths = [h.path for h in en_doc.headings]
    assert paths == ["1", "1.1", "1.2", "1.3", "1.4"]
    # Heading char spans slice cleanly into doc.text.
    for h in en_doc.headings:
        assert 0 <= h.char_start < h.char_end <= len(en_doc.text)
        assert h.title in en_doc.text[h.char_start : h.char_end]

    uk_bytes = (REPO_ROOT / "evals" / "docs" / "uk_bear_population.md").read_bytes()
    uk_doc = parse_document(uk_bytes, filename="uk_bear_population.md")
    assert uk_doc.lang == "uk"
    assert len(uk_doc.headings) == 6  # H1 + 5 H2s


def test_markdown_parser_ignores_headings_inside_fenced_code():
    md = b"# Title\n\n```python\n# not a heading\n```\n\n## Real Section\nBody text."
    doc = parse_document(md, filename="code.md")
    assert [h.title for h in doc.headings] == ["Title", "Real Section"]


def test_pdf_parser_multipage_offsets_and_corrupt_guard():
    pdf_bytes = _make_pdf_bytes(
        ["1. Introduction\nPage one content about bears.", "2. Results\nPage two findings."],
        title="Bear PDF",
    )
    doc = parse_document(pdf_bytes, filename="report.pdf")
    assert doc.parser_version == "pdf-1"
    assert doc.title == "Bear PDF"
    assert len(doc.pages) == 2
    assert doc.pages[0].page == 1
    assert doc.pages[1].page == 2
    assert "Page one content" in doc.pages[0].text
    assert "Page two findings" in doc.pages[1].text
    p2_pos = doc.text.index("Page two findings")
    assert doc.page_for_offset(p2_pos) == 2
    assert len(doc.headings) == 2

    with pytest.raises(ExtractionError) as exc:
        parse_document(b"%PDF-broken-garbage", filename="bad.pdf")
    assert exc.value.code == "corrupt_file"


def test_docx_parser_headings_tables_and_corrupt_guard():
    docx_bytes = _make_docx_bytes()
    doc = parse_document(docx_bytes, filename="study.docx")
    assert doc.parser_version == "docx-1"
    assert doc.title == "Carpathian Study"
    assert [h.path for h in doc.headings] == ["1", "1.1"]
    assert "Camera traps and GPS collars" in doc.text
    assert "Region | Count" in doc.text

    with pytest.raises(ExtractionError) as exc:
        parse_document(b"not a zip file", filename="bad.docx")
    assert exc.value.code == "corrupt_file"


def test_html_parser_trafilatura_extracts_article_and_metadata():
    html = b"""<!doctype html>
    <html lang="en">
      <head>
        <title>Carpathian Wildlife Report</title>
        <meta property="article:published_time" content="2025-02-14">
      </head>
      <body>
        <nav>Home | About | Contact</nav>
        <article>
          <h1>Carpathian Wildlife Report</h1>
          <p>The Carpathian Brown Bear Monitoring Network tracks bear populations
          across three mountain regions using camera traps and GPS telemetry collars.</p>
          <h2>Population Trends</h2>
          <p>Between 2014 and 2023 the estimated population increased steadily thanks
          to anti-poaching patrols and contiguous forest corridors.</p>
        </article>
        <footer>Copyright 2025</footer>
      </body>
    </html>"""

    doc = parse_document(
        html,
        content_type="text/html; charset=utf-8",
        url="https://example.org/wildlife",
    )
    assert doc.parser_version == "html-trafilatura-1"
    assert doc.title == "Carpathian Wildlife Report"
    assert doc.published_at == "2025-02-14"
    assert "camera traps" in doc.text
    assert "Population Trends" in doc.text


def test_unsupported_format_raises():
    with pytest.raises(ExtractionError) as exc:
        parse_document(b"abc", filename="archive.zip")
    assert exc.value.code == "unsupported_format"


# -- Locked URL fetch guard & SSRF tests (architecture §13) ------------------


@pytest.mark.parametrize(
    "ip",
    [
        "127.0.0.1",
        "127.255.255.254",
        "10.0.0.1",
        "172.16.0.1",
        "192.168.1.50",
        "169.254.169.254",  # cloud metadata link-local
        "100.64.0.1",  # CGNAT shared space
        "0.0.0.0",
        "::1",
        "fe80::1",
        "fc00::1",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.2",
        "not-an-ip",
    ],
)
def test_is_blocked_ip_blocks_non_global_addresses(ip: str):
    assert is_blocked_ip(ip) is True


@pytest.mark.parametrize("ip", ["93.184.216.34", "1.1.1.1", "2606:2800:220:1:248:1893:25c8:1946"])
def test_is_blocked_ip_allows_global_addresses(ip: str):
    assert is_blocked_ip(ip) is False


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://example.org/data.txt",
        "gopher://127.0.0.1:70/_",
        "javascript:alert(1)",
        "data:text/plain,hello",
    ],
)
def test_url_guard_blocks_non_http_schemes(bad_url: str):
    with pytest.raises(UrlGuardError) as exc:
        validate_url_and_resolve(bad_url, resolver=lambda _h, _p: ["93.184.216.34"])
    assert exc.value.code == "blocked_scheme"


def test_url_guard_blocks_private_ip_after_dns_resolution_including_mixed_records():
    # Single private A record
    with pytest.raises(UrlGuardError) as exc:
        validate_url_and_resolve("https://internal.example/", resolver=lambda _h, _p: ["10.0.0.9"])
    assert exc.value.code == "blocked_ip"

    # Mixed A/AAAA records: one public + one loopback must STILL be blocked!
    with pytest.raises(UrlGuardError) as exc2:
        validate_url_and_resolve(
            "https://dual.example/",
            resolver=lambda _h, _p: ["93.184.216.34", "::1"],
        )
    assert exc2.value.code == "blocked_ip"


def test_ssrf_redirect_to_loopback_metadata_or_private_dns_is_blocked():
    """SSRF bypass via HTTP 302 redirect MUST be blocked before the second hop executes."""
    dns_map = {
        "public.example": ["93.184.216.34"],
        "internal-target.example": ["192.168.0.10"],
    }

    def resolver(host: str, _port: int) -> list[str]:
        return dns_map[host]

    # Case 1: Redirect to literal cloud metadata IP (169.254.169.254).
    hops_seen: list[str] = []

    def handler_metadata(request: httpx.Request) -> httpx.Response:
        hops_seen.append(str(request.url))
        if request.url.host == "public.example":
            return httpx.Response(
                302, headers={"Location": "http://169.254.169.254/latest/meta-data/"}
            )
        raise AssertionError("Must NEVER reach metadata endpoint!")

    with pytest.raises(UrlGuardError) as exc1:
        fetch_url_guarded(
            "https://public.example/start",
            resolver=resolver,
            transport=httpx.MockTransport(handler_metadata),
        )
    assert exc1.value.code == "blocked_ip"
    assert hops_seen == ["https://public.example/start"]

    # Case 2: Redirect to a hostname that resolves via DNS to a private RFC1918 IP.
    hops_seen.clear()

    def handler_private_dns(request: httpx.Request) -> httpx.Response:
        hops_seen.append(str(request.url))
        if request.url.host == "public.example":
            return httpx.Response(301, headers={"Location": "http://internal-target.example/admin"})
        raise AssertionError("Must NEVER reach internal-target.example!")

    with pytest.raises(UrlGuardError) as exc2:
        fetch_url_guarded(
            "https://public.example/doc",
            resolver=resolver,
            transport=httpx.MockTransport(handler_private_dns),
        )
    assert exc2.value.code == "blocked_ip"
    assert hops_seen == ["https://public.example/doc"]

    # Case 3: Redirect to file:// scheme.
    def handler_file_scheme(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "file:///etc/passwd"})

    with pytest.raises(UrlGuardError) as exc3:
        fetch_url_guarded(
            "https://public.example/file-redir",
            resolver=resolver,
            transport=httpx.MockTransport(handler_file_scheme),
        )
    assert exc3.value.code == "blocked_scheme"


def test_url_guard_enforces_max_redirects_size_limit_and_timeout():
    def resolver(_host: str, _port: int) -> list[str]:
        return ["93.184.216.34"]

    # Too many redirects.
    def loop_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": str(request.url) + "x"})

    with pytest.raises(UrlGuardError) as exc_redir:
        fetch_url_guarded(
            "https://public.example/a",
            max_redirects=2,
            resolver=resolver,
            transport=httpx.MockTransport(loop_handler),
        )
    assert exc_redir.value.code == "too_many_redirects"

    # Body exceeds max_bytes (streamed, no Content-Length).
    def big_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"A" * 200)

    with pytest.raises(UrlGuardError) as exc_size:
        fetch_url_guarded(
            "https://public.example/big",
            max_bytes=100,
            resolver=resolver,
            transport=httpx.MockTransport(big_handler),
        )
    assert exc_size.value.code == "too_large"

    # Timeout.
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(UrlGuardError) as exc_to:
        fetch_url_guarded(
            "https://public.example/slow",
            resolver=resolver,
            transport=httpx.MockTransport(timeout_handler),
        )
    assert exc_to.value.code == "timeout"


def test_url_guard_happy_path_redirect_and_dedupe_key():
    def resolver(_host: str, _port: int) -> list[str]:
        return ["93.184.216.34"]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/old":
            return httpx.Response(302, headers={"Location": "/new"})
        return httpx.Response(
            200,
            headers={"Content-Type": "text/plain; charset=utf-8"},
            content=b"Clean article body",
        )

    fetched = fetch_url_guarded(
        "https://Example.ORG:443/old#section1",
        resolver=resolver,
        transport=httpx.MockTransport(handler),
    )
    assert fetched.final_url == "https://Example.ORG:443/new"
    assert fetched.body == b"Clean article body"
    assert len(fetched.content_sha256) == 64
    assert fetched.retrieved_at.endswith("Z")

    # Dedupe key normalizes scheme/host/default port and strips fragment.
    k1 = url_dedupe_key("HTTPS://Example.ORG:443/new#top", fetched.content_sha256)
    k2 = url_dedupe_key("https://example.org/new", fetched.content_sha256)
    assert k1 == k2
