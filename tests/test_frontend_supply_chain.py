"""R4: every third-party script is an exact version with Subresource Integrity,
and the dashboard never parses error text as HTML."""
import re
from pathlib import Path

HTML = (Path(__file__).resolve().parents[1] / "frontend.html").read_text(encoding="utf-8")


def test_external_scripts_are_pinned_with_integrity():
    tags = re.findall(r"<script\b[^>]*\bsrc=\"https?://[^\"]+\"[^>]*>", HTML)
    assert len(tags) == 6
    for tag in tags:
        src = re.search(r'src="([^"]+)"', tag).group(1)
        assert re.search(r"@\d+\.\d+\.\d+/", src), f"floating version: {src}"
        assert re.search(r'integrity="sha384-[A-Za-z0-9+/=]{64}"', tag), f"no SRI: {src}"
        assert 'crossorigin="anonymous"' in tag, f"SRI needs CORS mode: {src}"


def test_error_console_uses_text_not_markup():
    assert "innerHTML" not in HTML and "dangerouslySetInnerHTML" not in HTML
