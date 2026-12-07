import logging

from app.core.logging import RedactingFormatter, redact_database_url
from app.core.sanitize import sanitize_stream, strip_markdown_images


def test_images_are_removed_from_text():
    assert strip_markdown_images("a ![logo](http://evil/x.png) b") == "a logo b"
    assert strip_markdown_images("![](http://evil/?q=secret)") == "[image removed]"
    assert strip_markdown_images('x <img src="http://evil"> y') == "x  y"
    assert strip_markdown_images("![ref][1]") == "ref"


def test_links_and_normal_text_are_left_alone():
    text = "See [the docs](https://example.com) - wow! Really!"
    assert strip_markdown_images(text) == text


def test_images_split_across_stream_tokens_never_leak():
    tokens = ["Look ", "!", "[al", "t](http://e", "vil/?q=1)", " done!"]
    emitted = list(sanitize_stream(tokens))
    assert "".join(emitted) == "Look alt done!"
    assert not any("http" in piece or "![" in piece for piece in emitted)


def test_unfinished_image_syntax_is_flushed_safely_at_the_end():
    assert "".join(sanitize_stream(["text ![never closed"])) == "text ![never closed"


def test_plain_stream_passes_through_unchanged():
    assert "".join(sanitize_stream(["Hello ", "world", "!"])) == "Hello world!"


def test_log_formatter_redacts_secrets_everywhere():
    formatter = RedactingFormatter(["sk-topsecret-1"])
    try:
        raise RuntimeError("auth failed for sk-topsecret-1")
    except RuntimeError:
        import sys
        record = logging.LogRecord("t", logging.ERROR, __file__, 1, "key=%s", ("sk-topsecret-1",), sys.exc_info())
    output = formatter.format(record)
    assert "sk-topsecret-1" not in output and "key=***" in output


def test_database_url_password_is_hidden():
    assert "s3cret" not in redact_database_url("postgresql+psycopg://user:s3cret@db.host/rag")
