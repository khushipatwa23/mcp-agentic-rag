"""The `ask` command must not present unrelated entries as an answer."""

from agentic_rag import cli


def test_ask_without_any_source_says_no_answer(service, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_service", lambda: service)
    cli.main(["ask", "Who won the football world cup in Qatar?"])
    out = capsys.readouterr().out
    assert "route=none" in out
    assert "No answer found." in out
    assert "FIRECRAWL_API_KEY" in out
    assert "faq.md" not in out  # no unrelated knowledge-base entries are listed


def test_ask_covered_question_lists_sources(service, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_service", lambda: service)
    cli.main(["ask", "How do I avoid overfitting?"])
    out = capsys.readouterr().out
    assert "route=knowledge_base" in out
    assert "faq-01" in out
