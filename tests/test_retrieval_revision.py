from types import SimpleNamespace

import pytest
from pydantic import HttpUrl

from app.chat.models import TurnStatus
from app.chat.schemas.message import Source
from app.rag.ingestion.publication import separate_assets
from app.rag.services.retrieval import Chunk
from app.rag.services.retrieval.hybrid import fuse
from app.workflow.nodes.agent import linked_file, safe_claim
from app.workflow.resolution import resolve
from app.workflow.state import Evidence


@pytest.mark.parametrize(
    "q", ["His contact number?", "Her office?", "unki timing?", "उनका ईमेल क्या है?"]
)
def test_pronoun_keeps_subject(q):
    turn = SimpleNamespace(
        seq=2,
        status=TurnStatus.completed,
        question="Who runs the language centre?",
        messages=[{"content": "do not import this answer"}],
        workflow_context={},
    )
    query, selected, _ = resolve(SimpleNamespace(question=q, recent=[turn]))
    assert selected == [2] and turn.question in query and "import" not in query


def test_self_link_enriches_opaque_path_without_importing_menus():
    url = "https://example.org/xydept"
    rows = [
        {"kind": "prose", "path": ["xydept"], "text": "Research applies here."},
        {
            "kind": "list",
            "path": ["xydept"],
            "text": "About XY",
            "links": ["https://example.org/xray-yard"],
            "group": 2,
        },
        {
            "kind": "list",
            "path": ["xydept"],
            "text": "Our focus",
            "links": [url],
            "group": 2,
        },
    ]
    enhanced = list(separate_assets(rows, url))
    assert enhanced[0]["path"] == ["xydept", "About XY (xray yard)", "Our focus"]
    assert enhanced[0]["text"] == rows[0]["text"]
    assert next(iter(separate_assets(rows, url + "/else")))["path"] == ["xydept"]


def test_email_must_be_verbatim_and_cannot_bypass_url_check():
    b = "Reach student.office[AT]school.example"
    assert safe_claim("Email student.office@school.example.", b)
    assert not safe_claim("Email other@school.example", b)
    assert not safe_claim("https://student.office@school.example", b)
    assert not safe_claim("Email student.office@school.example or go to evil.com", b)


def test_only_unambiguous_campus_document_is_linked():
    source = Source(
        chunk_id="42", title="Forms", url=HttpUrl("https://www.iiitbh.ac.in/forms")
    )
    links = ["https://www.iiitbh.ac.in.evil.com/b.pdf", "javascript:alert(2)"]
    chunk = Chunk("42", "Request", 0.8, {"locators": [{"links": links}]})
    evidence = Evidence(source, chunk, None)
    assert not linked_file(evidence)
    links.append("https://www.iiitbh.ac.in/one.pdf")
    assert str(linked_file(evidence).url) == links[-1]
    links.append("https://www.iiitbh.ac.in/two.pdf")
    assert not linked_file(evidence)


def test_partial_translation_keeps_dense_and_agreement():
    hits = [Chunk(str(n), f"document {n}", 0.9, {}) for n in range(9)]
    out = fuse(hits[:5], [hits[1], *hits[5:]], 4, "छायांकन शिक्षाशास्त्र")
    assert out[0].id == "1"
    assert len({h.id for h in out}) == 4
    assert out[0].fusion_score > 1 / 61


def test_no_reranker_does_not_require_support_score():
    from app.workflow.intent import Intent
    from app.workflow.nodes.retrieval import choose

    rows = [
        Chunk(str(i), "Some information", 0.5, {}, fusion_score=1 / (61 + i))
        for i in range(6)
    ]
    assert choose(rows, Intent.FACT, "Where are classes held?") == rows[:3]


def test_consensus_never_revives_unqualified_candidate():
    from app.workflow.intent import Intent
    from app.workflow.nodes.retrieval import choose

    rows = [Chunk(str(i), "fact", 0.5, {}, support_score=0.7) for i in range(3)]
    weak = Chunk(
        "weak", "unrelated", 0.98, {}, support_score=0.001, fusion_score=2 / 61
    )
    assert choose([*rows, weak], Intent.FACT, "Who can help?") == rows
