from scripts.chunk_review import check, render


def test_fragment_coverage_distinguishes_split_and_absent():
    terms = ["12.2.", "Extra"]
    assert check(["12.2. Extra"], terms) == "together"
    assert check(["12.2.", "Extra"], terms) == "split"
    assert check(["12.2.1 Extra"], terms) == "missing"
    assert check([], []) == "unlabelled"


def test_local_report_cannot_close_script_from_scraped_text():
    injected = "</script><script>alert(123)</script>"
    assert injected not in render({"pages": [injected]})
