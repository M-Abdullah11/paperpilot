import pymupdf

from paperpilot.ingest import build_chunks, chunk_page, clean_page_text, extract_pages, title_similarity


def test_chunk_page_overlap_and_coverage():
    words = [f"w{i}" for i in range(100)]
    chunks = chunk_page(" ".join(words), chunk_words=30, overlap_words=10)
    assert all(len(c.split()) <= 30 for c in chunks)
    assert chunks[0].split()[-10:] == chunks[1].split()[:10]  # overlap kept
    covered = set(w for c in chunks for w in c.split())
    assert covered == set(words)  # nothing lost


def test_clean_joins_hyphenated_words():
    assert clean_page_text("trans-\nformer   model\n") == "transformer model"


def test_title_similarity():
    assert title_similarity("Segment Anything", "Segment anything.") > 0.95
    assert title_similarity("Segment Anything", "Masked Autoencoders") < 0.5


def test_pdf_pages_keep_page_numbers(tmp_path):
    pdf = tmp_path / "x.pdf"
    doc = pymupdf.open()
    for i in range(3):
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(72, 72, 520, 700), f"This is page {i + 1}. " + "word " * 40)
    doc.save(pdf)
    pages = extract_pages(str(pdf))
    assert len(pages) == 3 and "page 2" in pages[1]
    chunks = build_chunks([{"arxiv_id": "0000.00000", "short_name": "X", "title": "T", "pdf": str(pdf)}], 30, 5)
    assert {c.page for c in chunks} == {1, 2, 3}
    assert all(c.chunk_id.startswith(f"0000.00000_p{c.page}_") for c in chunks)
