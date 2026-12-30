from pathlib import Path

from app.services.ingestion import (
    Chunk,
    chunks_for_pdf,
    clean_page_text,
    find_boilerplate,
    load_chunks_from_documents,
)
from app.services.metadata import parse_document_info
from tests.conftest import BUDGET_PAGES, CONSEIL_PAGES, write_pdf


def test_find_boilerplate_detecte_les_entetes_repetes():
    pages = [
        "EN-TETE REPETE DU DOCUMENT OFFICIEL\nContenu de la page un.",
        "EN-TETE REPETE DU DOCUMENT OFFICIEL\nContenu de la page deux.",
        "EN-TETE REPETE DU DOCUMENT OFFICIEL\nContenu de la page trois.",
        "Ligne unique qui ne se repete pas assez souvent.\nContenu de la page quatre.",
    ]
    boilerplate = find_boilerplate(pages)
    assert "en-tete repete du document officiel" in boilerplate
    assert "ligne unique qui ne se repete pas assez souvent." not in boilerplate


def test_find_boilerplate_ignore_les_corpus_trop_petits():
    assert find_boilerplate(["Ligne assez longue pour etre candidate", "Ligne assez longue pour etre candidate"]) == set()


def test_clean_page_text_supprime_entetes_et_numeros_de_page():
    text = "EN-TETE REPETE\nTexte utile de la page.\n\n12\nAutre phrase utile."
    cleaned = clean_page_text(text, {"en-tete repete"})
    assert "EN-TETE" not in cleaned
    assert "12" not in cleaned.splitlines()
    assert "Texte utile de la page." in cleaned


def test_chunks_for_pdf_metadonnees_et_nettoyage(docs_folder: Path):
    chunks = chunks_for_pdf(docs_folder / "conseil-des-ministres-7-janvier-2026.pdf", 30, 8)
    assert chunks, "Le PDF doit produire des chunks"
    info = parse_document_info("conseil-des-ministres-7-janvier-2026.pdf")
    for chunk in chunks:
        assert chunk.source == "conseil-des-ministres-7-janvier-2026.pdf"
        assert chunk.title == info.title
        assert chunk.doc_type == "conseil_des_ministres"
        assert chunk.date == "2026-01-07"
        assert chunk.index_text.startswith(f"{info.title} — page {chunk.page}")
        assert "COMMUNIQUE OFFICIEL DU CONSEIL DES MINISTRES" not in chunk.content
    assert {chunk.page for chunk in chunks} == {1, 2, 3}


def test_chunks_respectent_la_taille_et_l_overlap(docs_folder: Path):
    chunks = chunks_for_pdf(docs_folder / "Budget_2026.pdf", 25, 5)
    assert len(chunks) >= 2
    for chunk in chunks:
        # tolérance sur la frontière de découpage récursif
        assert len(chunk.content.split()) <= 30
    # les identifiants sont uniques
    assert len({chunk.id for chunk in chunks}) == len(chunks)


def test_load_chunks_from_documents(tmp_path: Path):
    folder = tmp_path / "docs"
    folder.mkdir()
    write_pdf(folder / "Budget_2026.pdf", BUDGET_PAGES)
    write_pdf(folder / "conseil-des-ministres-7-janvier-2026.pdf", CONSEIL_PAGES)
    chunks = load_chunks_from_documents(folder, 40, 8)
    assert {chunk.source for chunk in chunks} == {
        "Budget_2026.pdf",
        "conseil-des-ministres-7-janvier-2026.pdf",
    }


def test_chunk_serialisation():
    chunk = Chunk(
        id="a::p1::c0",
        content="contenu",
        index_text="Titre — page 1\ncontenu",
        source="a.pdf",
        title="Titre",
        doc_type="document",
        date=None,
        page=1,
    )
    assert Chunk.from_dict(chunk.to_dict()) == chunk
