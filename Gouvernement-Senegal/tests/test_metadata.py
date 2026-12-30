from app.services.metadata import DocumentInfo, parse_document_info


def test_parse_conseil_des_ministres():
    info = parse_document_info("conseil-des-ministres-7-janvier-2026.pdf")
    assert info == DocumentInfo(
        title="Conseil des ministres du 7 janvier 2026",
        doc_type="conseil_des_ministres",
        date="2026-01-07",
    )


def test_parse_conseil_accentue():
    info = parse_document_info("conseil_des_ministres_26_décembre_2025.pdf")
    assert info.doc_type == "conseil_des_ministres"
    assert info.date == "2025-12-26"
    assert info.title == "Conseil des ministres du 26 décembre 2025"


def test_parse_budget():
    info = parse_document_info("Budget_2026.pdf")
    assert info.title == "Budget 2026"
    assert info.doc_type == "budget"
    assert info.date is None


def test_parse_document_inconnu():
    info = parse_document_info("note_de_service.pdf")
    assert info.doc_type == "document"
    assert info.date is None
    assert info.title == "note de service"
