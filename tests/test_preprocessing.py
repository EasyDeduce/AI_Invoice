from app.preprocessing import clean_invoice_text


def test_clean_invoice_text_normalizes_text() -> None:
    assert (
        clean_invoice_text("  AWS monthly CLOUD hosting bill #INV-1001  ")
        == "aws monthly cloud hosting bill inv 1001"
    )


def test_clean_invoice_text_removes_urls() -> None:
    assert clean_invoice_text("Invoice from https://example.com/pay AWS") == "invoice from aws"

