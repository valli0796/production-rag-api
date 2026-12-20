
import pymupdf


def extract_text_from_pdf(file_path: str) -> str:
    document = pymupdf.open(file_path)

    extracted_text = []

    for page_number, page in enumerate(document, start=1):
        text = page.get_text("text")

        print(f"\n========== PAGE {page_number} ==========")
        print(text)

        if text.strip():
            extracted_text.append(
                f"[Page {page_number}]\n{text}"
            )

    document.close()

    return "\n\n".join(extracted_text)
