import gc
import json
from pathlib import Path
from src.ingestion.parser import prepare_dataset, parse_pdf_to_markdown


def extract_meta(item: dict) -> tuple[str, int]:
    doc_name = item["doc_name"]
    parts = doc_name.split("_")
    company = item.get("company") or item.get("company_x") or parts[0]
    raw_year = item.get("doc_period") or item.get("doc_period_x") or (parts[1] if len(parts) > 1 else "0")
    try:
        year = int(str(raw_year)[:4])
    except ValueError:
        year = 0
    return company, year


if __name__ == "__main__":
    selected_docs = prepare_dataset(max_docs=4)  # Start with 4 docs (~15-20 Qs) for 8GB RAM
    with open("data/eval_set.json") as f:
        eval_items = json.load(f)

    doc_meta = {item["doc_name"]: extract_meta(item) for item in eval_items}
    md_dir = Path("data/parsed_md")
    md_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: Parse PDFs to disk (Docling only in RAM)
    for doc_name in selected_docs:
        md_file = md_dir / f"{doc_name}.md"
        if md_file.exists():
            print(f"Skipping {doc_name} (already parsed)")
            continue
        print(f"Parsing {doc_name}.pdf...")
        md_text = parse_pdf_to_markdown(f"data/raw_pdfs/{doc_name}.pdf")
        md_file.write_text(md_text, encoding="utf-8")

    # Free Docling models before loading BGE-M3 (~2.3 GB)
    gc.collect()

    # Phase 2: Embed & Index into Qdrant (BGE-M3 only in RAM)
    from src.ingestion.indexer import create_collection, index_markdown

    create_collection()
    for doc_name in selected_docs:
        company, year = doc_meta[doc_name]
        md_text = (md_dir / f"{doc_name}.md").read_text(encoding="utf-8")
        print(f"Indexing {doc_name} ({company}, {year}) into Qdrant...")
        index_markdown(md_text, company=company, year=year)

    print("Ingestion complete!")