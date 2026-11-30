import pandas as pd
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption


def prepare_dataset(output_dir: str = "data", max_docs: int = 4) -> list[str]:
    df_q = pd.read_json(f"{output_dir}/financebench_open_source.jsonl", lines=True)
    df_meta = pd.read_json(f"{output_dir}/financebench_document_information.jsonl", lines=True)
    df_full = pd.merge(df_q, df_meta, on="doc_name")

    selected_docs = df_full["doc_name"].unique()[:max_docs].tolist()
    subset = df_full[df_full["doc_name"].isin(selected_docs)]

    subset.to_json(f"{output_dir}/eval_set.json", orient="records", indent=2)
    print(f"Saved {len(subset)} questions across {len(selected_docs)} PDFs to {output_dir}/eval_set.json")
    return selected_docs


def parse_pdf_to_markdown(pdf_path: str) -> str:
    opts = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )
    result = converter.convert(pdf_path)
    return result.document.export_to_markdown()