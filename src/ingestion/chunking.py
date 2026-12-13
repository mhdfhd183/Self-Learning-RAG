import os
from pathlib import Path
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader


class DocumentIngestionPipeline:
    def __init__(self, chunk_size: int = 600, chunk_overlap: int = 100):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""],
            keep_separator=True
        )

    def load_document(self, file_path: str) -> List[Document]:
        ext = Path(file_path).suffix.lower()
        if ext == ".pdf":
            loader = PyPDFLoader(file_path)
        elif ext in (".md", ".markdown", ".txt"):
            # Use standard UTF-8 TextLoader for markdown and text
            loader = TextLoader(file_path, encoding="utf-8")
        else:
            raise ValueError(f"Unsupported file format: {ext}")
        return loader.load()

    def process_directory(self, dir_path: str) -> List[Document]:
        all_docs = []
        path = Path(dir_path)
        supported_extensions = {".pdf", ".md", ".markdown", ".txt"}

        for file in path.glob("**/*"):
            if file.suffix.lower() in supported_extensions:
                raw_docs = self.load_document(str(file))
                for doc in raw_docs:
                    doc.metadata["source_file"] = file.name
                chunks = self.text_splitter.split_documents(raw_docs)
                all_docs.extend(chunks)

        print(f"Loaded and chunked {len(all_docs)} segments from {dir_path}")
        return all_docs