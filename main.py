
from src.document.loader import DocumentLoader
from src.document.splitter import TextSplitter
from src.document.vectorizer import DocumentVectorizer

if __name__ == "__main__":

    docu = DocumentLoader()

    all_docu =docu.load_all_files()

    split_dicu = TextSplitter()

    all_spdocu = split_dicu.split_documents(all_docu)

    credb = DocumentVectorizer()

    credb.load_or_create_vector_db(all_spdocu)



