# ingest.py
import os
import logging
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from dotenv import load_dotenv

# Configuração de logs defensivos
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
load_dotenv()

def popular_base_de_conhecimento():
    logger.info("Lendo o arquivo 'documentos_ajuda_leapy.txt' e fatiando os documentos...")
    
    try:
        # 1. Lê o arquivo de texto
        with open("documentos_ajuda_leapy.txt", "r", encoding="utf-8") as f:
            conteudo_total = f.read()
        
        # 2. Divide o texto em blocos
        blocos_brutos = conteudo_total.split("====================================================")
        
        documentos_fatiados = []
        for bloco in blocos_brutos:
            bloco_limpo = bloco.strip()
            if not bloco_limpo:
                continue
                
            linhas = bloco_limpo.split("\n")
            referencia_fonte = linhas[0].replace("MÓDULO: ", "").strip()
            texto_documento = "\n".join(linhas[1:])
            
            doc = Document(
                page_content=texto_documento.strip(),
                metadata={"fonte": referencia_fonte}
            )
            documentos_fatiados.append(doc)
            
        logger.info(f"Total de {len(documentos_fatiados)} módulos. Gerando vetores via API do Hugging Face...")
        
        # 3. Conexão com os Embeddings na nuvem do Hugging Face
        hf_token = os.environ.get("HF_TOKEN")
        if not hf_token:
            logger.warning("HF_TOKEN não encontrado no .env. Configure para evitar erros na API.")
            
        embeddings = HuggingFaceEndpointEmbeddings(
            model="sentence-transformers/all-MiniLM-L6-v2",
            huggingfacehub_api_token=hf_token
        )
        
        # 4. Cria e salva o banco FAISS localmente
        db = FAISS.from_documents(
            documents=documentos_fatiados,
            embedding=embeddings
        )
        db.save_local("leapy_knowledge_db")
        logger.info("Sucesso! Banco criado sem uso intensivo de CPU local.")
        
    except FileNotFoundError:
        logger.error("Erro: O arquivo 'documentos_ajuda_leapy.txt' não foi encontrado na raiz!")
    except Exception as e:
        logger.error(f"Erro inesperado: {e}")

if __name__ == "__main__":
    popular_base_de_conhecimento()