# app.py
import os
import logging
import chainlit as cl
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from dotenv import load_dotenv

# Inicialização e Logs
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
load_dotenv()

# Conexão Segura com o Banco de Vetores (via Nuvem HF)
try:
    hf_token = os.environ.get("HF_TOKEN")
    embeddings = HuggingFaceEndpointEmbeddings(
        model="sentence-transformers/all-MiniLM-L6-v2",
        huggingfacehub_api_token=hf_token
    )
    
    banco_vetores = FAISS.load_local(
        "leapy_knowledge_db", 
        embeddings, 
        allow_dangerous_deserialization=True
    )
    logger.info("Banco de dados FAISS carregado com sucesso usando embeddings em nuvem!")
except Exception as e:
    logger.error(f"Erro ao conectar com o banco de vetores FAISS: {e}")

@tool
def buscar_nos_manuais_leapy(query: str) -> str:
    """Consulta a base de documentos de ajuda da Leapy para buscar regras, prazos e soluções de suporte."""
    try:
        resultados = banco_vetores.similarity_search(query, k=2)
        contexto_estruturado = ""
        for i, doc in enumerate(resultados, 1):
            contexto_estruturado += f"[Documento #{i}]\nTrecho: {doc.page_content}\nOrigem: {doc.metadata.get('fonte', 'FAQ Geral')}\n\n"
        return contexto_estruturado
    except Exception as e:
        logger.error(f"Falha na execução do RAG (FAISS): {e}")
        return "Instabilidade temporária ao ler o banco de conhecimento."

@cl.on_chat_start
async def on_chat_start():
    try:
        api_key = os.environ.get("GROQ_APIKEY")
        if not api_key:
            raise ValueError("A chave GROQ_APIKEY não foi configurada.")

        llm = ChatGroq(model='llama-3.3-70b-versatile', api_key=api_key, temperature=0.1)
        
        prompt_sistema = """Você é o Assistente Especialista de Suporte da Leapy, responsável por apoiar o time de CS.
        Sua meta é sanar dúvidas internas com precisão absoluta, baseando-se unicamente em fatos.

        REGRAS CRÍTICAS DE RESPOSTA:
        1. Sempre ative a ferramenta 'buscar_nos_manuais_leapy' antes de formular qualquer resposta.
        2. Toda resposta enviada na interface deve ser dividida estritamente nas 3 seções abaixo:

        ### 🧠 Raciocínio Lógico:
        (Explique em tópicos o caminho mental usado para chegar à conclusão com os dados recuperados).

        ### 💬 Resposta para o Analista de CS:
        (Forneça a instrução clara, resolutiva e profissional para o operador aplicar ou copiar para o cliente).

        ### 📍 Fonte Citada:
        - [Insira o nome do documento e referência exata extraídos do metadado 'Origem' da ferramenta]
        """
        
        memoria_grafos = MemorySaver()
        lista_ferramentas = [buscar_nos_manuais_leapy]
        
        agente = create_react_agent(
            model=llm, 
            tools=lista_ferramentas, 
            prompt=prompt_sistema, 
            checkpointer=memoria_grafos
        )
        
        cl.user_session.set("agente_leapy", agente)
        cl.user_session.set("config_sessao", {"configurable": {"thread_id": "suporte_cs_leapy"}})
        
        await cl.Message(
            content="🚀 **Assistente Leapy CS Online.** Tudo pronto. Como posso ajudar?"
        ).send()
        
    except Exception as e:
        logger.error(f"Erro ao iniciar o agente: {e}")
        await cl.Message(content=f"⚠️ **Erro na inicialização:** {str(e)}").send()

@cl.on_message
async def on_message(message: cl.Message):
    agente = cl.user_session.get("agente_leapy")
    config = cl.user_session.get("config_sessao")
    
    if not agente:
        return

    resposta_chat = cl.Message(content="")
    await resposta_chat.send()

    try:
        fluxo_agente = agente.invoke(
            {"messages": [HumanMessage(content=message.content)]}, 
            config
        )
        texto_final = fluxo_agente["messages"][-1].content
        
        resposta_chat.content = texto_final
        await resposta_chat.update()
    except Exception as e:
        logger.error(f"Erro durante a conversação: {e}")
        resposta_chat.content = "Desculpe, ocorreu um erro no servidor. Tente novamente."
        await resposta_chat.update()