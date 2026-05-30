# Enterprise GenAI Assistant

Projeto de estudo e portfolio para construir um assistente corporativo com RAG.

## Objetivo

Criar uma aplicacao capaz de responder perguntas com base em documentos internos, usando:

- leitura de documentos Markdown;
- divisao dos textos em chunks;
- embeddings com Gemini;
- banco vetorial local;
- recuperacao de contexto;
- geracao de respostas com Gemini;
- interface simples para demonstracao.

## Estrutura

```text
app/                 Interface da aplicacao.
data/raw/            Documentos originais.
data/processed/      Textos processados.
data/vectorstore/    Banco vetorial local.
notebooks/           Estudos e experimentos.
src/config/          Configuracoes do projeto e variaveis de ambiente.
src/providers/       Abstracao de provedores de IA.
src/ingestion/       Codigo para ler e preparar documentos.
src/retrieval/       Codigo para buscar trechos relevantes.
src/generation/      Codigo para gerar respostas.
tests/               Testes automatizados.
```

## Base de conhecimento

Os arquivos ficticios em `data/raw/knowledge_base/` sao usados como base inicial do RAG.

## Provedor de IA

O projeto usa Gemini por padrao, com ChromaDB como banco vetorial local. A chave deve ficar em `.env` como `GEMINI_API_KEY`.

A camada em `src/providers/` centraliza a criacao dos modelos de chat e embeddings para facilitar uma troca futura para OpenAI, Azure OpenAI, AWS Bedrock ou modelos locais.

## Proximos passos

1. Criar ambiente virtual Python.
2. Instalar as dependencias.
3. Dividir os documentos Markdown em chunks.
4. Criar embeddings e salvar no ChromaDB.
5. Criar uma primeira funcao de pergunta e resposta.
6. Criar interface com Streamlit.

## Ambiente local

Para ativar o ambiente virtual no PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Para instalar as dependencias:

```powershell
python -m pip install -r requirements.txt
```

Para dividir a base de conhecimento em chunks:

```powershell
python -m src.ingestion.create_chunks
```

Para criar o banco vetorial local:

```powershell
python -m src.retrieval.create_vector_db
```

Para visualizar uma amostra do banco vetorial:

```powershell
python -m src.retrieval.inspect_vector_db --sample-size 5
```

Para buscar chunks relevantes:

```powershell
python -m src.retrieval.retriever "How many vacation days do full-time employees receive?"
```

Para gerar uma resposta com RAG:

```powershell
python -m src.generation.rag_answer "How many vacation days do full-time employees receive?"
```
