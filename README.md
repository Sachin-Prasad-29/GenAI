# GenAI

A hands-on collection of Generative AI experiments: LangChain and LangGraph examples in Python, an Express app in Node.js, and topic notebooks covering prompting, embeddings, RAG, agents, streaming and human-in-the-loop.

## Contents
- `apps-python/` - Q&A bots (plain, Groq, Google), a Google search agent, a RAG agent and a LangGraph Q&A flow
- `apps-node/` - Express server using LangChain with Google GenAI
- `notebooks/` - 19 numbered notebooks, from basic LangChain to multi-agent systems and LangGraph
- `data/` - sample PDFs, CSV and text files used by the examples

## Getting started
**Python**
```bash
pip install -r requirements.txt
python apps-python/1_Qna_bot.py
```

**Node**
```bash
npm install
npx ts-node apps-node/app.ts
```

Create a `.env` file with the API keys for the providers you use (for example Google and Groq).
