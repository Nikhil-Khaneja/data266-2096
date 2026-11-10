Improving RAG with Reranking, Chunking, and Conversational Memory
Use the non-pre-chunked text dataset ccdv/arxiv-summarization (Hugging Face) for this assignment. Use the document subset and the first 100 documents from the train split.

Preprocess the dataset and implement two different chunking strategies.
Embed and index the dataset, then store it in a Pinecone or ChromaDB or Redis vector database.
Provide at least two sample queries and retrieve results without reranking.
Retrieve the same queries with reranking.
Add a simple conversational memory mechanism and demonstrate it with a multi-turn query where the second query depends on the first.
Evaluate all approaches using Precision@K, Recall@K, and MRR. For evaluation, you may define relevance manually based on whether the retrieved chunk is useful for answering the query.
Compare:
without vs with reranking
chunking strategy 1 vs chunking strategy 2
without vs with conversational memory
Document and compare your findings.
