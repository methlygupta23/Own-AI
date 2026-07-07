package com.yourownai.rag;

import com.yourownai.index.SearchResult;
import com.yourownai.index.VectorIndex;
import com.yourownai.model.Vector;
import com.yourownai.ollama.OllamaClient;

import java.io.IOException;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Ties together every earlier stage into the actual RAG loop:
 *
 *   ingest(doc)   :  text -> chunks -> embeddings -> stored in VectorIndex
 *   ask(question) :  question -> embedding -> search index -> build prompt
 *                     with retrieved chunks -> ask Ollama -> return answer
 *
 * This class doesn't know or care whether the VectorIndex underneath is
 * BruteForce, KDTree, or HNSW - that's the whole point of Stage 1's
 * VectorIndex interface. Swap the index passed into the constructor and
 * everything here keeps working unchanged.
 */
public class RagService {

    private final VectorIndex index;
    private final OllamaClient ollama;
    private int chunkSize = 200;
    private int chunkOverlap = 40;

    public RagService(VectorIndex index, OllamaClient ollama) {
        this.index = index;
        this.ollama = ollama;
    }

    public void setChunking(int chunkSize, int chunkOverlap) {
        this.chunkSize = chunkSize;
        this.chunkOverlap = chunkOverlap;
    }

    /**
     * Splits a document into chunks, embeds each one, and stores it in
     * the index. The chunk's own text is kept in its metadata so we can
     * hand it back to the LLM later as context - the index only stores
     * numbers, so without this we'd have vectors with no way to recover
     * what text they actually represent.
     */
    public void ingest(String documentId, String text) throws IOException, InterruptedException {
        List<String> chunks = TextChunker.chunk(text, chunkSize, chunkOverlap);

        for (int i = 0; i < chunks.size(); i++) {
            String chunkText = chunks.get(i);
            float[] embedding = ollama.embed(chunkText);

            Map<String, String> metadata = new HashMap<>();
            metadata.put("text", chunkText);
            metadata.put("documentId", documentId);
            metadata.put("chunkIndex", String.valueOf(i));

            String chunkId = documentId + "-chunk-" + i;
            index.insert(new Vector(chunkId, embedding, metadata));
        }
    }

    /**
     * Answers a question using only what's been ingested so far.
     * Returns both the generated answer and which chunks were used,
     * so callers can show their sources (good practice for RAG UIs -
     * lets a person verify the answer against the actual source text).
     */
    public RagAnswer ask(String question, int k) throws IOException, InterruptedException {
        float[] questionEmbedding = ollama.embed(question);
        List<SearchResult> hits = index.search(questionEmbedding, k);

        StringBuilder context = new StringBuilder();
        for (SearchResult hit : hits) {
            String chunkText = hit.getVector().getMetadata().get("text");
            if (chunkText != null) {
                context.append("- ").append(chunkText).append("\n");
            }
        }

        String prompt = buildPrompt(question, context.toString());
        String answer = ollama.generate(prompt);

        return new RagAnswer(answer, hits);
    }

    private String buildPrompt(String question, String context) {
        return "Answer the question using ONLY the context below. "
            + "If the context doesn't contain the answer, say you don't know - "
            + "do not make anything up.\n\n"
            + "Context:\n" + context + "\n"
            + "Question: " + question + "\n"
            + "Answer:";
    }

    /** The generated answer, plus the source chunks it was grounded in. */
    public static class RagAnswer {
        private final String answer;
        private final List<SearchResult> sources;

        public RagAnswer(String answer, List<SearchResult> sources) {
            this.answer = answer;
            this.sources = sources;
        }

        public String getAnswer() {
            return answer;
        }

        public List<SearchResult> getSources() {
            return sources;
        }
    }
}