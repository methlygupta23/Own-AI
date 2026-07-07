package com.yourownai;

import com.yourownai.distance.DistanceMetrics.Metric;
import com.yourownai.index.HNSWIndex;
import com.yourownai.index.VectorIndex;
import com.yourownai.ollama.OllamaClient;
import com.yourownai.rag.RagService;

public class RagTest {

    public static void main(String[] args) throws Exception {
        System.out.println("Step 1: Testing raw Ollama embed()...");
        OllamaClient ollama = new OllamaClient();
        float[] testEmbedding = ollama.embed("Hello world");
        System.out.println("  Got embedding with " + testEmbedding.length + " dimensions. OK.");

        System.out.println("\nStep 2: Testing raw Ollama generate()...");
        String testAnswer = ollama.generate("Say hello in exactly 3 words.");
        System.out.println("  Model replied: " + testAnswer.trim());

        System.out.println("\nStep 3: Building a small RAG pipeline...");
        VectorIndex index = new HNSWIndex(Metric.COSINE);
        RagService rag = new RagService(index, ollama);

        String document =
            "Ollama is a tool for running large language models locally on your own machine. "
          + "It exposes a simple HTTP API on port 11434 by default. "
          + "You can pull models using the 'ollama pull' command, for example 'ollama pull llama3.2'. "
          + "Ollama supports both text generation models and embedding models. "
          + "The embeddings endpoint is available at /api/embeddings, and the "
          + "generation endpoint is available at /api/generate.";

        System.out.println("  Ingesting a short test document...");
        rag.ingest("test-doc", document);
        System.out.println("  Ingested. Index now has " + index.size() + " chunks.");

        System.out.println("\nStep 4: Asking a question grounded in that document...");
        String question = "What port does Ollama run on by default?";
        RagService.RagAnswer answer = rag.ask(question, 3);

        System.out.println("  Question: " + question);
        System.out.println("  Answer:   " + answer.getAnswer().trim());
        System.out.println("  Sources used:");
        answer.getSources().forEach(s ->
            System.out.println("    - " + s.getVector().getId() + " (distance=" + s.getDistance() + ")"));

        System.out.println("\nAll steps completed. If the answer above mentions '11434', RAG is working correctly.");
    }
}