package com.yourownai.ollama;

import com.yourownai.util.JsonUtil;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;

/**
 * Talks to a locally running Ollama instance (https://ollama.com), which
 * exposes models over a simple HTTP API on localhost:11434 by default.
 *
 * This class does NOT run any AI itself - it just sends HTTP requests
 * and parses the JSON responses. All the actual embedding/generation
 * work happens inside Ollama, in a separate process, on your machine.
 *
 * Prerequisites (run these once, outside this Java project):
 *   1. Install Ollama: https://ollama.com/download
 *   2. Pull an embedding model:  ollama pull nomic-embed-text
 *   3. Pull a chat model:        ollama pull llama3.2
 *   4. Ollama should now be listening on http://localhost:11434
 */
public class OllamaClient {

    private final String baseUrl;
    private final String embeddingModel;
    private final String generationModel;
    private final HttpClient httpClient;

    public OllamaClient() {
        this("http://localhost:11434", "nomic-embed-text", "llama3.2");
    }

    public OllamaClient(String baseUrl, String embeddingModel, String generationModel) {
        this.baseUrl = baseUrl;
        this.embeddingModel = embeddingModel;
        this.generationModel = generationModel;
        this.httpClient = HttpClient.newBuilder()
            .connectTimeout(Duration.ofSeconds(10))
            .build();
    }

    /**
     * Converts text into a vector embedding by calling Ollama's
     * /api/embeddings endpoint. The returned float[] is what you feed
     * into VectorIndex.insert() / search() as the vector data.
     */
    public float[] embed(String text) throws IOException, InterruptedException {
        String requestBody = "{"
            + "\"model\":\"" + JsonUtil.escape(embeddingModel) + "\","
            + "\"prompt\":\"" + JsonUtil.escape(text) + "\""
            + "}";

        HttpRequest request = HttpRequest.newBuilder()
            .uri(URI.create(baseUrl + "/api/embeddings"))
            .header("Content-Type", "application/json")
            .POST(HttpRequest.BodyPublishers.ofString(requestBody))
            .build();

        HttpResponse<String> response = httpClient.send(request, HttpResponse.BodyHandlers.ofString());

        if (response.statusCode() != 200) {
            throw new IOException("Ollama embeddings call failed ("
                + response.statusCode() + "): " + response.body());
        }

        float[] embedding = JsonUtil.extractFloatArray(response.body(), "embedding");
        if (embedding.length == 0) {
            throw new IOException("Ollama returned no embedding. Raw response: " + response.body());
        }
        return embedding;
    }

    /**
     * Sends a prompt to the LLM and returns its generated response.
     * stream=false means we get the whole answer back in one response
     * rather than a stream of partial chunks - simpler to handle, at
     * the cost of waiting for the full generation before seeing anything.
     */
    public String generate(String prompt) throws IOException, InterruptedException {
        String requestBody = "{"
            + "\"model\":\"" + JsonUtil.escape(generationModel) + "\","
            + "\"prompt\":\"" + JsonUtil.escape(prompt) + "\","
            + "\"stream\":false"
            + "}";

        HttpRequest request = HttpRequest.newBuilder()
            .uri(URI.create(baseUrl + "/api/generate"))
            .header("Content-Type", "application/json")
            .POST(HttpRequest.BodyPublishers.ofString(requestBody))
            .build();

        HttpResponse<String> response = httpClient.send(request, HttpResponse.BodyHandlers.ofString());

        if (response.statusCode() != 200) {
            throw new IOException("Ollama generate call failed ("
                + response.statusCode() + "): " + response.body());
        }

        String text = JsonUtil.extractString(response.body(), "response");
        if (text == null) {
            throw new IOException("Ollama returned no response field. Raw response: " + response.body());
        }
        return text;
    }
}