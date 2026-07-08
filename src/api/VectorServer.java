package com.yourownai.api;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;
import com.sun.net.httpserver.HttpServer;
import com.yourownai.distance.DistanceMetrics.Metric;
import com.yourownai.index.HNSWIndex;
import com.yourownai.index.SearchResult;
import com.yourownai.index.VectorIndex;
import com.yourownai.model.Vector;
import com.yourownai.ollama.OllamaClient;
import com.yourownai.rag.RagService;
import com.yourownai.util.JsonUtil;
import com.yourownai.viz.PCA;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;

/**
 * Exposes a VectorIndex (and optionally a RagService) over plain HTTP so
 * any client (curl, a browser, a web UI, another program in any language)
 * can insert/search/delete vectors and chat with ingested documents,
 * without needing to be Java or link against this codebase.
 *
 * Uses com.sun.net.httpserver.HttpServer - built into the JDK, so this
 * whole server needs zero external dependencies, same as every other
 * stage so far.
 *
 * Endpoints:
 *   POST   /vectors        {"id": "doc1", "vector": [0.1, 0.2, ...]}
 *   POST   /search         {"vector": [...], "k": 5}
 *   DELETE /vectors/{id}
 *   GET    /stats
 *   GET    /visualize
 *   POST   /ingest         {"id": "doc1", "text": "..."}   (requires RagService)
 *   POST   /ask            {"question": "...", "k": 3}      (requires RagService)
 *   GET    /                a small built-in web UI for all of the above
 */
public class VectorServer {

    private final VectorIndex index;
    private final RagService ragService; // null if this server has no Ollama/RAG wired up
    private final int port;
    private HttpServer server;

    public VectorServer(VectorIndex index, int port) {
        this(index, null, port);
    }

    public VectorServer(VectorIndex index, RagService ragService, int port) {
        this.index = index;
        this.ragService = ragService;
        this.port = port;
    }

    public void start() throws IOException {
        server = HttpServer.create(new InetSocketAddress(port), 0);

        server.createContext("/vectors", new VectorsHandler());
        server.createContext("/search", new SearchHandler());
        server.createContext("/stats", new StatsHandler());
        server.createContext("/visualize", new VisualizeHandler());
        server.createContext("/ingest", new IngestHandler());
        server.createContext("/ask", new AskHandler());
        server.createContext("/", new UiHandler());

        server.setExecutor(null); // default executor is fine for a learning project
        server.start();
        System.out.println("VectorServer listening on http://localhost:" + port
            + " (index: " + index.name() + ")");
    }

    public void stop() {
        if (server != null) server.stop(0);
    }

    // ---------------------------------------------------------------
    // POST /vectors  and  DELETE /vectors/{id}
    // ---------------------------------------------------------------
    private class VectorsHandler implements HttpHandler {
        @Override
        public void handle(HttpExchange exchange) throws IOException {
            String method = exchange.getRequestMethod();
            try {
                if ("POST".equalsIgnoreCase(method)) {
                    handleInsert(exchange);
                } else if ("DELETE".equalsIgnoreCase(method)) {
                    handleDelete(exchange);
                } else {
                    sendJson(exchange, 405, "{\"error\":\"method not allowed\"}");
                }
            } catch (Exception e) {
                sendJson(exchange, 500, "{\"error\":\"" + JsonUtil.escape(e.getMessage()) + "\"}");
            }
        }

        private void handleInsert(HttpExchange exchange) throws IOException {
            String body = readBody(exchange);
            String id = JsonUtil.extractString(body, "id");
            float[] data = JsonUtil.extractFloatArray(body, "vector");

            if (id == null || data.length == 0) {
                sendJson(exchange, 400, "{\"error\":\"expected fields: id (string), vector (float array)\"}");
                return;
            }

            index.insert(new Vector(id, data));
            sendJson(exchange, 200, "{\"status\":\"inserted\",\"id\":\"" + JsonUtil.escape(id) + "\"}");
        }

        private void handleDelete(HttpExchange exchange) throws IOException {
            // Path looks like /vectors/doc1 - pull the id off the end.
            String path = exchange.getRequestURI().getPath();
            String[] parts = path.split("/");
            if (parts.length < 3 || parts[2].isEmpty()) {
                sendJson(exchange, 400, "{\"error\":\"expected DELETE /vectors/{id}\"}");
                return;
            }
            String id = parts[2];
            boolean removed = index.delete(id);
            if (removed) {
                sendJson(exchange, 200, "{\"status\":\"deleted\",\"id\":\"" + JsonUtil.escape(id) + "\"}");
            } else {
                sendJson(exchange, 404, "{\"error\":\"not found\",\"id\":\"" + JsonUtil.escape(id) + "\"}");
            }
        }
    }

    // ---------------------------------------------------------------
    // POST /search
    // ---------------------------------------------------------------
    private class SearchHandler implements HttpHandler {
        @Override
        public void handle(HttpExchange exchange) throws IOException {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendJson(exchange, 405, "{\"error\":\"method not allowed, use POST\"}");
                return;
            }
            try {
                String body = readBody(exchange);
                float[] query = JsonUtil.extractFloatArray(body, "vector");
                int k = JsonUtil.extractInt(body, "k", 5);

                if (query.length == 0) {
                    sendJson(exchange, 400, "{\"error\":\"expected field: vector (float array)\"}");
                    return;
                }

                var results = index.search(query, k);
                StringBuilder json = new StringBuilder("{\"results\":[");
                for (int i = 0; i < results.size(); i++) {
                    SearchResult r = results.get(i);
                    if (i > 0) json.append(",");
                    json.append("{\"id\":\"").append(JsonUtil.escape(r.getVector().getId()))
                        .append("\",\"distance\":").append(r.getDistance()).append("}");
                }
                json.append("]}");

                sendJson(exchange, 200, json.toString());
            } catch (Exception e) {
                sendJson(exchange, 500, "{\"error\":\"" + JsonUtil.escape(e.getMessage()) + "\"}");
            }
        }
    }

    // ---------------------------------------------------------------
    // GET /stats
    // ---------------------------------------------------------------
    private class StatsHandler implements HttpHandler {
        @Override
        public void handle(HttpExchange exchange) throws IOException {
            String json = "{\"index\":\"" + index.name() + "\",\"count\":" + index.size() + "}";
            sendJson(exchange, 200, json);
        }
    }

    // ---------------------------------------------------------------
    // GET /visualize - runs PCA on everything stored, returns 2D points
    // ---------------------------------------------------------------
    private class VisualizeHandler implements HttpHandler {
        @Override
        public void handle(HttpExchange exchange) throws IOException {
            if (!"GET".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendJson(exchange, 405, "{\"error\":\"method not allowed, use GET\"}");
                return;
            }
            try {
                List<Vector> all = index.getAll();

                if (all.size() < 2) {
                    sendJson(exchange, 200, "{\"points\":[],\"note\":\"need at least 2 vectors to run PCA\"}");
                    return;
                }

                float[][] raw = new float[all.size()][];
                for (int i = 0; i < all.size(); i++) raw[i] = all.get(i).getData();

                PCA pca = new PCA();
                float[][] points2d = pca.reduceTo2D(raw);

                StringBuilder json = new StringBuilder("{\"points\":[");
                for (int i = 0; i < all.size(); i++) {
                    if (i > 0) json.append(",");
                    json.append("{\"id\":\"").append(JsonUtil.escape(all.get(i).getId()))
                        .append("\",\"x\":").append(points2d[i][0])
                        .append(",\"y\":").append(points2d[i][1]).append("}");
                }
                json.append("]}");

                sendJson(exchange, 200, json.toString());
            } catch (Exception e) {
                sendJson(exchange, 500, "{\"error\":\"" + JsonUtil.escape(e.getMessage()) + "\"}");
            }
        }
    }

    // ---------------------------------------------------------------
    // POST /ingest - chunk + embed + store a document (requires RagService)
    // ---------------------------------------------------------------
    private class IngestHandler implements HttpHandler {
        @Override
        public void handle(HttpExchange exchange) throws IOException {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendJson(exchange, 405, "{\"error\":\"method not allowed, use POST\"}");
                return;
            }
            if (ragService == null) {
                sendJson(exchange, 503, "{\"error\":\"RAG not enabled on this server - no OllamaClient was configured\"}");
                return;
            }
            try {
                String body = readBody(exchange);
                String id = JsonUtil.extractString(body, "id");
                String text = JsonUtil.extractString(body, "text");

                if (id == null || text == null || text.isEmpty()) {
                    sendJson(exchange, 400, "{\"error\":\"expected fields: id (string), text (string)\"}");
                    return;
                }

                ragService.ingest(id, text);
                sendJson(exchange, 200, "{\"status\":\"ingested\",\"id\":\"" + JsonUtil.escape(id)
                    + "\",\"totalChunks\":" + index.size() + "}");
            } catch (Exception e) {
                sendJson(exchange, 500, "{\"error\":\"" + JsonUtil.escape(describeError(e)) + "\"}");
            }
        }
    }

    // ---------------------------------------------------------------
    // POST /ask - embed question, retrieve context, generate an answer
    // ---------------------------------------------------------------
    private class AskHandler implements HttpHandler {
        @Override
        public void handle(HttpExchange exchange) throws IOException {
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                sendJson(exchange, 405, "{\"error\":\"method not allowed, use POST\"}");
                return;
            }
            if (ragService == null) {
                sendJson(exchange, 503, "{\"error\":\"RAG not enabled on this server - no OllamaClient was configured\"}");
                return;
            }
            try {
                String body = readBody(exchange);
                String question = JsonUtil.extractString(body, "question");
                int k = JsonUtil.extractInt(body, "k", 3);

                if (question == null || question.isEmpty()) {
                    sendJson(exchange, 400, "{\"error\":\"expected field: question (string)\"}");
                    return;
                }

                RagService.RagAnswer answer = ragService.ask(question, k);

                StringBuilder json = new StringBuilder("{");
                json.append("\"answer\":\"").append(JsonUtil.escape(answer.getAnswer().trim())).append("\",");
                json.append("\"sources\":[");
                List<SearchResult> sources = answer.getSources();
                for (int i = 0; i < sources.size(); i++) {
                    if (i > 0) json.append(",");
                    SearchResult r = sources.get(i);
                    String text = r.getVector().getMetadata().getOrDefault("text", "");
                    json.append("{\"id\":\"").append(JsonUtil.escape(r.getVector().getId()))
                        .append("\",\"distance\":").append(r.getDistance())
                        .append(",\"text\":\"").append(JsonUtil.escape(text)).append("\"}");
                }
                json.append("]}");

                sendJson(exchange, 200, json.toString());
            } catch (Exception e) {
                sendJson(exchange, 500, "{\"error\":\"" + JsonUtil.escape(describeError(e)) + "\"}");
            }
        }
    }

    /**
     * Some exceptions (like a refused/failed connection) return null from
     * getMessage(), which would otherwise show up as the unhelpful literal
     * string "null" in API responses. Fall back to the exception's class
     * name + toString() so the caller always gets something actionable,
     * e.g. hinting that Ollama might not be running.
     */
    private static String describeError(Exception e) {
        String msg = e.getMessage();
        if (msg != null && !msg.isEmpty()) return msg;
        return e.getClass().getSimpleName()
            + " (is Ollama running at localhost:11434? " + e + ")";
    }

    // ---------------------------------------------------------------
    // GET / - serves the built-in single-page UI
    // ---------------------------------------------------------------
    private class UiHandler implements HttpHandler {
        @Override
        public void handle(HttpExchange exchange) throws IOException {
            String path = exchange.getRequestURI().getPath();
            if (!path.equals("/") && !path.equals("/index.html")) {
                sendJson(exchange, 404, "{\"error\":\"not found\"}");
                return;
            }
            byte[] bytes = WebUi.HTML.getBytes(StandardCharsets.UTF_8);
            exchange.getResponseHeaders().set("Content-Type", "text/html; charset=utf-8");
            exchange.sendResponseHeaders(200, bytes.length);
            try (OutputStream os = exchange.getResponseBody()) {
                os.write(bytes);
            }
        }
    }

    // ---------------------------------------------------------------
    // Shared helpers
    // ---------------------------------------------------------------
    private static String readBody(HttpExchange exchange) throws IOException {
        return new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
    }

    private static void sendJson(HttpExchange exchange, int statusCode, String json) throws IOException {
        byte[] bytes = json.getBytes(StandardCharsets.UTF_8);
        exchange.getResponseHeaders().set("Content-Type", "application/json");
        exchange.sendResponseHeaders(statusCode, bytes.length);
        try (OutputStream os = exchange.getResponseBody()) {
            os.write(bytes);
        }
    }

    /** Runs the server standalone with an HNSW index and RAG enabled, for manual testing. */
    public static void main(String[] args) throws IOException {
        VectorIndex index = new HNSWIndex(Metric.COSINE);
        OllamaClient ollama = new OllamaClient();
        RagService ragService = new RagService(index, ollama);

        VectorServer server = new VectorServer(index, ragService, 8080);
        server.start();

        // HttpServer's internal threads are daemon threads - without something
        // here to block, main() returns immediately and the whole JVM exits,
        // even though the server just printed that it's "listening". This
        // keeps the process alive indefinitely until you Ctrl+C it.
        try {
            new java.util.concurrent.CountDownLatch(1).await();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }
}