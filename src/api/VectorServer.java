package com.yourownai.api;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;
import com.sun.net.httpserver.HttpServer;
import com.yourownai.distance.DistanceMetrics.Metric;
import com.yourownai.index.HNSWIndex;
import com.yourownai.index.SearchResult;
import com.yourownai.index.VectorIndex;
import com.yourownai.model.Vector;
import com.yourownai.util.JsonUtil;
import com.yourownai.viz.PCA;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;

/**
 * Exposes a VectorIndex over plain HTTP so any client (curl, a browser,
 * a web UI, another program in any language) can insert/search/delete
 * vectors without needing to be Java or link against this codebase.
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
 */
public class VectorServer {

    private final VectorIndex index;
    private final int port;
    private HttpServer server;

    public VectorServer(VectorIndex index, int port) {
        this.index = index;
        this.port = port;
    }

    public void start() throws IOException {
        server = HttpServer.create(new InetSocketAddress(port), 0);

        server.createContext("/vectors", new VectorsHandler());
        server.createContext("/search", new SearchHandler());
        server.createContext("/stats", new StatsHandler());
        server.createContext("/visualize", new VisualizeHandler());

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

    /** Runs the server standalone with an HNSW index, for quick manual testing. */
    public static void main(String[] args) throws IOException {
        VectorIndex index = new HNSWIndex(Metric.COSINE);
        VectorServer server = new VectorServer(index, 8080);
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