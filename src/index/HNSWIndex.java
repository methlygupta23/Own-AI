package com.yourownai.index;

import com.yourownai.distance.DistanceMetrics;
import com.yourownai.distance.DistanceMetrics.Metric;
import com.yourownai.model.Vector;

import java.util.*;

/**
 * Hierarchical Navigable Small World graph - approximate nearest neighbor
 * search that scales far better than brute force or KD-tree on high
 * dimensional embeddings (768, 1536 dims, etc).
 *
 * Mental model: imagine a multi-floor building.
 *   - The top floor has very few points and very long "express" connections,
 *     letting you cross most of the space in a handful of hops.
 *   - Each floor down has more points and shorter connections.
 *   - Ground floor (layer 0) has every point, densely connected locally.
 * A search starts on the top floor, greedily walks toward the query,
 * then drops down a floor and repeats - like coarse-to-fine navigation.
 *
 * This implementation follows the original HNSW paper (Malkov & Yashunin)
 * but simplifies neighbor selection to "pick the M closest" rather than
 * the paper's diversification heuristic - easier to read, still correct
 * and reasonably effective for a learning project.
 */
public class HNSWIndex implements VectorIndex {

    /** Max connections per node per layer (paper calls this M). */
    private final int M;
    /** Max connections allowed at layer 0 (paper calls this Mmax0, usually 2*M). */
    private final int maxM0;
    /** Candidate list size while building the graph - bigger = better quality, slower build. */
    private final int efConstruction;
    /** Candidate list size while searching - bigger = more accurate, slower search. */
    private final int efSearch;
    /** Normalization factor controlling how many layers a node typically gets. */
    private final double levelMultiplier;

    private final Metric metric;
    private final Random random = new Random(42); // fixed seed = reproducible graphs while learning

    private static class Node {
        Vector vector;
        List<List<String>> neighbors; // neighbors.get(layer) = list of neighbor ids at that layer
        int topLayer;

        Node(Vector vector, int topLayer) {
            this.vector = vector;
            this.topLayer = topLayer;
            this.neighbors = new ArrayList<>();
            for (int i = 0; i <= topLayer; i++) {
                neighbors.add(new ArrayList<>());
            }
        }
    }

    private final Map<String, Node> nodes = new LinkedHashMap<>();
    private String entryPointId = null;
    private int maxLayer = -1;

    public HNSWIndex(Metric metric) {
        this(metric, 16, 200, 50);
    }

    public HNSWIndex(Metric metric, int M, int efConstruction, int efSearch) {
        this.metric = metric;
        this.M = M;
        this.maxM0 = M * 2;
        this.efConstruction = efConstruction;
        this.efSearch = efSearch;
        this.levelMultiplier = 1.0 / Math.log(M);
    }

    private int randomLevel() {
        // Exponentially decaying distribution: most nodes land on layer 0,
        // very few climb to higher layers - this is what makes the top
        // layers sparse "express lanes".
        double r = -Math.log(random.nextDouble()) * levelMultiplier;
        return (int) r;
    }

    private float dist(float[] a, float[] b) {
        return DistanceMetrics.distance(a, b, metric);
    }

    @Override
    public synchronized void insert(Vector vector) {
        int level = randomLevel();
        Node newNode = new Node(vector, level);

        if (entryPointId == null) {
            nodes.put(vector.getId(), newNode);
            entryPointId = vector.getId();
            maxLayer = level;
            return;
        }

        // Register the new node BEFORE wiring connections - connect() looks
        // nodes up by id, so if we waited until after the layer loop below,
        // every attempt to add an edge *from* this node would silently fail.
        nodes.put(vector.getId(), newNode);

        String currentNearest = entryPointId;

        // Phase 1: greedily descend from the top layer down to level+1,
        // keeping just the single closest node found - cheap coarse search.
        for (int layer = maxLayer; layer > level; layer--) {
            currentNearest = greedyClosest(currentNearest, vector.getData(), layer);
        }

        // Phase 2: from min(level, maxLayer) down to 0, do a proper ef-search
        // and wire up bidirectional edges at each layer.
        List<String> entryPoints = new ArrayList<>();
        entryPoints.add(currentNearest);

        for (int layer = Math.min(level, maxLayer); layer >= 0; layer--) {
            List<SearchResult> candidates = searchLayer(vector.getData(), entryPoints, efConstruction, layer);

            int mForLayer = (layer == 0) ? maxM0 : M;
            List<SearchResult> selected = candidates.size() > mForLayer
                ? candidates.subList(0, mForLayer)
                : candidates;

            for (SearchResult sr : selected) {
                String neighborId = sr.getVector().getId();
                connect(vector.getId(), neighborId, layer);
                connect(neighborId, vector.getId(), layer);
                pruneIfNeeded(neighborId, layer);
            }

            entryPoints = new ArrayList<>();
            for (SearchResult sr : candidates) {
                entryPoints.add(sr.getVector().getId());
            }
            if (entryPoints.isEmpty()) {
                entryPoints.add(currentNearest);
            }
        }

        if (level > maxLayer) {
            maxLayer = level;
            entryPointId = vector.getId();
        }
    }

    private void connect(String fromId, String toId, int layer) {
        Node from = nodes.get(fromId);
        if (from == null) return; // fromId might be the node currently being inserted (not in map yet)
        if (layer > from.topLayer) return;
        if (!from.neighbors.get(layer).contains(toId)) {
            from.neighbors.get(layer).add(toId);
        }
    }

    /** If a node has grown too many neighbors at a layer, keep only the closest ones. */
    private void pruneIfNeeded(String nodeId, int layer) {
        Node node = nodes.get(nodeId);
        if (node == null) return;
        int limit = (layer == 0) ? maxM0 : M;
        List<String> neighborIds = node.neighbors.get(layer);
        if (neighborIds.size() <= limit) return;

        List<SearchResult> scored = new ArrayList<>();
        for (String nId : neighborIds) {
            Node n = nodes.get(nId);
            if (n != null) {
                scored.add(new SearchResult(n.vector, dist(node.vector.getData(), n.vector.getData())));
            }
        }
        Collections.sort(scored);
        List<String> kept = new ArrayList<>();
        for (int i = 0; i < Math.min(limit, scored.size()); i++) {
            kept.add(scored.get(i).getVector().getId());
        }
        node.neighbors.set(layer, kept);
    }

    /** Cheap phase-1 descent: just track the single best node found at this layer. */
    private String greedyClosest(String startId, float[] query, int layer) {
        String current = startId;
        float currentDist = dist(query, nodes.get(current).vector.getData());

        boolean improved = true;
        while (improved) {
            improved = false;
            Node currentNode = nodes.get(current);
            if (layer > currentNode.topLayer) break;
            for (String neighborId : currentNode.neighbors.get(layer)) {
                Node neighbor = nodes.get(neighborId);
                if (neighbor == null) continue;
                float d = dist(query, neighbor.vector.getData());
                if (d < currentDist) {
                    currentDist = d;
                    current = neighborId;
                    improved = true;
                }
            }
        }
        return current;
    }

    /**
     * Full best-first search at one layer, expanding out from entryPoints
     * until `ef` good candidates have been explored. This is the workhorse
     * used both during insertion (efConstruction) and querying (efSearch).
     */
    private List<SearchResult> searchLayer(float[] query, List<String> entryPoints, int ef, int layer) {
        Set<String> visited = new HashSet<>(entryPoints);

        PriorityQueue<SearchResult> candidates = new PriorityQueue<>(); // min-heap: explore closest first
        PriorityQueue<SearchResult> found = new PriorityQueue<>(
            Comparator.comparingDouble(SearchResult::getDistance).reversed()); // max-heap: track worst-of-best

        for (String id : entryPoints) {
            Node n = nodes.get(id);
            if (n == null) continue;
            float d = dist(query, n.vector.getData());
            candidates.offer(new SearchResult(n.vector, d));
            found.offer(new SearchResult(n.vector, d));
        }

        while (!candidates.isEmpty()) {
            SearchResult nearest = candidates.poll();
            float worstFound = found.isEmpty() ? Float.MAX_VALUE : found.peek().getDistance();

            // Stop once even the best remaining candidate can't beat our worst kept result.
            if (nearest.getDistance() > worstFound && found.size() >= ef) {
                break;
            }

            Node nearestNode = nodes.get(nearest.getVector().getId());
            if (nearestNode == null || layer > nearestNode.topLayer) continue;

            for (String neighborId : nearestNode.neighbors.get(layer)) {
                if (visited.contains(neighborId)) continue;
                visited.add(neighborId);

                Node neighbor = nodes.get(neighborId);
                if (neighbor == null) continue;
                float d = dist(query, neighbor.vector.getData());

                if (found.size() < ef || d < found.peek().getDistance()) {
                    candidates.offer(new SearchResult(neighbor.vector, d));
                    found.offer(new SearchResult(neighbor.vector, d));
                    if (found.size() > ef) {
                        found.poll();
                    }
                }
            }
        }

        List<SearchResult> result = new ArrayList<>(found);
        Collections.sort(result);
        return result;
    }

    @Override
    public synchronized List<SearchResult> search(float[] query, int k) {
        if (entryPointId == null) return Collections.emptyList();

        String currentNearest = entryPointId;
        for (int layer = maxLayer; layer > 0; layer--) {
            currentNearest = greedyClosest(currentNearest, query, layer);
        }

        List<String> entryPoints = new ArrayList<>();
        entryPoints.add(currentNearest);
        List<SearchResult> candidates = searchLayer(query, entryPoints, Math.max(efSearch, k), 0);

        return candidates.size() > k ? candidates.subList(0, k) : candidates;
    }

    @Override
    public synchronized boolean delete(String id) {
        Node removed = nodes.remove(id);
        if (removed == null) return false;

        // Remove this node from every neighbor list that references it.
        for (Node n : nodes.values()) {
            for (List<String> layerNeighbors : n.neighbors) {
                layerNeighbors.remove(id);
            }
        }

        if (id.equals(entryPointId)) {
            // Pick any remaining node as the new entry point (simplest valid choice).
            entryPointId = nodes.isEmpty() ? null : nodes.keySet().iterator().next();
            maxLayer = entryPointId == null ? -1 : nodes.get(entryPointId).topLayer;
        }
        return true;
    }

    @Override
    public synchronized int size() {
        return nodes.size();
    }

    @Override
    public synchronized List<Vector> getAll() {
        List<Vector> all = new ArrayList<>();
        for (Node n : nodes.values()) all.add(n.vector);
        return all;
    }

    @Override
    public String name() {
        return "hnsw";
    }
}