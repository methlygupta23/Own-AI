package com.yourownai.index;

import com.yourownai.distance.DistanceMetrics;
import com.yourownai.distance.DistanceMetrics.Metric;
import com.yourownai.model.Vector;

import java.util.*;

/**
 * Classic KD-Tree: recursively splits vector space along one dimension
 * at a time. Great for exact nearest-neighbor search when dimensions
 * are low (roughly < 20). Degrades toward brute-force performance in
 * very high dimensions (the "curse of dimensionality") - this is
 * exactly why HNSW exists for real embedding sizes like 768/1536.
 *
 * Deletion is implemented by rebuilding the tree without the removed
 * vector - simple and correct, though not the fastest approach.
 * That's a fine trade-off for a learning project; production KD-tree
 * variants use lazy tombstones instead.
 */
public class KDTreeIndex implements VectorIndex {

    private static class Node {
        Vector vector;
        Node left, right;
        int axis;

        Node(Vector vector, int axis) {
            this.vector = vector;
            this.axis = axis;
        }
    }

    private Node root;
    private int dimensions = -1;
    private final Metric metric;
    private final Map<String, Vector> allVectors = new LinkedHashMap<>();

    public KDTreeIndex(Metric metric) {
        this.metric = metric;
    }

    @Override
    public synchronized void insert(Vector vector) {
        if (dimensions == -1) {
            dimensions = vector.dimensions();
        } else if (vector.dimensions() != dimensions) {
            throw new IllegalArgumentException(
                "Expected " + dimensions + " dims, got " + vector.dimensions());
        }
        allVectors.put(vector.getId(), vector);
        root = insertRec(root, vector, 0);
    }

    private Node insertRec(Node node, Vector vector, int depth) {
        if (node == null) {
            return new Node(vector, depth % dimensions);
        }
        int axis = node.axis;
        if (vector.getData()[axis] < node.vector.getData()[axis]) {
            node.left = insertRec(node.left, vector, depth + 1);
        } else {
            node.right = insertRec(node.right, vector, depth + 1);
        }
        return node;
    }

    @Override
    public synchronized List<SearchResult> search(float[] query, int k) {
        if (root == null) return Collections.emptyList();

        // Max-heap keyed by distance, capped at size k
        PriorityQueue<SearchResult> best = new PriorityQueue<>(
            Comparator.comparingDouble(SearchResult::getDistance).reversed());

        searchRec(root, query, k, best);

        List<SearchResult> results = new ArrayList<>(best);
        Collections.sort(results);
        return results;
    }

    private void searchRec(Node node, float[] query, int k, PriorityQueue<SearchResult> best) {
        if (node == null) return;

        float dist = DistanceMetrics.distance(query, node.vector.getData(), metric);
        best.offer(new SearchResult(node.vector, dist));
        if (best.size() > k) {
            best.poll();
        }

        int axis = node.axis;
        float diff = query[axis] - node.vector.getData()[axis];
        Node nearSide = diff < 0 ? node.left : node.right;
        Node farSide = diff < 0 ? node.right : node.left;

        searchRec(nearSide, query, k, best);

        // Only explore the far branch if it could still contain something
        // closer than our current worst kept result - this pruning is
        // what makes KD-tree faster than brute force in low dimensions.
        float worst = best.isEmpty() ? Float.MAX_VALUE : best.peek().getDistance();
        if (best.size() < k || Math.abs(diff) < worst) {
            searchRec(farSide, query, k, best);
        }
    }

    @Override
    public synchronized boolean delete(String id) {
        if (!allVectors.containsKey(id)) return false;
        allVectors.remove(id);
        // Rebuild the whole tree without the deleted vector - simple & correct.
        root = null;
        List<Vector> remaining = new ArrayList<>(allVectors.values());
        allVectors.clear();
        for (Vector v : remaining) {
            insert(v);
        }
        return true;
    }

    @Override
    public synchronized int size() {
        return allVectors.size();
    }

    @Override
    public synchronized List<Vector> getAll() {
        return new ArrayList<>(allVectors.values());
    }

    @Override
    public String name() {
        return "kd-tree";
    }
}