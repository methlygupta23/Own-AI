package com.yourownai.index;

import com.yourownai.distance.DistanceMetrics;
import com.yourownai.distance.DistanceMetrics.Metric;
import com.yourownai.model.Vector;

import java.util.*;

/**
 * Compares the query against every stored vector, one by one.
 * O(n) per search - guaranteed exact results, no approximation.
 * Use this as the "ground truth" when checking that KDTree/HNSW
 * are returning correct nearest neighbors.
 */
public class BruteForceIndex implements VectorIndex {

    private final Map<String, Vector> store = new LinkedHashMap<>();
    private final Metric metric;

    public BruteForceIndex(Metric metric) {
        this.metric = metric;
    }

    @Override
    public synchronized void insert(Vector vector) {
        store.put(vector.getId(), vector);
    }

    @Override
    public synchronized List<SearchResult> search(float[] query, int k) {
        PriorityQueue<SearchResult> heap = new PriorityQueue<>(
            Comparator.comparingDouble(SearchResult::getDistance).reversed());

        for (Vector v : store.values()) {
            float dist = DistanceMetrics.distance(query, v.getData(), metric);
            heap.offer(new SearchResult(v, dist));
            if (heap.size() > k) {
                heap.poll(); // drop the farthest once we exceed k
            }
        }

        List<SearchResult> results = new ArrayList<>(heap);
        Collections.sort(results);
        return results;
    }

    @Override
    public synchronized boolean delete(String id) {
        return store.remove(id) != null;
    }

    @Override
    public synchronized int size() {
        return store.size();
    }

    @Override
    public synchronized List<Vector> getAll() {
        return new ArrayList<>(store.values());
    }

    @Override
    public String name() {
        return "brute-force";
    }
}