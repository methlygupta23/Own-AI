package com.yourownai;

import com.yourownai.distance.DistanceMetrics.Metric;
import com.yourownai.index.*;
import com.yourownai.model.Vector;

import java.util.*;

/**
 * Quick sanity test: insert the same random vectors into all three
 * index types, run the same query against each, and compare results.
 * BruteForce is ground truth. KDTree should match it exactly (it's
 * exact search). HNSW is approximate, so it should mostly agree but
 * occasionally differ slightly - that's expected, not a bug.
 */
public class Main {

    public static void main(String[] args) {
        int numVectors = 500;
        int dims = 16;
        int k = 5;

        Random rand = new Random(1);
        List<Vector> dataset = new ArrayList<>();
        for (int i = 0; i < numVectors; i++) {
            float[] data = new float[dims];
            for (int d = 0; d < dims; d++) data[d] = rand.nextFloat();
            dataset.add(new Vector("v" + i, data));
        }

        VectorIndex brute = new BruteForceIndex(Metric.EUCLIDEAN);
        VectorIndex kdtree = new KDTreeIndex(Metric.EUCLIDEAN);
        VectorIndex hnsw = new HNSWIndex(Metric.EUCLIDEAN);

        for (Vector v : dataset) {
            brute.insert(v);
            kdtree.insert(v);
            hnsw.insert(v);
        }

        float[] query = new float[dims];
        for (int d = 0; d < dims; d++) query[d] = rand.nextFloat();

        List<SearchResult> bruteResults = brute.search(query, k);
        List<SearchResult> kdResults = kdtree.search(query, k);
        List<SearchResult> hnswResults = hnsw.search(query, k);

        System.out.println("=== Brute Force (ground truth) ===");
        bruteResults.forEach(System.out::println);

        System.out.println("\n=== KD-Tree ===");
        kdResults.forEach(System.out::println);

        System.out.println("\n=== HNSW ===");
        hnswResults.forEach(System.out::println);

        Set<String> bruteIds = idsOf(bruteResults);
        Set<String> kdIds = idsOf(kdResults);
        Set<String> hnswIds = idsOf(hnswResults);

        System.out.println("\nKD-Tree matches brute force exactly: " + bruteIds.equals(kdIds));
        int overlap = intersectionSize(bruteIds, hnswIds);
        System.out.println("HNSW overlap with brute force: " + overlap + "/" + k
            + " (approximate search - some drift is normal)");
    }

    private static Set<String> idsOf(List<SearchResult> results) {
        Set<String> ids = new HashSet<>();
        for (SearchResult r : results) ids.add(r.getVector().getId());
        return ids;
    }

    private static int intersectionSize(Set<String> a, Set<String> b) {
        Set<String> copy = new HashSet<>(a);
        copy.retainAll(b);
        return copy.size();
    }
}