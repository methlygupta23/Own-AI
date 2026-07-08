package com.yourownai.index;

import com.yourownai.model.Vector;
import java.util.List;

/**
 * Contract every index type (BruteForce, KDTree, HNSW) implements.
 * This is what lets the rest of the app (REST API, RAG service) swap
 * algorithms without caring which one is actually running underneath.
 */
public interface VectorIndex {

    /** Add a vector to the index. */
    void insert(Vector vector);

    /** Find the k nearest vectors to the query, closest first. */
    List<SearchResult> search(float[] query, int k);

    /** Remove a vector by id. Returns true if it was found and removed. */
    boolean delete(String id);

    /** How many vectors are currently stored. */
    int size();

    /** All vectors currently stored - used by PCA visualization and debugging. */
    java.util.List<Vector> getAll();

    /** Human-readable name, e.g. "brute-force", "kd-tree", "hnsw". */
    String name();
}