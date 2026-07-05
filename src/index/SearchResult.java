package com.yourownai.index;

import com.yourownai.model.Vector;

/**
 * One hit from a nearest-neighbor search: the vector found, and how
 * far it is from the query (smaller = closer, see DistanceMetrics).
 */
public class SearchResult implements Comparable<SearchResult> {

    private final Vector vector;
    private final float distance;

    public SearchResult(Vector vector, float distance) {
        this.vector = vector;
        this.distance = distance;
    }

    public Vector getVector() {
        return vector;
    }

    public float getDistance() {
        return distance;
    }

    @Override
    public int compareTo(SearchResult other) {
        return Float.compare(this.distance, other.distance);
    }

    @Override
    public String toString() {
        return "SearchResult{id='" + vector.getId() + "', distance=" + distance + "}";
    }
}