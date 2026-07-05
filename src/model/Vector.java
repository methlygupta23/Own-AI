package com.yourownai.model;

import java.util.Map;
import java.util.HashMap;

/**
 * Represents a single vector entry stored in the database.
 * id        - unique identifier for this vector
 * data      - the float array (the embedding itself)
 * metadata  - optional key/value info (e.g. source text, tags)
 */
public class Vector {

    private final String id;
    private final float[] data;
    private final Map<String, String> metadata;

    public Vector(String id, float[] data) {
        this(id, data, new HashMap<>());
    }

    public Vector(String id, float[] data, Map<String, String> metadata) {
        this.id = id;
        this.data = data;
        this.metadata = metadata == null ? new HashMap<>() : metadata;
    }

    public String getId() {
        return id;
    }

    public float[] getData() {
        return data;
    }

    public int dimensions() {
        return data.length;
    }

    public Map<String, String> getMetadata() {
        return metadata;
    }

    @Override
    public String toString() {
        return "Vector{id='" + id + "', dims=" + data.length + ", metadata=" + metadata + "}";
    }
}