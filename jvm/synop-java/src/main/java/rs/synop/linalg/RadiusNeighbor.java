package rs.synop.linalg;

/**
 * Neighbor edge returned by Euclidean radius search ({@code SynopRadiusNeighbor}).
 */
public record RadiusNeighbor(int queryIdx, int pointIdx, double dist) {}
