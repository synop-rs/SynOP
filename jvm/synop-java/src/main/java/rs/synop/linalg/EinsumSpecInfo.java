package rs.synop.linalg;

/**
 * Parsed Einstein summation specification summary from {@code synop_tensor_parse_einsum_spec}.
 */
public record EinsumSpecInfo(String outputSubscripts, long inputCount) {}
