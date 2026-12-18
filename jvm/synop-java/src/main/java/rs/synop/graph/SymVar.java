package rs.synop.graph;

/**
 * Result of {@link SymEngine#newVar(String, long, long)}, pairing the allocated symbolic variable
 * ID with its owned {@link SymExpr} reference.
 */
public record SymVar(int varId, SymExpr expr) implements AutoCloseable {
    @Override
    public void close() {
        if (expr != null) {
            expr.close();
        }
    }
}
