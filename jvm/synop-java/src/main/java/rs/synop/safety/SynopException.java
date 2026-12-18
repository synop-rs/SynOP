package rs.synop.safety;

import java.util.Objects;

/**
 * Unchecked exception raised by {@link SynopResult#unwrap()} on an error result.
 */
public final class SynopException extends RuntimeException {
    private static final long serialVersionUID = 1L;

    private final transient SynopError error;

    public SynopException(SynopError error) {
        super(formatMessage(Objects.requireNonNull(error, "error")));
        this.error = error;
    }

    public SynopError error() {
        return error;
    }

    public SynopStatus status() {
        return error.status();
    }

    private static String formatMessage(SynopError err) {
        if (err.message().isEmpty()) {
            return err.status().name();
        }
        return err.status().name() + ": " + err.message();
    }
}
