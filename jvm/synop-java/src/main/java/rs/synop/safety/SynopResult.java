package rs.synop.safety;

import java.util.Objects;
import java.util.function.Function;

/**
 * Exhaustive result type mirroring Rust {@code Result<T, SynopError>} and C++20 {@code Expected<T>}.
 */
public sealed interface SynopResult<T> permits SynopResult.Ok, SynopResult.Err {

    record Ok<T>(T value) implements SynopResult<T> {
        @Override
        public boolean isOk() {
            return true;
        }

        @Override
        public boolean isErr() {
            return false;
        }

        @Override
        public T unwrap() {
            return value;
        }

        @Override
        public SynopError error() {
            throw new IllegalStateException("Called error() on SynopResult.Ok");
        }
    }

    record Err<T>(SynopError error) implements SynopResult<T> {
        public Err {
            Objects.requireNonNull(error, "error");
        }

        @Override
        public boolean isOk() {
            return false;
        }

        @Override
        public boolean isErr() {
            return true;
        }

        @Override
        public T unwrap() {
            throw new SynopException(error);
        }
    }

    boolean isOk();

    boolean isErr();

    T unwrap();

    SynopError error();

    default <U> SynopResult<U> map(Function<? super T, ? extends U> mapper) {
        Objects.requireNonNull(mapper, "mapper");
        return switch (this) {
            case Ok<T> ok -> ok(mapper.apply(ok.value()));
            case Err<T> err -> err(err.error());
        };
    }

    static <T> SynopResult<T> ok(T value) {
        return new Ok<>(value);
    }

    static <T> SynopResult<T> err(SynopError error) {
        return new Err<>(error);
    }

    static <T> SynopResult<T> err(SynopStatus status, String message) {
        return new Err<>(new SynopError(status, message));
    }

    static <T> SynopResult<T> fromNativeError(int rawStatus) {
        return new Err<>(SynopError.fromNativeStatus(rawStatus));
    }
}
