package rs.synop.hal;

/**
 * W^X JIT code page sealing probe result ({@code SynopWxCodeBufferInfo}).
 */
public record WxCodeBufferInfo(
        int codeLen,
        int mappedLen,
        boolean isSealedExec) {}
